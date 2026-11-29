#pragma once

// The VRAM expert cache the offload tier provides and each family's Program composes
// (docs/maintainer/moe-offload-design.md §4): pools of device frames, each frame holding one
// routed expert's record, the per-layer frame tables the MoE kernels read (frame or -1:
// read the pinned bank zero-copy), the route log of every round, and the LFRU policy
// (expert_cache::CacheController) that decides promotions and evictions at round boundaries.
//
// Pools (size classes; moe-offload-design.md §4.2). The layers whose
// records share a stride share a pool: its frames have that pitch, and its own LFRU decides among
// its layers' experts. An NVFP4 or block-FP8 artifact has one pool; a GGUF import's layers have up
// to seven record sizes. Frames are sized as average frames (frame_bytes(), the mean of the layers'
// strides): resize(n) gives every layer n / layers frames (one pool: n exactly), so the cache holds
// as many experts as its bytes allow (replay: static classes within 0.14 points of a byte-exact
// LFRU). A layer's table holds frame indices in its pool (frame_base(layer), frame_pitch(layer)).
//
// Ordering. Rounds run on the compute stream and the Program synchronizes at the end of each. At
// the boundary the policy's evictions are applied to the device tables on the compute stream
// before the next round, and the promotions' copies run on a copy stream that first waits for that
// table update, so no kernel can read a frame while it is overwritten. A promoted expert becomes
// visible in its table only after its copy has completed. Expert outputs are placement-invariant
// (design §17.2), so the round a promotion lands in does not change any result.
//
// SSD tier (moe-offload-design.md §4.6-§4.7, attach_tier). The banks are not in RAM: a key's record is in a frame, in
// a RAM slot of the HostExpertTier, or only in the artifact. The residency then keeps a per-layer
// table of host record pointers (null: SSD-only) beside the frame table, uploaded with it before
// each round after the tier's boundary; promotions copy from RAM slots, pinned in the tier while
// queued and while the copy runs; only keys with a host copy are admitted (SSD-only experts reach
// VRAM through landing); each round's routed keys feed the tier's decayed LFU. A VRAM victim with a
// host copy keeps it (a shadow becomes a resident); one without is demoted when it outranks the
// RAM victim and the boundary's allowance lasts (32 per decode boundary): its frame stays held and
// readable while a D2H stream copies it to a RAM slot, and the next before_round after the copy
// publishes the slot and frees the frame. Evictions the gate refuses stop that layer's admissions.
// Lending and resizing finish pending demotions first and drop, not demote, their victims.
//
// Size. Each pool's frames live in a VMM arena whose base never moves (moe-offload-design.md §4.2): resize()
// backs more frames chunk by chunk, or releases the top chunks after evicting the lowest-score
// experts and moving the survivors below the new top, so kernels and captured graphs keep their
// addresses. Without VMM the frames are one allocation per pool of the first size.

#include "core/arena.h"
#include "core/device.h"
#include "core/vmm_arena.h"
#include "core/vram_budget.h"
#include "models/offload/geometry.h"
#include "models/offload/expert_cache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace infernix::models::offload {

class HostExpertTier;

class ExpertResidency {
public:
    struct Stats {
        std::uint64_t routed     = 0; // routed (layer, expert) uses, summed over rounds' groups
        std::uint64_t hits       = 0; // of those, resident in a frame at the round's start
        std::uint64_t decode_routed = 0; // routed and hits of decode and verification rounds only
        std::uint64_t decode_hits   = 0;
        std::uint64_t promotions = 0; // expert copies issued
        std::uint64_t lent_frames    = 0; // frames lent now (in their pools' frames)
        std::uint64_t lend_evictions   = 0; // lowest-score experts evicted to lend frames, since start
        std::uint64_t lend_relocations = 0; // experts moved out of lent runs by device copies, since start
        std::uint64_t seeded         = 0; // experts loaded by the warm start
        std::uint64_t landed         = 0; // staged misses landed in reserved frames and adopted (S4)
        std::uint64_t demotions      = 0; // SSD tier: VRAM victims copied to RAM (T4)
        std::uint64_t unpinned_promotions = 0; // SSD tier: promotions of unpinned records (bounced)
        std::uint64_t promotion_bytes = 0; // bytes the issued promotions copied (their record strides)
        std::uint64_t demotion_bytes  = 0; // bytes the demotions copied out (their frames' pitches)
    };
    // Landing frames per layer and round (moe-offload-design.md §4.4): free frames are reserved before a
    // decode or verification round, the round's forked MoE calls copy their first staged misses
    // into them instead of staging slots, and the round's settle adopts them as resident.
    static constexpr std::uint32_t kLandingSlots = 16;
    // LFRU-Blend parameters: counts halve every kLfruHalvingPeriod global layer calls (scaled to
    // each pool's layer share), and recency adds a bounded bonus with half-scale kLfruRecencyRounds
    // decode rounds (so a single recent miss never outscores a warm resident from the prior round).
    static constexpr std::uint32_t kLfruHalvingPeriod = 16384;
    static constexpr double kLfruRecencyRounds        = 32.0;
    static constexpr double kLfruRecencyWeight        = 2.0;
    // Smooth per-round H2D promotion ceiling on decode rounds when PCIe landing is quiet.
    static constexpr std::size_t kDecodeAdaptiveH2DCap = 6;
    static constexpr double kLandingD2HMargin          = 1.10;
    static constexpr double kH2DShadowMargin           = 1.05;
    static constexpr double kH2DD2HMargin              = 1.15;

    using SavedState = expert_cache::SavedState;
    [[nodiscard]] SavedState saved_state() const;
    // Before the first round: seeds the counts (each capped at `count_cap`, so a stale expert
    // yields to new uses) and loads at most `max_keys` of the ranked keys, best first, into free
    // frames (each pool its share), waiting for the copies. Returns the number loaded.
    std::uint32_t warm_start(const SavedState& state, std::uint32_t count_cap, std::uint32_t max_keys,
                             cudaStream_t compute);

    // banks[l]: layer l's pinned host records (null entries with a tier); host_strides[l]: their
    // record stride, each at most record_stride (empty: every layer's is record_stride). The layers
    // of one stride share a pool of frames of that pitch. max_columns: the most columns one round
    // routes. The cache starts with no frames: resize() backs them.
    ExpertResidency(const ExpertBankGeometry& geometry, std::vector<const std::uint8_t*> banks, std::uint64_t record_stride,
                    std::int32_t max_columns, int device, std::vector<std::uint64_t> host_strides = {});
    ~ExpertResidency();
    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;

    // Device bytes besides the frames: the frame tables and the route log.
    [[nodiscard]] static std::uint64_t table_bytes(const ExpertBankGeometry& geometry, std::int32_t max_columns) noexcept;
    // Frames the cache uses at most: every routed expert (a resident placement holds them all).
    [[nodiscard]] static std::uint32_t max_frames(const ExpertBankGeometry& geometry) noexcept;
    // The average frame's bytes for these strides (the sizing unit of frames(), resize() and the
    // device plan): the mean record stride, rounded up.
    [[nodiscard]] static std::uint64_t average_frame_bytes(std::span<const std::uint64_t> strides) noexcept;
    // Bytes a pool's frames are mapped in (whole chunks); a grow or shrink moves in these steps.
    static constexpr std::size_t kChunkBytes = 64ULL << 20;

    struct Resize {
        std::uint32_t frames  = 0;     // frames backed afterwards, over every pool
        std::uint64_t spilled = 0;     // bytes of a chunk the driver placed in system memory (given back)
        bool refused          = false; // the device had no memory for the next chunk
    };
    // The frames resize(frames) backs when nothing stops it: frames itself with one pool, every
    // layer's frames / layers share over several.
    [[nodiscard]] std::uint32_t reachable_frames(std::uint32_t frames) const;
    // Backs `frames` frames over the pools (every layer frames / layers; clamped to frame_limit());
    // unchanged while frames are lent. Call only between rounds, with nothing in flight on the
    // compute stream: promotion copies are waited for, then a shrink evicts each pool's
    // lowest-score experts, moves the survivors above its new top below it on `compute` and
    // releases the top chunks; a grow maps chunks one at a time, stops at the first the driver
    // refuses or places in system memory (`vram` tells), and fills the new frames from the queue.
    // Without VMM only the first call allocates.
    Resize resize(std::uint32_t frames, cudaStream_t compute, VramBudgetSource& vram);
    // Frame lending (moe-offload-design.md §4.5, "Frame leases"): a contiguous run of one pool's frames serves
    // another use of device memory (the prefill stream's ring and areas, the Vision window) and
    // comes back. Lent frames hold no expert and are never resized; decode graphs reach frames
    // through the tables, so lending invalidates none.
    struct FrameLease {
        std::uint32_t pool = 0, first = 0, count = 0;
        DeviceSpan memory; // the run's bytes (whole frames of its pool)
        [[nodiscard]] bool valid() const noexcept { return count != 0; }
    };
    // Bytes that may be lent now as one run: the largest of the pools' runs (backed, not lent,
    // above the quarter each pool always keeps).
    [[nodiscard]] std::uint64_t lendable_bytes() const noexcept;
    // The pitch of the pool a lease comes from (the one with the most lendable bytes), and its layers.
    [[nodiscard]] std::uint64_t lend_pitch() const noexcept;
    [[nodiscard]] std::uint32_t lend_layers() const noexcept;
    // What serving never gives up aside, the most bytes that pool lends with no lease out.
    [[nodiscard]] std::uint64_t lend_capacity_bytes() const noexcept;
    // The layers whose experts a lease's frames held (its pool's).
    [[nodiscard]] std::uint32_t lease_layers(const FrameLease& lease) const noexcept {
        return lease.valid() ? static_cast<std::uint32_t>(pools_[lease.pool].layers.size()) : 0U;
    }
    // Whether lend(bytes) would succeed: the residency lends whole frames, so the request needs
    // its bytes plus one frame of rounding inside the lendable run (and a resident placement
    // holds every expert and lends no frame at all).
    [[nodiscard]] bool can_lend(std::uint64_t bytes) const noexcept;
    // Between rounds (no round in flight): evicts the experts of the lending pool's cheapest run of
    // frames covering `bytes` (avoiding frames that in-flight promotions target while it can),
    // uploads the table on `compute`, and makes `compute` and every `writers` stream wait for each
    // in-flight promotion batch that targets the run.
    FrameLease lend(std::uint64_t bytes, cudaStream_t compute, std::span<const cudaStream_t> writers);
    // Splits a lease after its first `head_bytes` (rounded up to whole frames): the lease keeps the
    // head, the tail is returned (invalid when nothing is left).
    [[nodiscard]] FrameLease split(FrameLease& lease, std::uint64_t head_bytes) const;
    // Returns a lease. The caller has ordered `compute` after every access to it; promotions into
    // its frames start after `compute` reaches this point.
    void give_back(FrameLease& lease, cudaStream_t compute);

    // SSD tier mode: records come from `tier` (owned by the caller, outliving this), not the banks.
    // Before the first round and before warm_start.
    void attach_tier(HostExpertTier* tier);
    // Swaps the record source at a maintenance boundary (a placement switch rebuilt or released
    // the RAM tier): republishes every key's host pointer on `compute`, so no pointer into the
    // old tier's released memory survives on the device. A null tier clears the table -- every
    // key is then resident in a frame or read from the artifact on demand, never through RAM.
    // Call only between rounds, with nothing in flight on the compute stream.
    void retier(HostExpertTier* tier, cudaStream_t compute);
    // Completes every pending demotion into the current tier and waits for its reads and the
    // compute stream, so the tier can be rebuilt or released with no copy still aimed at its
    // slots. Between rounds; a no-op without a tier.
    void quiesce_tier(cudaStream_t compute);
    [[nodiscard]] bool tiered() const noexcept { return tier_ != nullptr; }

    // Resident placement (moe-offload-design.md §4.8; --vram-experts auto / the resident default): the pools
    // hold every routed expert and nothing may take a frame -- no lease (the wide workspace falls
    // back to a temporary allocation), no resize (the VRAM monitor is off) and no KV growth from
    // the frames (the KV pool is fully mapped at startup). lend() returns an invalid lease.
    void mark_resident() noexcept { resident_ = true; }
    // The per-round swap policy (promotions into free frames, evictions of the coldest), on by
    // default; --expert-swap off freezes the pools' content at what the seeds placed.
    void set_swap_enabled(bool on) noexcept { swap_enabled_ = on; }
    [[nodiscard]] bool swap_enabled() const noexcept { return swap_enabled_; }
    [[nodiscard]] bool resident() const noexcept { return resident_; }
    // Pins keys (an explicit placement's vram set): never eviction victims, in their own pool's
    // policy. Before the first round.
    void pin_keys(std::span<const std::uint32_t> keys);
    // Keys pinned in layer `layer`'s pool (a switch target must hold them).
    [[nodiscard]] std::size_t pinned_count(std::uint32_t layer) const;
    // Whether `frames` frames can hold every pool's pinned keys (a switch target is validated
    // before any pool is touched, so a refused switch leaves the placement unchanged).
    // placement_split(pool) is the per-pool frame split the check uses (diagnostics).
    [[nodiscard]] std::uint32_t placement_split(std::size_t pool) const;
    [[nodiscard]] bool placement_fits(std::uint32_t frames) const;
    // Keys pinned now, over every pool.
    [[nodiscard]] std::size_t pinned_keys_total() const;
    // Keys resident in frames now, over every pool.
    [[nodiscard]] std::size_t resident_count() const;
    // Steady-state free landing frames LFRU-Blend reserves across the pools (0 when resident or
    // swap is off); the `_for` overload predicts the same count for a prospective frame target.
    [[nodiscard]] std::uint32_t steady_landing_frames() const noexcept;
    [[nodiscard]] std::uint32_t steady_landing_frames_for(std::uint32_t total_frames) const;
    // Whether the device table gives every key a frame, so no call can miss: false while a change
    // to it is not uploaded yet (the next round's upload decides).
    [[nodiscard]] bool every_key_ready() const noexcept { return every_key_ready_ && !table_dirty_; }
    // Whether the policy holds `key` in a frame (published or still loading): the one view the
    // placement counts are taken from, so a key mid-move is never counted in two tiers.
    [[nodiscard]] bool has_frame(std::uint32_t key) const { return pool_of(key).controller->policy().resident(key); }
    // Layer l's host record pointers (device [E]; null entries: SSD-only), or null without a tier.
    [[nodiscard]] const std::uint8_t* const* record_table(std::uint32_t layer) const noexcept;

    // Whether the pools can resize after their first size (VMM).
    [[nodiscard]] bool elastic() const noexcept { return !pools_.empty() && pools_.front().arena != nullptr; }
    [[nodiscard]] std::uint32_t frame_limit() const noexcept;
    // Bytes the frames occupy now (whole chunks with VMM), over every pool.
    [[nodiscard]] std::uint64_t pool_bytes() const noexcept;
    [[nodiscard]] std::size_t pools() const noexcept { return pools_.size(); }

    // Where layer `layer`'s frames are: frame f at frame_base(layer) + f * frame_pitch(layer).
    [[nodiscard]] const std::uint8_t* frame_base(std::uint32_t layer) const noexcept;
    [[nodiscard]] std::uint64_t frame_pitch(std::uint32_t layer) const noexcept;
    // Each pool's address range and pitch, for the startup log: a device fault's address there
    // gives its frame index, (address - base) / pitch.
    [[nodiscard]] std::string address_map() const;
    // The average frame's bytes (average_frame_bytes of the layers' strides).
    [[nodiscard]] std::uint64_t frame_bytes() const noexcept { return frame_bytes_; }
    [[nodiscard]] const std::int32_t* table(std::uint32_t layer) const noexcept;
    // The host copy of every layer's table (I32 [layers][experts]), equal to the device tables
    // once before_round has uploaded them.
    [[nodiscard]] const std::int32_t* host_table() const noexcept {
        return static_cast<const std::int32_t*>(table_host_.data());
    }
    [[nodiscard]] std::int32_t* route_log() noexcept { return static_cast<std::int32_t*>(route_device_.p); }
    [[nodiscard]] std::size_t route_stride() const noexcept { return route_stride_; }
    // The last downloaded route log (valid once its round has completed), as after_round reads it.
    [[nodiscard]] const std::int32_t* route_host() const noexcept {
        return static_cast<const std::int32_t*>(route_host_.data());
    }
    // Frames backed now, over every pool.
    [[nodiscard]] std::uint32_t frames() const noexcept;

    // Before a round: publishes the loads that completed since the last round, returns the
    // reservations of a round that was never settled, and with `landing` (decode and verification
    // rounds) reserves min(kLandingSlots, free frames / layers) landing frames per layer (each from
    // its pool) while the policies have room, uploading the landing table (frame or -1) and clearing
    // the landed log. With `walking` (another lane's round between a layer walk's steps) the walk
    // keeps its stream pins and the tier boundary allows no demotions, as at the walk's own step
    // boundaries (tier_step).
    // `stream_slots`: a layer walk's span begins, whose stream lends that many RAM slots for its
    // reads of SSD-only experts (HostExpertTier::lend_stream); a boundary outside a span returns them.
    void before_round(cudaStream_t compute, bool landing = false, bool walking = false, std::uint32_t stream_slots = 0);
    // A layer walk's step boundary, with the device idle, before the step's calls: the SSD tier closes
    // its round (or another lane's round already closed it) and opens the next (landings admitted, no
    // demotions while the walk holds lent frames) and the record pointers it changed are uploaded. A
    // walk's span is one residency round, but a tier round's tickets cover about one pass of the
    // experts: a step's layers once per chunk of the span. The tier answers the device's fetch
    // requests only while its round is open.
    void tier_step(cudaStream_t compute);
    // The landing table and landed log, device I32 [layers][kLandingSlots] at fixed addresses.
    [[nodiscard]] const std::int32_t* landing_table() const noexcept {
        return static_cast<const std::int32_t*>(landing_device_.p);
    }
    [[nodiscard]] std::int32_t* landed_log() noexcept { return static_cast<std::int32_t*>(landed_device_.p); }
    // After the round's kernels are enqueued: downloads its route log (and landed log) with the round.
    void enqueue_route_download(cudaStream_t compute, std::int32_t columns);
    // After the round completed (the compute stream was synchronized): runs the policies over the
    // round's routes and issues their evictions and promotions. `per_layer_budget` caps the
    // promotions one layer's routes may start. A non-empty `live` (one flag per column) credits
    // only the flagged columns' experts: a verification round's rejected draft columns neither
    // count as uses nor start promotions (design section 9.3). A layer's landed experts are adopted
    // first and use up its budget: max(0, per_layer_budget - landed) promotions remain.
    void after_round(cudaStream_t compute, std::int32_t columns, std::size_t per_layer_budget,
                     std::span<const std::uint8_t> live = {});
    // At a prompt's end (moe-offload-design.md §4.3): every key with uses[key] > 0 (the prompt's tokens that
    // routed to it, [layers][experts]) gains `scale * uses[key]` of LFRU count, used now. Nothing is
    // copied: the credit ranks the decode's admissions and evictions.
    void seed_prompt(std::span<const std::uint32_t> uses, double scale);

    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    // The layer split of stats().routed and stats().hits: cumulative routed (layer, expert) uses
    // and resident-at-round-start hits per layer, indexed by layer. Exact counters, fixed at
    // construction, so the decode path only adds to them.
    [[nodiscard]] std::span<const std::uint64_t> routed_by_layer() const noexcept { return routed_by_layer_; }
    [[nodiscard]] std::span<const std::uint64_t> hits_by_layer() const noexcept { return hits_by_layer_; }

private:
    using Command = expert_cache::CacheController::Command;
    struct Pool {
        std::uint64_t pitch = 0;           // the layers' record stride
        std::vector<std::uint32_t> layers; // layers whose experts it holds
        std::uint32_t frames = 0, limit = 0;
        std::unique_ptr<VmmArena> arena;
        DeviceBuffer memory; // without VMM
        std::unique_ptr<expert_cache::CacheController> controller;
        std::vector<Command> commands; // scratch: the pool's commands of one operation
        [[nodiscard]] std::uint8_t* base() const noexcept;
    };

    [[nodiscard]] Pool& pool_of(std::uint32_t key) noexcept { return pools_[pool_of_layer_[key / experts_]]; }
    [[nodiscard]] const Pool& pool_of(std::uint32_t key) const noexcept { return pools_[pool_of_layer_[key / experts_]]; }
    // Frames per pool for `frames` average frames.
    [[nodiscard]] std::vector<std::uint32_t> split_frames(std::uint32_t frames) const;
    // Resizes one pool to `frames`; returns false when a grow was refused or spilled (out.*).
    void resize_pool(Pool& pool, std::uint32_t frames, cudaStream_t compute, VramBudgetSource& vram, Resize& out);
    // The pool a lease comes from: the most lendable bytes.
    [[nodiscard]] std::size_t lend_pool() const noexcept;
    [[nodiscard]] std::uint32_t pool_lendable(const Pool& pool) const noexcept;
    void upload_table(cudaStream_t compute);
    // Returns every reserved landing frame to its pool.
    void release_reservations();
    // Publishes the promotions whose copies have completed.
    void publish_landed();
    // Issues the pending loads (load_commands_) on the copy stream, after the table update on `compute`.
    void issue_loads(cudaStream_t compute);
    // Moves a pool's kCopy commands to load_commands_ (keys are global, so the pool is the key's).
    void take_loads(std::vector<Command>& commands);
    // Tier mode: VRAM evictions among a pool's commands (T3/T5), and Queue pins of the controllers' queues.
    void report_evictions(const std::vector<Command>& commands);
    // Applies the pool's commands' relocations and Absent writes to table_host_ and moves the relocated
    // frames on `compute` in one launch; returns the number moved. The caller uploads the table.
    std::uint32_t apply_moves(Pool& pool, cudaStream_t compute);
    void sync_queue_pins();

    const ExpertBankGeometry geometry_;
    // Tier mode, after_round before on_quiescent: each evicted expert is kept in RAM (T3), demoted
    // (T4: frame held, D2H) or dropped (T5).
    void demote_or_drop(Pool& pool, const std::vector<Command>& commands, std::int32_t* table);
    // Tier mode: completes the demotions whose copies finished (all of them, waiting, with `wait`):
    // publishes their slots (T7), frees their frames and loads queued experts into them.
    void finish_demotions(cudaStream_t compute, bool wait);
    // Steady-state landing frontier (free frames kept per pool for zero-extra-H2D miss landing).
    [[nodiscard]] std::uint32_t steady_landing_target(const Pool& pool) const noexcept;
    // Free/shadow RAM demotion headroom available without evicting a RAM-only expert to SSD.
    [[nodiscard]] std::size_t tier_ram_room() const noexcept;
    // Applies a pool's queued commands through demote_or_drop, on_quiescent, table updates and load queue.
    void flush_pool_commands(Pool& pool, std::int32_t* table);

    std::vector<const std::uint8_t*> banks_;
    std::vector<std::uint64_t> host_strides_; // per layer: its bank's record stride
    std::uint64_t stride_      = 0;           // the largest record stride (the tier's slot pitch)
    std::uint64_t frame_bytes_ = 0;
    std::uint32_t experts_ = 0, layers_ = 0, top_k_ = 0;
    std::size_t route_stride_ = 0;

    std::vector<Pool> pools_;
    std::vector<std::uint32_t> pool_of_layer_;
    DeviceBuffer table_device_;
    PinnedHostBuffer table_host_{1};
    DeviceBuffer route_device_;
    PinnedHostBuffer route_host_{1};
    bool table_dirty_ = true;
    bool every_key_ready_ = false; // the last uploaded table gives every key a frame
    DeviceBuffer landing_device_;
    PinnedHostBuffer landing_host_{1};
    DeviceBuffer landed_device_;
    PinnedHostBuffer landed_host_{1};
    std::vector<std::uint32_t> reserved_;       // [layers_ * kLandingSlots] reserved frames (in the layer's pool)
    std::vector<std::uint32_t> landing_counts_; // per-layer reserved landing count (0..kLandingSlots)
    std::vector<std::uint32_t> landing_scratch_;
    std::vector<double> layer_miss_ema_;        // per-layer decode miss EWMA (ranks partial landing frontiers)
    std::vector<std::uint32_t> layer_rank_;     // scratch: pool layers ordered by miss urgency
    std::vector<std::vector<std::uint32_t>> pool_routed_; // per-pool live routed keys of the current round
    struct MissCandidate {
        double score;
        std::uint32_t pool;
        std::uint32_t key;
    };
    std::vector<MissCandidate> decode_misses_;
    bool any_landing_      = false;
    bool landing_uploaded_ = false; // the device landing table holds frames
    bool decode_round_     = false; // the round's before_round had `landing`
    bool walking_round_    = false; // the round's before_round had `walking`
    bool has_unused_       = false; // cold startup seeds with count == 0 may still reside in a pool

    std::vector<Command> load_commands_; // kCopy commands of every pool, issued together
    std::vector<std::uint32_t> move_to_, move_from_; // a lend's relocations: destination and source frames
    std::vector<std::uint32_t> group_;
    std::vector<double> amounts_; // seed_prompt's per-key credits of one layer
    std::vector<std::uint8_t> seen_;
    std::uint64_t round_ = 0;

    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t table_ready_  = nullptr;
    struct Batch {
        cudaEvent_t done = nullptr;
        struct Load {
            std::uint32_t key, frame;
            std::uint64_t serial;
        };
        std::vector<Load> loads;
    };
    std::vector<Batch> in_flight_;
    std::vector<cudaEvent_t> spare_events_;
    // Promotions per completion event (~6 ms of link at x8): a large promotion publishes in steps.
    static constexpr std::size_t kLoadsPerEvent = 64;
    Stats stats_;
    std::vector<std::uint64_t> routed_by_layer_, hits_by_layer_; // per layer, indexed by layer

    bool resident_ = false; // mark_resident: lend() refuses, the pools hold every expert
    // --expert-swap off: the per-round policy never promotes or evicts; the pools' content stays
    // what the warm start and the placement switches seeded. Misses still read and compute.
    bool swap_enabled_ = true;
    HostExpertTier* tier_ = nullptr;
    expert_cache::LfruPolicy::Admissible admissible_;
    DeviceBuffer records_device_;       // tier: const uint8_t* [layers][experts]
    PinnedHostBuffer records_host_{1};
    std::vector<std::uint32_t> dirty_;  // keys whose host pointer changed (tier.take_dirty)
    std::vector<std::uint32_t> uses_;   // the round's routed keys (the tier's LFU)
    std::vector<std::uint8_t> queue_pinned_;     // per key: holds the tier's Queue pin
    std::vector<std::uint32_t> queue_pinned_keys_;
    std::vector<std::uint8_t> queue_mark_;
    std::vector<std::uint16_t> copies_in_flight_; // per key: promotion copies holding its H2D pin
    expert_cache::LfruPolicy::Admissible evictable_; // the tier's eviction gate
    cudaStream_t d2h_stream_ = nullptr;
    struct Demotion {
        std::uint32_t key, frame, slot;
        cudaEvent_t done;
    };
    std::vector<Demotion> demotions_;
    std::vector<std::uint8_t> demoting_; // per key
    // Promotions of unpinned records go through the tier's bounce slots, in two halves: the CPU
    // fills one while the link drains the other (bounced_[h]: the half's last copies, recorded).
    cudaEvent_t bounced_[2]  = {nullptr, nullptr};
    bool bounce_pending_[2]  = {false, false};
    std::uint32_t bounce_half_ = 0;
};

} // namespace infernix::models::offload
