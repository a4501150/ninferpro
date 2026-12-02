#pragma once

// Centralized 3-tier physical prefix cache shared across offloaded model families
// (docs/maintainer/hybrid-prefix-cache-spec.md §17):
//
// - Tier 1 (GPU/VRAM): DeviceKVPagePool holds 64-token KV pages (evicted LRU only when a new
//   request needs pages), and idle execution lanes' pre-allocated state slots double as GPU-
//   resident snapshot slots at zero extra VRAM cost. Captures mirror D2D (~0.12 ms) into an idle
//   lane while writing through to Tier 2; matching admissions bind directly in place (0 ms) or
//   D2D-copy from a preserved shared Boundary slot; unrelated requests pick empty lanes first and
//   evict a GPU-cached lane only when no empty lane is free.
// - Tier 2 (Off-GPU backing: RAM and/or SSD): Host pinned slabs (--host-context-mib) and/or a
//   cuFile DiskStore (--prefix-cache-disk) back blocks and snapshots symmetrically. Either tier
//   can be disabled independently; when both are enabled, RAM serves as the hot front cache while
//   the background writer mirrors retained snapshots and paths to SSD so RAM eviction drops
//   backed copies without loss.

#include "core/arena.h"
#include "core/cufile_io.h"
#include "core/host_kv_arena.h"
#include "core/paged_kv_cache.h"
#include "core/startup.h"
#include "infernix/types.h"
#include "models/common/prefix/disk_store.h"
#include "models/common/prefix/state_image_adapter.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <cuda_runtime_api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::models::common::prefix {

struct TieredCacheCounters {
    std::uint64_t admissions                  = 0;
    std::uint64_t reused_tokens               = 0;
    std::uint64_t blocks_inserted             = 0;
    std::uint64_t blocks_reattached           = 0;
    std::uint64_t blocks_duplicate            = 0;
    std::uint64_t taps_created                = 0;
    std::uint64_t taps_skipped                = 0;
    std::uint64_t prompt_end_captures         = 0;
    std::uint64_t prompt_end_gated            = 0;
    std::uint64_t prompt_end_failed           = 0;
    std::uint64_t endpoints_created           = 0;
    std::uint64_t endpoint_skipped_drafter        = 0;
    std::uint64_t endpoint_mismatch_fallbacks     = 0;
    std::uint64_t drafter_continuation_mismatches = 0;
    std::uint64_t block_meta_mismatches           = 0;
    std::uint64_t gpu_snapshot_hits           = 0; // resumed from an idle GPU lane (in-place or D2D)
    std::uint64_t gpu_d2d_copies              = 0; // GPU lane-to-lane snapshot mirrors / D2D restores
    std::uint64_t host_image_writes           = 0;
    std::uint64_t host_block_writes           = 0;
    std::uint64_t host_image_restores         = 0;
    std::uint64_t host_block_restores         = 0;
    std::uint64_t prefetched_blocks           = 0;
    std::uint64_t host_tail_restores          = 0;
    std::uint64_t host_write_bytes            = 0;
    std::uint64_t host_restore_bytes          = 0;
    std::uint64_t disk_image_writes           = 0;
    std::uint64_t disk_block_writes           = 0;
    std::uint64_t disk_write_bytes            = 0;
    std::uint64_t disk_fetches                = 0;
    std::uint64_t disk_image_reads            = 0;
    std::uint64_t disk_block_reads            = 0;
    std::uint64_t disk_read_bytes             = 0;
    std::uint64_t disk_failures               = 0;
    std::uint64_t disk_capture_skips          = 0;
    std::uint64_t disk_spill_skips            = 0;
};

struct DiskAttachResult {
    std::string reset_reason;
    bool damaged                    = false;
    std::uint64_t blocks            = 0;
    std::uint64_t snapshots         = 0;
    std::uint64_t dropped_blocks    = 0;
    std::uint64_t dropped_snapshots = 0;
    std::uint64_t bytes             = 0;
    double seconds                  = 0.0;
    CuFileQueue::Mode mode          = CuFileQueue::Mode::Compatibility;
};

struct DiskSpillResult {
    bool ok                 = false;
    std::string message;
    std::uint64_t snapshots = 0;
    std::uint64_t blocks    = 0;
    std::uint64_t bytes     = 0;
    double seconds          = 0.0;
};

struct TieredHostLayout {
    HostKVPageLayout page;
    std::size_t slab_bytes        = 0;
    std::size_t image_bytes       = 0;
    std::uint32_t image_slabs     = 0;
    std::uint32_t slabs           = 0; // 0: no Host RAM tier
    std::uint32_t slabs_per_chunk = 0;
};

[[nodiscard]] TieredHostLayout plan_tiered_host_layout(const KVPageGeometry& geometry,
                                                       std::size_t image_bytes,
                                                       std::uint64_t host_bytes);
// Device VRAM used by Disk-tier staging buffers (non-zero only in Disk-only mode, host_bytes == 0).
[[nodiscard]] std::uint64_t plan_disk_staging_bytes(const TieredHostLayout& layout,
                                                    std::uint64_t disk_bytes) noexcept;

struct TieredCacheConfig {
    runtime::prefix_cache::PrefixIndexConfig index; // capacities populated by TieredPrefixCache
    runtime::prefix_cache::TapPlannerConfig taps;
    std::uint32_t kv_pages = 0;
};

struct RestoreTicket {
    std::uint64_t id = 0;
};

class TieredPrefixCache final : public runtime::prefix_cache::PrefixIndexBackend {
public:
    TieredPrefixCache(const TieredCacheConfig& config, DeviceKVPagePool& pool,
                      const KVPageGeometry& page_geometry, const StateImageAdapter& lanes,
                      std::uint64_t host_bytes, std::uint64_t disk_bytes = 0);
    ~TieredPrefixCache() override;

    TieredPrefixCache(const TieredPrefixCache&)            = delete;
    TieredPrefixCache& operator=(const TieredPrefixCache&) = delete;

    [[nodiscard]] runtime::prefix_cache::PrefixCacheIndex& index() noexcept { return *index_; }
    [[nodiscard]] const runtime::prefix_cache::PrefixCacheIndex& index() const noexcept {
        return *index_;
    }
    [[nodiscard]] const runtime::prefix_cache::TapPlannerConfig& taps() const noexcept {
        return taps_;
    }
    [[nodiscard]] TieredCacheCounters& counters() noexcept { return counters_; }
    [[nodiscard]] const TieredCacheCounters& counters() const noexcept { return counters_; }
    [[nodiscard]] const TieredHostLayout& host_layout() const noexcept { return host_; }
    [[nodiscard]] bool host_tier() const noexcept { return host_.slabs != 0; }
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept;
    [[nodiscard]] std::uint32_t disk_slots() const noexcept { return disk_slots_; }
    void set_compute_stream(cudaStream_t stream) noexcept { producer_ = stream; }
    [[nodiscard]] std::uint64_t disk_staging_bytes() const noexcept;

    // ---- GPU idle-lane snapshot residency (Tier 1) -------------------------------------------
    // Marks `lane` active (clearing any GPU snapshot tag / in-flight mirror into `lane`) or idle
    // (optionally adopting `resident_capture` if `lane`'s live buffers still hold that exact
    // frontier untouched by decode).
    void set_lane_active(std::uint32_t lane, bool active, std::uint64_t resident_capture = 0) noexcept;
    // Returns an idle GPU lane currently holding `snapshot`'s exact state image, if any.
    [[nodiscard]] std::optional<std::uint32_t>
    gpu_snapshot_lane(runtime::prefix_cache::SnapshotRef snapshot) const noexcept;
    // Selects the best free lane from `free_mask` (bit `l` set for free lanes):
    // - If `wanted` sits in a free GPU lane `hit`, returns `hit` for zero-copy in-place resume
    //   unless `wanted` is a shared Boundary snapshot and an empty free lane exists (in which
    //   case returning the empty lane lets `restore_image_from_gpu_lane` D2D-copy while keeping
    //   the shared Boundary hot in `hit`).
    // - Otherwise picks an empty free lane first, evicting a GPU-cached lane (superseded first,
    //   then lowest priority / LRU) only when no empty lane is free.
    [[nodiscard]] std::uint32_t
    choose_free_lane(std::uint32_t free_mask,
                     std::optional<runtime::prefix_cache::SnapshotRef> wanted) const noexcept;
    // Direct GPU-to-GPU restore from idle lane `src_lane` into active lane `dst_lane`.
    void restore_image_from_gpu_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                                     cudaStream_t stream);
    void note_gpu_in_place_hit() noexcept { ++counters_.gpu_snapshot_hits; }
    [[nodiscard]] std::uint32_t gpu_snapshot_slots_used() const noexcept;

    // ---- blocks ------------------------------------------------------------------------------
    [[nodiscard]] runtime::prefix_cache::InsertResult
    insert_block(runtime::prefix_cache::NodeRef parent, std::uint64_t lookup_hash,
                 std::span<const TokenId> tokens, std::uint64_t extra, DeviceKVPageLease& lease,
                 bool attach, std::int32_t block_meta = -1);
    [[nodiscard]] std::int32_t block_meta(runtime::prefix_cache::NodeRef node) const;
    [[nodiscard]] DeviceKVPageHandle page(std::uint32_t device_id) const;
    [[nodiscard]] std::uint32_t adopt_tail(DeviceKVPageLease&& lease);

    // ---- snapshot metadata (opaque packed header) --------------------------------------------
    [[nodiscard]] const PackedStateHeader& header(runtime::prefix_cache::SnapshotRef snapshot) const;

    // ---- captures and write-through ----------------------------------------------------------
    struct Capture {
        std::uint64_t id = 0;
        runtime::prefix_cache::NodeRef anchor;
        bool anchor_pending    = false;
        std::uint32_t frontier = 0;
        std::vector<TokenId> tail;
        std::optional<DeviceKVPageHandle> tail_page;
        std::optional<DeviceKVPageLease> tail_lease;
        runtime::prefix_cache::SnapshotKind kind = runtime::prefix_cache::SnapshotKind::Tap;
        bool head_residual                       = false;
        bool exact_only                          = false;
        bool mirror_to_idle_lane                 = true;
        double claim                             = 0.0;
        PackedStateHeader header{};
        std::optional<runtime::prefix_cache::SnapshotRef> supersedes;
        std::vector<TokenId> continuation;
    };

    [[nodiscard]] bool capture(std::uint32_t lane, Capture&& capture, cudaStream_t producer);
    [[nodiscard]] bool capture_prompt_end(std::uint32_t lane, Capture&& capture,
                                          cudaStream_t producer);
    void resolve_capture_anchor(std::uint64_t id, runtime::prefix_cache::NodeRef anchor);
    void abandon_capture(std::uint64_t id) noexcept;
    void set_prompt_end_staging(std::vector<std::byte*> slots);

    [[nodiscard]] std::optional<std::uint64_t> open_staged_capture(std::uint32_t src_lane,
                                                                   bool tail, double claim);
    void capture_group(std::uint64_t staged, std::uint32_t group, std::uint32_t lane,
                       std::optional<DeviceKVPageHandle> tail_page, cudaStream_t producer);
    [[nodiscard]] std::span<const cudaEvent_t> staged_events(std::uint64_t staged) const;
    void commit_staged_capture(std::uint64_t staged, Capture&& capture);
    void abandon_staged_capture(std::uint64_t staged) noexcept;
    [[nodiscard]] std::uint32_t image_groups() const noexcept { return lanes_->groups(); }

    [[nodiscard]] std::span<const cudaEvent_t> capture_events(std::uint64_t id) const noexcept;
    void order_page_reuse(std::span<const DeviceKVPageLease> pages) const;
    void write_blocks(std::span<const runtime::prefix_cache::NodeRef> nodes, cudaStream_t producer);
    void poll();
    void drain();
    [[nodiscard]] bool transfers_pending() const noexcept {
        return !captures_.empty() || !writes_.empty() || !landing_.empty();
    }
    [[nodiscard]] bool await_extended_endpoint(std::span<const runtime::prefix_cache::NodeRef> path,
                                               std::span<const TokenId> tokens);
    [[nodiscard]] std::optional<runtime::prefix_cache::PublishResult>
    capture_result(std::uint64_t id) const;
    void forget_capture(std::uint64_t id) noexcept;

    // ---- restores ----------------------------------------------------------------------------
    void open_restore(cudaStream_t producer);
    void restore_block(runtime::prefix_cache::NodeRef node, DeviceKVPageLease&& destination);
    void restore_node_page(runtime::prefix_cache::NodeRef node, DeviceKVPageHandle destination);
    void restore_tail_page(runtime::prefix_cache::SnapshotRef snapshot,
                           DeviceKVPageHandle destination);
    void restore_image(runtime::prefix_cache::SnapshotRef snapshot, std::uint32_t lane);
    [[nodiscard]] RestoreTicket submit_restore();
    [[nodiscard]] bool restore_open() const noexcept { return restore_.open; }
    [[nodiscard]] std::span<const cudaEvent_t> restore_events(RestoreTicket ticket) const noexcept;
    void order_after_restore(RestoreTicket ticket, cudaStream_t consumer) const;
    void await_restore(RestoreTicket ticket);
    void abort_restore() noexcept;

    void clear() noexcept;

    // ---- Disk tier (tiered_disk.cpp) ---------------------------------------------------------
    [[nodiscard]] DiskAttachResult attach_disk(const std::filesystem::path& directory,
                                               std::string_view fingerprint);
    [[nodiscard]] bool disk_attached() const noexcept { return store_ != nullptr; }
    [[nodiscard]] CuFileQueue::Mode disk_mode() const;
    [[nodiscard]] bool start_fetch(runtime::prefix_cache::SnapshotRef snapshot,
                                   std::span<const runtime::prefix_cache::NodeRef> path);
    [[nodiscard]] bool fetch_running() const noexcept { return fetch_ && !fetch_->ready; }
    [[nodiscard]] bool background_pending() const noexcept;
    void set_diagnostics(const DiagnosticObserver& observer) { diagnostics_ = observer; }
    [[nodiscard]] bool disk_capture_pending(std::span<const runtime::prefix_cache::NodeRef> path,
                                            std::span<const TokenId> tokens) const;
    [[nodiscard]] bool fetch_holds(runtime::prefix_cache::SnapshotRef snapshot) const noexcept {
        return fetch_ && fetch_->ready && fetch_->snapshot == snapshot;
    }
    [[nodiscard]] std::uint64_t
    fetched_bytes(const runtime::prefix_cache::MatchCandidate& candidate) const noexcept;
    void release_fetch() noexcept;
    [[nodiscard]] bool disk_unreadable(runtime::prefix_cache::SnapshotRef snapshot) const noexcept;
    [[nodiscard]] DiskSpillResult spill_for_shutdown(const CancellationView& abandoned);

    // PrefixIndexBackend
    void release_device_block(std::uint32_t device_id) noexcept override;
    void release_snapshot(runtime::prefix_cache::SnapshotRef snapshot) noexcept override;
    void drop_snapshot_device_image(runtime::prefix_cache::SnapshotRef snapshot) noexcept override;
    void release_disk_record(std::span<const std::uint32_t> slots) noexcept override;
    void disk_record_replaced(runtime::prefix_cache::NodeRef node) noexcept override;

private:
    static constexpr std::uint32_t kNoRegion = UINT32_MAX;
    static constexpr std::uint32_t kNoLane   = UINT32_MAX;

    struct GpuLaneSlot {
        bool active                   = false;
        std::uint64_t pending_capture = 0;
        bool staged_mirror            = false;
        std::optional<runtime::prefix_cache::SnapshotRef> snapshot;
        std::uint64_t last_use_tick   = 0;
        double claim                  = 0.0;
    };

    struct ImageTarget {
        runtime::prefix_cache::HostImageReservation host;
        std::optional<runtime::prefix_cache::DiskImageReservation> disk;
        std::uint32_t region = kNoRegion;
    };

    struct PendingCapture {
        Capture capture;
        ImageTarget image;
        std::vector<cudaEvent_t> events;
        std::byte* staging                  = nullptr;
        std::uint32_t source_lane           = kNoLane;
        std::optional<std::uint32_t> gpu_lane;
        cudaEvent_t header_done             = nullptr;
        bool writes_issued                  = false;
        std::uint32_t writes                = 0;
        bool write_failed                   = false;
        cudaEvent_t deferred                = nullptr;
    };

    struct StagedCapture {
        ImageTarget image;
        bool tail                  = false;
        std::uint32_t source_lane  = kNoLane;
        std::optional<std::uint32_t> gpu_lane;
        std::vector<cudaEvent_t> events;
        std::uint32_t copied       = 0;
    };

    [[nodiscard]] std::optional<std::uint32_t>
    acquire_gpu_mirror_lane(std::uint32_t src_lane, double claim, bool exact_only,
                            std::optional<runtime::prefix_cache::SnapshotRef> supersedes =
                                std::nullopt) noexcept;
    [[nodiscard]] bool lane_has_inflight_io(std::uint32_t lane) const noexcept;
    void clear_gpu_pending_mirror(std::uint32_t lane) noexcept;

    [[nodiscard]] std::vector<std::byte*> image_segments(const ImageTarget& image) const;
    [[nodiscard]] std::byte* tail_record(const ImageTarget& image) const;
    [[nodiscard]] std::uint32_t tail_group(const ImageTarget& image) const;
    [[nodiscard]] std::optional<ImageTarget> reserve_image(bool tail, double claim);
    void release_image(ImageTarget&& image) noexcept;
    void write_header(const ImageTarget& image, const PackedStateHeader& header,
                      cudaStream_t stream);
    void copy_tail_page_to_record(DeviceKVPageHandle page, std::byte* record, std::uint32_t group,
                                  cudaStream_t stream) const;
    void copy_capture_group(std::uint32_t group, std::uint32_t lane, const HostImage& destination,
                            std::byte* tail_record, std::uint32_t tail_group,
                            std::optional<DeviceKVPageHandle> tail_page);
    void copy_prompt_end(PendingCapture& c, cudaEvent_t after);
    bool start_deferred(PendingCapture& c, bool& dropped);

    struct PendingWrite {
        std::vector<runtime::prefix_cache::NodeRef> nodes;
        cudaEvent_t done = nullptr;
    };

    struct PageCopy {
        DeviceKVPageHandle page;
        std::byte* record   = nullptr;
        std::uint32_t group = 0;
    };

    struct RestoreBatch {
        bool open = false;
        RestoreTicket ticket;
        std::vector<runtime::prefix_cache::NodeRef> nodes;
        std::vector<runtime::prefix_cache::NodeRef> pins;
        std::vector<runtime::prefix_cache::SnapshotRef> snapshot_pins;
        std::vector<std::uint32_t> regions;
        std::vector<PageCopy> pages;
        std::optional<runtime::prefix_cache::SnapshotRef> image;
        std::uint32_t image_region = kNoRegion;
        std::uint32_t image_lane   = 0;
        std::vector<cudaEvent_t> events;
    };

    struct Region {
        DeviceBuffer image;
        PinnedHostBuffer header;
        std::uint32_t users = 0;
    };

    struct DiskIo {
        enum class Kind : std::uint8_t { Capture, Block, Image, FetchImage, FetchBlock };
        Kind kind           = Kind::Capture;
        std::uint64_t owner = 0;
    };

    struct BlockWrite {
        enum class Stage : std::uint8_t { Queued, Copying, Writing, Done };
        Stage stage               = Stage::Queued;
        runtime::prefix_cache::NodeRef node;
        std::uint32_t slot        = runtime::prefix_cache::kNoId;
        const std::byte* host     = nullptr;
        DeviceKVPageHandle page;
        std::uint32_t staging     = kNoRegion;
        cudaEvent_t copied        = nullptr;
        bool ok                   = true;
    };

    struct Writer {
        runtime::prefix_cache::SnapshotRef snapshot;
        bool image = false;
        std::vector<runtime::prefix_cache::NodeRef> path;
        std::size_t next        = 0;
        double claim            = 0.0;
        bool image_started      = false;
        bool image_issued       = false;
        std::uint32_t writes    = 0;
        bool ok                 = true;
    };

    struct Fetch {
        struct Block {
            enum class Stage : std::uint8_t { Queued, Reading, Copying, Done };
            Stage stage           = Stage::Queued;
            runtime::prefix_cache::NodeRef node;
            DeviceKVPageHandle page;
            std::uint32_t slot    = runtime::prefix_cache::kNoId;
            std::uint32_t slab    = runtime::prefix_cache::kNoId;
            std::uint32_t staging = kNoRegion;
            cudaEvent_t copied    = nullptr;
            bool ok               = true;
        };

        runtime::prefix_cache::SnapshotRef snapshot;
        std::vector<runtime::prefix_cache::NodeRef> path;
        std::vector<Block> blocks;
        bool host              = false;
        bool image_fill        = false;
        std::uint32_t region   = kNoRegion;
        bool tail              = false;
        std::uint32_t reads    = 0;
        cudaEvent_t header     = nullptr;
        cudaEvent_t tail_copy  = nullptr;
        bool header_copied     = false;
        bool failed            = false;
        bool ready             = false;
        std::chrono::steady_clock::time_point expires;
    };

    struct JournalWait {
        runtime::prefix_cache::NodeRef node;
        runtime::prefix_cache::SnapshotRef snapshot;
    };

    [[nodiscard]] std::uint32_t allocate_block_id(DeviceKVPageLease&& lease);
    [[nodiscard]] std::byte* slab(std::uint32_t id) const noexcept;
    [[nodiscard]] std::uint32_t slab_group(std::uint32_t id) const noexcept {
        return id / host_.slabs_per_chunk;
    }
    [[nodiscard]] cudaEvent_t take_event();
    void recycle(cudaEvent_t event) noexcept;
    void finish_restore(RestoreBatch& batch) noexcept;
    void copy_pages_from_host(std::span<const PageCopy> copies, std::size_t plane_begin,
                              std::size_t plane_end, cudaStream_t stream) const;
    void publish_capture(PendingCapture& c);

    // Disk tier helpers (tiered_disk.cpp)
    [[nodiscard]] std::byte* region_base(std::uint32_t region) const noexcept;
    [[nodiscard]] std::optional<std::uint32_t> take_region() noexcept;
    void release_region(std::uint32_t region) noexcept;
    [[nodiscard]] std::size_t staging_offset(std::uint32_t staging) const noexcept;
    [[nodiscard]] std::byte* staging_record(std::uint32_t staging) const noexcept;
    [[nodiscard]] bool disk_writable() const noexcept;
    void submit_disk(CuFileQueue::Op op, std::uint32_t slot, std::size_t bytes, void* buffer,
                     std::size_t buffer_offset, DiskIo io);
    void reap_disk();
    void issue_capture_writes(PendingCapture& c);
    bool queue_block_write(runtime::prefix_cache::NodeRef node, double claim);
    void service_block_writes();
    bool start_writer(runtime::prefix_cache::SnapshotRef snapshot, bool image);
    void service_writer();
    bool start_host_fetch(runtime::prefix_cache::SnapshotRef snapshot,
                          std::span<const runtime::prefix_cache::NodeRef> path, bool image,
                          std::span<const runtime::prefix_cache::NodeRef> blocks);
    void service_fetch();
    void finish_host_fetch();
    void finish_fetch();
    [[nodiscard]] bool journalable(runtime::prefix_cache::NodeRef node) const;
    void service_journal();
    void service_replaced();
    void poll_disk();
    [[nodiscard]] bool disk_writes_pending() const noexcept;
    void drain_disk();
    void disk_trace(const char* format, ...) const noexcept;

    runtime::prefix_cache::TapPlannerConfig taps_;
    DeviceKVPagePool* pool_         = nullptr;
    const StateImageAdapter* lanes_ = nullptr;
    TieredHostLayout host_;
    std::uint32_t disk_slots_       = 0;
    std::vector<PinnedHostBuffer> chunks_;
    cudaStream_t transfer_          = nullptr;
    cudaStream_t producer_          = nullptr;
    cudaStream_t restore_stream_    = nullptr;
    std::vector<std::optional<DeviceKVPageLease>> blocks_;
    std::vector<std::uint32_t> free_blocks_;
    std::vector<std::int32_t> node_block_meta_;
    std::vector<PackedStateHeader> snapshot_headers_;
    std::vector<GpuLaneSlot> gpu_lanes_;
    std::uint64_t gpu_tick_         = 0;
    std::deque<PendingCapture> captures_;
    std::map<std::uint64_t, StagedCapture> staged_;
    std::uint64_t next_staged_      = 1;
    std::deque<PendingWrite> writes_;
    std::unordered_map<std::uint64_t, runtime::prefix_cache::PublishResult> published_;
    RestoreBatch restore_;
    std::deque<RestoreBatch> landing_;
    std::uint64_t next_ticket_      = 1;
    std::vector<cudaEvent_t> spare_events_;
    std::vector<std::byte*> prompt_end_slots_;
    std::vector<PinnedHostBuffer> prompt_end_headers_;

    std::unique_ptr<DiskStore> store_;
    bool disk_broken_               = false;
    std::vector<Region> regions_;
    DeviceBuffer block_staging_device_;
    std::optional<PinnedHostBuffer> block_staging_host_;
    std::byte* block_staging_       = nullptr;
    std::vector<std::uint32_t> free_staging_;
    std::unordered_map<std::uint64_t, DiskIo> disk_io_;
    std::uint64_t next_disk_tag_    = 1;
    std::vector<CuFileQueue::Completion> completions_;
    std::map<std::uint64_t, BlockWrite> block_writes_;
    std::uint64_t next_block_write_ = 1;
    std::optional<Writer> writer_;
    std::deque<runtime::prefix_cache::SnapshotRef> path_jobs_;
    bool writer_scans_              = true;
    std::uint64_t scanned_epoch_    = UINT64_MAX;
    std::chrono::steady_clock::time_point next_writer_scan_{};
    std::uint64_t writer_refused_epoch_ = UINT64_MAX;
    std::vector<runtime::prefix_cache::SnapshotRef> writer_refused_;
    std::optional<Fetch> fetch_;
    std::vector<runtime::prefix_cache::SnapshotRef> unreadable_;
    std::vector<bool> slot_journaled_;
    std::unordered_map<std::uint32_t, runtime::prefix_cache::SnapshotRef> journaled_snapshots_;
    std::deque<JournalWait> journal_waits_;
    std::vector<runtime::prefix_cache::NodeRef> replaced_;

    DiagnosticObserver diagnostics_;
    TieredCacheCounters counters_;
    std::optional<runtime::prefix_cache::PrefixCacheIndex> index_;
};

} // namespace infernix::models::common::prefix
