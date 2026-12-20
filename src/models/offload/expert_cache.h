#pragma once

// Host side of the offload tier's expert cache (docs/maintainer/moe-offload-design.md
// §4): the LFRU policy, the device residency-entry encoding, and the frame pool with epoch-based
// reuse. Pure host logic with no CUDA dependency; the transfer agent drives it and turns its
// decisions into copy-stream commands.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::offload::expert_cache {

// ---------------------------------------------------------------------------- residency entries

enum class ResidencyState : std::uint32_t { kAbsent = 0, kLoading = 1, kReady = 2 };

// residency[layer * 512 + expert], one u32 of the host-side table (the device reads the I32
// frame table, moe-offload-design.md §4.2):
//   bits 31-30 state, 29-24 generation (incremented on every state change), 23-0 frame.
struct ResidencyEntry {
    ResidencyState state = ResidencyState::kAbsent;
    std::uint32_t generation = 0; // 6 bits
    std::uint32_t frame      = 0; // 24 bits

    static constexpr std::uint32_t kMaxFrame = (1U << 24) - 1;

    [[nodiscard]] std::uint32_t encode() const;
    [[nodiscard]] static ResidencyEntry decode(std::uint32_t word);
    // The next entry in the state machine; the generation advances modulo 64.
    [[nodiscard]] ResidencyEntry next(ResidencyState state, std::uint32_t frame) const;
};

// ---------------------------------------------------------------------------- LFRU

// Zhang (arXiv 2608.07911): score = f / (now - last + 1) with f a global use count that is never
// reset on eviction; the clock advances once per routed layer call. With a halving period every
// count halves exactly (a binary64 fraction; below kCountFloor it becomes 0) each that many ticks,
// so f weighs recent use. Victims are the lowest (score, key) residents outside the current group,
// scores compared as IEEE binary64, which is what tools/expert_cache_replay's LFRU does, decision
// for decision.
class LfruPolicy {
public:
    // Which missing keys may be admitted (the SSD tier: only keys with a host copy can be loaded).
    // Every routed key counts as used either way.
    using Admissible = std::function<bool(std::uint32_t)>;

    // halving_period > 0 halves every count each that many ticks (moe-offload-design.md §4.3).
    // When recency_scale > 0, scores use LRFU-Blend:
    //   score = f * (1 + recency_weight / ((now - last) / recency_scale + 1)),
    // which keeps frequency dominant across multi-layer ticks while still strictly decreasing
    // monotonically with age so the low-set victim search remains exact.
    LfruPolicy(std::uint32_t num_keys, std::uint32_t capacity, std::uint32_t halving_period = 0,
               double recency_scale = 0.0, double recency_weight = 0.0);
    // Halved counts below this become 0 (they never reach subnormals, which would slow the scan).
    static constexpr double kCountFloor = 1.0 / 1024.0;

    struct Step {
        std::vector<std::uint32_t> hits;
        std::vector<std::uint32_t> misses;   // every routed key that was not resident
        std::vector<std::uint32_t> admitted; // misses made resident by this step
        std::vector<std::uint32_t> victims;  // residents evicted to make room
    };

    // One routed layer call: `group` holds its distinct keys (the union over the round's columns).
    // `admission_budget` limits how many misses become resident (the DRAM/PCIe token bucket);
    // the highest-score misses are admitted first, and only if they outrank the victim they
    // replace. An unlimited budget reproduces the replay tool's on-demand LFRU exactly. With
    // `admissible`, misses it rejects stay non-resident (out.misses still lists them). With
    // `evictable` (the SSD tier's eviction gate) admission is always the budgeted one-victim loop,
    // and it stops at the first victim the gate refuses.
    void step(std::span<const std::uint32_t> group, Step& out,
              std::size_t admission_budget = static_cast<std::size_t>(-1), const Admissible* admissible = nullptr,
              const Admissible* evictable = nullptr);

    // Prompt seeding (moe-offload-design.md §4.3): adds amounts[i] to keys[i]'s count and marks it used now,
    // with no clock tick (the prompt's prefill calls ticked already) and no admission: the credit
    // ranks later admissions and evictions.
    void credit(std::span<const std::uint32_t> keys, std::span<const double> amounts);

    // Promote a non-resident key (for example a staged prefetch whose frame changes role).
    // Returns the victim, or nothing when the pool still has room; false (no victim) when every
    // resident is protected or pinned, so the caller refuses the promotion instead.
    bool promote(std::uint32_t key, std::span<const std::uint32_t> protect, std::optional<std::uint32_t>& victim);

    [[nodiscard]] bool resident(std::uint32_t key) const { return slot_[key] != kNone; }
    [[nodiscard]] std::size_t resident_count() const { return residents_.size(); }
    [[nodiscard]] std::uint32_t capacity() const { return capacity_; }
    [[nodiscard]] std::uint64_t now() const { return now_; }
    [[nodiscard]] std::uint64_t last(std::uint32_t key) const { return last_[key]; }
    [[nodiscard]] double recency_scale() const { return recency_scale_; }
    [[nodiscard]] double score(std::uint32_t key) const;
    [[nodiscard]] double count(std::uint32_t key) const { return count_[key]; }
    [[nodiscard]] std::uint32_t num_keys() const { return static_cast<std::uint32_t>(count_.size()); }
    [[nodiscard]] std::span<const std::uint32_t> residents() const { return residents_; }

    // Lowest (score, key) unpinned resident outside `protect`, without evicting it.
    [[nodiscard]] std::optional<std::uint32_t> peek_victim(std::span<const std::uint32_t> protect);
    // Inserts a non-resident key when resident_count() < capacity(); false otherwise.
    bool admit_free(std::uint32_t key);

    // Seeds residency and counts, for example from a saved state or a shipped profile.
    void seed(std::span<const std::uint32_t> resident_keys, std::span<const std::uint32_t> counts);

    // Pins keys (an explicit placement's vram set: --vram-experts / --expert-placement): they are
    // never eviction victims, so exactly the placed set stays resident and admissions stop while
    // only they remain. Pinning a non-resident key still counts its uses; it never enters on its own.
    void pin_keys(std::span<const std::uint32_t> keys);
    [[nodiscard]] bool pinned(std::uint32_t key) const { return !pinned_.empty() && pinned_[key] != 0; }
    [[nodiscard]] std::size_t pinned_count() const;

    // Changes the capacity (the frame pool grew or shrank). Shrinking evicts the lowest-score
    // residents, wherever their frames are, into `victims`; uses keep their counts.
    // When `layer_stride > 1`, score ties break round-robin across layers (higher layers first) so
    // lending frames does not strip a few cold layers of all resident experts.
    void set_capacity(std::uint32_t capacity, std::vector<std::uint32_t>& victims,
                      std::uint32_t layer_stride = 0);
    // Makes a resident key non-resident (its frame is lent); its count is kept.
    void evict(std::uint32_t key);

private:
    static constexpr std::uint32_t kNone = 0xFFFFFFFFU;
    [[nodiscard]] double score_at(double count, double last, double now_d) const noexcept {
        if (recency_scale_ <= 0.0) { return count / (now_d + 1.0 - last); }
        return count * (1.0 + recency_weight_ / ((now_d - last) * inv_recency_scale_ + 1.0));
    }
    void insert(std::uint32_t key);
    void erase(std::uint32_t key);
    void select_victims(std::size_t need, std::span<const std::uint32_t> protect,
                        std::vector<std::uint32_t>& out);
    // The victim search's low set (select_victims): low_ holds every unpinned resident whose score
    // can reach low_bound_ or less before tick low_until_. build_low takes the bound from the
    // kLowSize lowest scores now and admits each unpinned resident scoring at or below it at
    // low_until_: a resident's score only falls until its next use, so one left out stays above the
    // bound until then. A resident whose count or last use changes, or a key that becomes resident,
    // passes the same test (note_low); pinning empties the set. A search within low_ is the scan's
    // answer when that answer scores at or below the bound; otherwise the set is rebuilt, and when
    // a fresh set cannot answer either, every resident is scanned. A decode round's 48 calls
    // scanned all 9,125 residents for each of ~75 victims a round on upstream's Dense8 struct
    // fixture (~1 ms of host time per round).
    static constexpr std::size_t kLowSize    = 256;
    static constexpr std::uint64_t kLowTicks = 64;
    void build_low();
    void note_low(std::uint32_t key);
    // The `need` lowest (score, key) unpinned residents outside the marked keys (mark_) from low_,
    // appended to out; false when the low set cannot answer.
    bool low_victims(std::size_t need, std::vector<std::uint32_t>& out);
    bool try_low(std::size_t need, std::vector<std::uint32_t>& out);

    std::uint32_t capacity_;
    std::uint32_t halving_period_;
    double recency_scale_     = 0.0;
    double inv_recency_scale_ = 0.0;
    double recency_weight_    = 0.0;
    std::uint64_t now_ = 0;
    std::vector<double> count_; // binary64 uses, halved in place (replay.py does the same operations)
    std::vector<std::uint8_t> pinned_; // pin_keys: residents never evicted (empty: none)
    bool pinned_any_       = false;    // pin_keys set one
    std::size_t pinned_residents_ = 0;  // residents pin_keys flagged (insert/erase keep it)
    std::vector<std::uint64_t> last_;
    std::vector<std::uint32_t> slot_;      // index into residents_, or kNone
    std::vector<std::uint32_t> residents_; // dense list of resident keys
    // count_ and last_ of residents_[i] at i, so a victim search is one contiguous floating-point
    // loop. last_ is an integer below 2^53, so it and now_ - last_ + 1 are exact in binary64 and
    // every score equals score()'s.
    std::vector<double> resident_count_;
    std::vector<double> resident_last_;
    std::vector<std::uint8_t> mark_;       // scratch: the protected residents of a victim search
    std::vector<std::uint32_t> marked_;    // scratch: the keys mark_ flags
    std::vector<std::uint32_t> low_;
    std::vector<std::uint8_t> in_low_;     // per key: listed in low_ (resident or since evicted)
    std::vector<double> low_scores_;       // scratch: build_low's selection
    double low_bound_        = 0;
    std::uint64_t low_until_ = 0;
    bool low_valid_          = false;
    std::vector<std::pair<double, std::uint32_t>> scratch_;
    std::vector<double> scores_;           // scratch: residents' scores, in residents_ order
    std::vector<std::uint32_t> candidates_;
    std::vector<std::uint32_t> ranked_; // scratch: budgeted admission's candidates, best first
    std::vector<std::uint32_t> victim_; // scratch: one victim at a time
};

// What a warm start needs (moe-offload-design.md §4.3): every key's LFRU count, and the resident keys,
// highest score first.
struct SavedState {
    std::vector<std::uint32_t> counts;
    std::vector<std::uint32_t> ranked;
};

// ---------------------------------------------------------------------------- frames

// Frames of the device pool. A frame whose expert was evicted is reusable only once every round
// that might still read it has finished (moe-offload-design.md §4.4): the agent samples r_s = round_started
// after the ABSENT write is visible, and the frame returns when round_done >= r_s + D, D being the
// number of rounds that can be in flight. Frames [0, backed()) have memory; the pool can grow up
// to `max_frames` and shrink from the top (moe-offload-design.md §4.2).
class FramePool {
public:
    FramePool(std::uint32_t frames, std::uint32_t rounds_in_flight, std::uint32_t max_frames = 0);

    [[nodiscard]] std::optional<std::uint32_t> acquire();
    void release_now(std::uint32_t frame);                         // never held an expert
    void retire(std::uint32_t frame, std::uint64_t round_started_sample);
    void on_round_done(std::uint64_t round_done);
    void on_quiescent();                                            // no round in flight
    // A free frame below `limit` (a relocation target when the pool shrinks to `limit`).
    [[nodiscard]] std::optional<std::uint32_t> acquire_below(std::uint32_t limit);
    // A free frame outside [first, first + count) (a relocation target when that run is lent).
    [[nodiscard]] std::optional<std::uint32_t> acquire_outside(std::uint32_t first, std::uint32_t count);
    // Backs frames [0, frames). Growing frees the new frames; shrinking needs every frame at or
    // above `frames` free (the controller relocates their experts first).
    void resize(std::uint32_t frames);
    // Lends the free frames [first, first + count) to another user of the memory (design
    // §9.4, "Frame leases"); they are neither acquired nor resized until given back.
    void lend(std::uint32_t first, std::uint32_t count);
    void give_back(std::uint32_t first, std::uint32_t count);
    // A retired frame whose expert is being copied out (the SSD tier's demotion) is held: neither
    // freed by on_quiescent nor acquired until release_held.
    void hold(std::uint32_t frame);
    void release_held(std::uint32_t frame);

    [[nodiscard]] std::size_t free_count() const { return free_.size(); }
    [[nodiscard]] std::size_t pending_count() const { return pending_.size(); }
    [[nodiscard]] bool is_free(std::uint32_t frame) const { return state_[frame] == kFree; }
    [[nodiscard]] bool is_loaned(std::uint32_t frame) const { return state_[frame] == kLoaned; }
    [[nodiscard]] std::uint32_t loaned_count() const { return loaned_; }
    [[nodiscard]] std::uint32_t backed() const { return backed_; }
    [[nodiscard]] std::uint32_t max_frames() const { return static_cast<std::uint32_t>(state_.size()); }

private:
    enum : std::uint8_t { kFree, kHeld, kPending, kUnbacked, kLoaned, kDemoting };
    std::uint32_t rounds_in_flight_;
    std::uint32_t backed_ = 0;
    std::uint32_t loaned_ = 0;
    std::vector<std::uint32_t> free_;
    std::deque<std::pair<std::uint64_t, std::uint32_t>> pending_; // (reusable at round_done >=, frame)
    std::vector<std::uint8_t> state_;
};

// ---------------------------------------------------------------------------- controller

// The transfer agent's bookkeeping: applies LFRU decisions to the residency table and the frames,
// and emits the copy-stream commands that realize them (moe-offload-design.md §4.4). An admitted expert with no
// free frame stays queued, CPU-served meanwhile, and is loaded as soon as a frame retires; a queued
// expert that the policy evicts first is simply dropped from the queue.
class CacheController {
public:
    struct Command {
        enum class Kind : std::uint8_t {
            kWriteEntry, // cuStreamWriteValue32(residency[key], word)
            kCopy,       // DMA host record of `key` into `frame`
            kRelocate,   // device copy of `key`'s record from frame `source` into `frame`
        };
        Kind kind;
        std::uint32_t key;
        std::uint32_t frame;
        std::uint32_t word;
        std::uint32_t source = 0;
        std::uint64_t serial = 0; // kCopy: this load's serial (complete_load)
    };

    // `frames` backed now, up to `max_frames` (0: no growth); `halving_period`, `recency_scale` and
    // `recency_weight` as LfruPolicy's.
    CacheController(std::uint32_t num_keys, std::uint32_t frames, std::uint32_t slack_frames,
                    std::uint32_t rounds_in_flight, std::uint32_t max_frames = 0, std::uint32_t halving_period = 0,
                    double recency_scale = 0.0, double recency_weight = 0.0);

    // The route log of one layer call. `round_started` is the agent's latest sample.
    void on_route(std::span<const std::uint32_t> group, std::uint64_t round_started,
                  std::vector<Command>& out, std::size_t admission_budget = static_cast<std::size_t>(-1),
                  const LfruPolicy::Admissible* admissible = nullptr, const LfruPolicy::Admissible* evictable = nullptr);
    // Records one layer call's routes in the policy (advances clock and counts) without admitting or
    // evicting; misses are readable through last_misses().
    void record_route(std::span<const std::uint32_t> group);
    [[nodiscard]] std::span<const std::uint32_t> last_misses() const { return step_.misses; }
    // A prompt's weighted routes at its end (LfruPolicy::credit); issues no command.
    void credit(std::span<const std::uint32_t> keys, std::span<const double> amounts) { policy_.credit(keys, amounts); }
    // The SSD tier's demotion (moe-offload-design.md §4.6): after on_route evicted an expert and before
    // on_quiescent, its retired frame is held while its record is copied to RAM; release_held frees
    // it once the copy completed and loads queued experts into free frames.
    void hold(std::uint32_t frame) { frames_.hold(frame); }
    void release_held(std::uint32_t frame, std::vector<Command>& out);
    void on_round_done(std::uint64_t round_done, std::vector<Command>& out);
    void on_quiescent(std::vector<Command>& out);
    // Resizes the pool to `frames` while no round is in flight, every issued load has landed and no
    // frame is lent. Shrinking evicts the lowest-score residents (ABSENT writes) and relocates the
    // experts still above the new top into free frames below it (relocations precede no other
    // command); growing admits queued experts into the new frames.
    void resize(std::uint32_t frames, std::vector<Command>& out);

    // Frame lending (moe-offload-design.md §4.5): a contiguous run of frames serves another use of the memory
    // (the Vision window) and comes back later. choose_run picks the run of `count` frames whose
    // held experts have the minimum summed LFRU score (free frames score 0); lent frames are
    // ineligible, and runs over `busy` frames (targets of loads still in flight) are avoided while a
    // run without them exists. Nothing when no run fits.
    [[nodiscard]] std::optional<std::uint32_t> choose_run(std::uint32_t count, std::span<const std::uint8_t> busy) const;
    // At a quiescent boundary (no retiring frame, every issued load landed): shrinks the policy's
    // capacity by `count`, which evicts its lowest-score residents (ABSENT writes), relocates the
    // run's remaining experts into free frames outside it, and lends the run. Returns the number
    // of evicted experts.
    std::uint32_t lend(std::uint32_t first, std::uint32_t count, std::vector<Command>& out,
                       std::uint32_t layer_stride = 0);
    // Returns the run: capacity grows back and queued experts load into it. With `refill`, the
    // experts the loans evicted then load into it too, best first, while the policy has room (a
    // prefill's loans would otherwise leave decode a cache short of them until misses re-admit them);
    // `admissible` (when given) gates them. Without, the frames stay free for decode's landings.
    void give_back(std::uint32_t first, std::uint32_t count, std::vector<Command>& out, bool refill = true,
                   const LfruPolicy::Admissible* admissible = nullptr);
    // Warm start (moe-offload-design.md §4.3): sets every key's count from `counts` (empty: unchanged), then
    // loads `keys`, best first, into free frames while the policy has capacity. Before the first
    // round only. Returns the number of keys loaded.
    std::uint32_t seed(std::span<const std::uint32_t> keys, std::span<const std::uint32_t> counts,
                       std::vector<Command>& out);
    // Fill-phase landing (moe-offload-design.md §4.4). reserve_free pops up to `count` free frames into
    // `out` while the policy has room for that many more residents (the LFRU state is untouched)
    // and returns how many it reserved. adopt makes `key`, copied into the reserved `frame` during
    // a round, resident there: READY in the table, admitted by the policy (a victim outside
    // `protect` is evicted as in on_route), a queued load of it dropped; false when the key is
    // already loading or resident elsewhere (the caller then releases the frame). release returns
    // a reserved frame that received no expert.
    std::uint32_t reserve_free(std::uint32_t count, std::vector<std::uint32_t>& out);
    // Evicts up to `count` unpinned ready residents with zero use count (cold startup placeholders),
    // retiring their frames so demotion frees them for fill-phase landing. Sets `any_remaining` when
    // another such resident remains in the pool.
    std::uint32_t evict_unused(std::uint32_t count, std::uint64_t round_started, std::vector<Command>& out,
                               bool& any_remaining, const LfruPolicy::Admissible* evictable = nullptr);
    bool adopt(std::uint32_t key, std::uint32_t frame, std::span<const std::uint32_t> protect,
               std::uint64_t round_started, std::vector<Command>& out);
    // Adopts `key` into a reserved `frame` without evicting (requires room in the policy).
    bool adopt_free(std::uint32_t key, std::uint32_t frame, std::vector<Command>& out);
    // Evicts a specific resident key and retires its frame; no-op when not resident.
    void evict_key(std::uint32_t key, std::uint64_t round_started, std::vector<Command>& out);
    // Admits an absent key into the policy (when it has room) and queues its load for drain_queue.
    bool enqueue_admit(std::uint32_t key);
    void release(std::uint32_t frame);
    [[nodiscard]] std::uint32_t loaned_frames() const { return frames_.loaned_count(); }
    // The longest run of backed frames none of which is lent: the most one more lease can take, since
    // a lease is one contiguous run (an earlier lease in the middle of the pool splits the rest).
    [[nodiscard]] std::uint32_t longest_unloaned_run() const;
    // The key held in `frame`, or nothing.
    [[nodiscard]] std::optional<std::uint32_t> frame_key(std::uint32_t frame) const;

    [[nodiscard]] std::uint32_t frames() const { return frames_.backed(); }
    [[nodiscard]] std::uint32_t free_frames() const { return static_cast<std::uint32_t>(frames_.free_count()); }
    [[nodiscard]] const ResidencyEntry& entry(std::uint32_t key) const { return table_[key]; }
    [[nodiscard]] const LfruPolicy& policy() const { return policy_; }
    [[nodiscard]] LfruPolicy& policy() { return policy_; }
    [[nodiscard]] std::size_t queued_loads() const { return queued_.size(); }
    // Keys admitted and waiting for a free frame (their load is not issued yet).
    [[nodiscard]] const std::deque<std::uint32_t>& queued_keys() const { return queued_; }
    // Whether the copy issued as (key, frame, serial) may be published: the key is still READY in
    // that frame from that very load. A key can be evicted and re-admitted into the same frame
    // while an earlier copy is in flight (the ABA case); only the newest copy's data is current.
    [[nodiscard]] bool complete_load(std::uint32_t key, std::uint32_t frame, std::uint64_t serial) const;

private:
    void load(std::uint32_t key, std::uint32_t frame, std::vector<Command>& out);
    void drain_queue(std::vector<Command>& out);
    // ABSENT write for a resident key; its frame no longer holds it.
    std::uint32_t make_absent(std::uint32_t key, std::vector<Command>& out);

    static constexpr std::uint32_t kNoKey = 0xFFFFFFFFU;

    LfruPolicy policy_;
    std::uint32_t slack_;
    FramePool frames_;
    std::vector<ResidencyEntry> table_;
    std::deque<std::uint32_t> queued_;
    std::vector<std::uint8_t> is_queued_;
    std::vector<std::uint64_t> load_serial_; // per key: the serial of its latest issued copy
    std::vector<std::uint32_t> frame_key_;   // per frame: the key it holds, or kNoKey
    std::vector<std::uint32_t> lent_victims_; // keys the outstanding loans evicted, lowest score first
    std::uint64_t next_serial_ = 0;
    LfruPolicy::Step step_;
};

} // namespace infernix::models::offload::expert_cache
