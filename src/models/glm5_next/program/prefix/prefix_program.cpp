// The Program side of Glm5Next's prefix cache (docs/maintainer/glm5_3-flash-design.md §12):
// admission against the index, activation with per-layer restores, block publication, Host-born
// taps and the prompt-end captures of the zero-token resume, and release. The binding
// (prefix/prefix_cache.h) moves the bytes.
//
// Exactness (the phase-aligned chunking): GLM's BF16 projection routes are chosen by call width,
// so a resumed request's bits equal the publishing run's only when its calls from the resume
// frontier repeat the publishing run's call boundaries. Every tap lands on the chunk grid — a
// multiple of the prefill chunk — which is exactly the publishing run's call grid, so a resume
// from any tap replays the same call widths over the same restored state, and a snapshot's bits
// are the publishing run's at every position it covers. The prompt-end capture holds the prefill
// transition's own state (and the head's saved residual), so an exact repeat regenerates its
// first token with no prefill and continues on the decode grid the cold run used. There are no
// endpoint snapshots: decode-computed state at a position differs from prefill-computed state
// there (route by width), so a resume from one would not equal a cold run of the transcript.

#include "models/glm5_next/program/program_impl.h"
#include "models/common/prefix/block_keys.h"
#include "models/common/prefix/program_helpers.h"
#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace infernix::models::glm5_next::detail {

namespace pc = runtime::prefix_cache;

namespace {

constexpr std::uint32_t kBlock = pc::kBlockTokens;
// Blocks one prefetch batch copies at most (one page each).
constexpr std::uint32_t kPrefetchBatchBlocks = 256;

} // namespace

// A branch tap (prefix_select) needs the prompt to share at least this many cached tokens past
// its resume frontier.
inline constexpr std::uint32_t kBranchTapMinTokens = 1024;

// ---- construction ------------------------------------------------------------------------------------

void ProgramImpl::create_prefix_cache(std::uint64_t& allocated) {
    if (!options_.prefix_cache) { return; }
    const auto lanes = static_cast<std::uint32_t>(options_.max_concurrency);
    // A DFlash2 drafter's context ring: per layer, one lane's K and V (the lane is outermost).
    prefix::DraftRingGeometry ring;
    std::vector<std::byte*> ring_k, ring_v;
    if (ring_) {
        ring.layers = ring_->layer_count();
        for (std::uint32_t l = 0; l < ring.layers; ++l) {
            const CyclicKVCacheLayerView view = ring_->layer_view(l);
            ring.k_bytes                      = view.k.bytes() / lanes;
            ring.v_bytes                      = view.v.bytes() / lanes;
            ring_k.push_back(static_cast<std::byte*>(view.k.data));
            ring_v.push_back(static_cast<std::byte*>(view.v.data));
        }
    }
    // The indexer's ring: per MLA block the raw keys and gates of the incomplete pool, two planes
    // whose lane is the innermost axis.
    const std::size_t index_bytes       = static_cast<std::size_t>(c_.indexer.head_dim) * 64U * 2U;
    const std::size_t index_plane_bytes = index_bytes * lanes;
    image_layout_ = std::make_unique<prefix::StateImageLayout>(
        prefix::plan_state_image(prefix::state_image_spec(c_, ring, dim(c_.residual_width()) * 2U)));
    lane_image_ = std::make_unique<prefix::LaneStateImage>(
        *image_layout_,
        prefix::LaneStateBuffers{.kda               = kda_.get(),
                                 .lanes             = lanes,
                                 .index_ring        = static_cast<std::byte*>(index_ring_.p),
                                 .index_plane_bytes = index_plane_bytes,
                                 .head_saved        = static_cast<std::byte*>(head_saved_.p),
                                 .ring_k            = std::move(ring_k),
                                 .ring_v            = std::move(ring_v)});
    image_adapter_ = std::make_unique<prefix::Glm5StateImageAdapter>(*lane_image_, kv_geometry_);
    common::prefix::TieredCacheConfig config;
    config.index.cost = options_.prefix_cost;
    config.taps       = options_.prefix_taps;
    config.kv_pages   = plan_.kv_pages;
    prefix_ = std::make_unique<common::prefix::TieredPrefixCache>(
        config, *pool_, kv_geometry_.geometry, *image_adapter_, options_.prefix_host_bytes,
        options_.prefix_disk_bytes);
    prefix_->set_compute_stream(device_.stream);
    prefix_->set_diagnostics(options_.diagnostics);
    allocated += prefix_->disk_staging_bytes();
    // The zero-token resume's prompt-end captures stage their image through fixed Device slots (a
    // lane's replayed decode graphs cannot wait on capture events): two cover a burst of
    // concurrent prompt ends, a third skips and counts.
    const std::uint32_t slots = std::min(lanes, 2U);
    std::vector<std::byte*> bytes;
    prompt_end_staging_.reserve(slots);
    bytes.reserve(slots);
    for (std::uint32_t s = 0; s < slots; ++s) {
        prompt_end_staging_.emplace_back();
        allocate(prompt_end_staging_.back(), image_layout_->image_bytes, allocated);
        bytes.push_back(static_cast<std::byte*>(prompt_end_staging_.back().p));
    }
    prefix_->set_prompt_end_staging(std::move(bytes));
}

PrefixCacheDiskOpen ProgramImpl::attach_prefix_cache_disk(const std::filesystem::path& directory,
                                                          std::string_view fingerprint) {
    if (!prefix_ || prefix_->disk_slots() == 0) {
        throw std::logic_error("Glm5Next: no prefix cache Disk tier was sized");
    }
    const common::prefix::DiskAttachResult opened = prefix_->attach_disk(directory, fingerprint);
    return PrefixCacheDiskOpen{.mode              = cufile_mode_name(opened.mode),
                               .reset_reason      = opened.reset_reason,
                               .damaged           = opened.damaged,
                               .blocks            = opened.blocks,
                               .snapshots         = opened.snapshots,
                               .dropped_blocks    = opened.dropped_blocks,
                               .dropped_snapshots = opened.dropped_snapshots,
                               .bytes             = opened.bytes,
                               .staging_bytes     = prefix_->disk_staging_bytes(),
                               .seconds           = opened.seconds};
}

void ProgramImpl::spill_prefix_cache_for_shutdown() noexcept {
    if (!prefix_ || !prefix_->disk_attached()) { return; }
    try {
        device_.synchronize();
        prefix_->drain();
        const PrefixCacheSaveControl& control = options_.prefix_save;
        if (!control.begin()) {
            prefix_shutdown_spill_ = PrefixCacheDiskSpill{.message = "abandoned before it began"};
            return;
        }
        struct Ended {
            const PrefixCacheSaveControl& control;
            bool saved = false;
            ~Ended() { control.end(saved); }
        } ended{control};
        const common::prefix::DiskSpillResult spilled = prefix_->spill_for_shutdown(
            CancellationView([&control] { return control.abandoned(); }));
        prefix_shutdown_spill_ = PrefixCacheDiskSpill{.ok        = spilled.ok,
                                                      .message   = spilled.message,
                                                      .blocks    = spilled.blocks,
                                                      .snapshots = spilled.snapshots,
                                                      .bytes     = spilled.bytes,
                                                      .seconds   = spilled.seconds};
        ended.saved            = spilled.ok;
    } catch (const std::exception& error) {
        prefix_shutdown_spill_ = PrefixCacheDiskSpill{.message = error.what()};
    } catch (...) {
        prefix_shutdown_spill_ = PrefixCacheDiskSpill{.message = "unknown error"};
    }
}

void ProgramImpl::background_poll() {
    if (prefix_) { prefix_->poll(); }
}

bool ProgramImpl::background_pending() const noexcept {
    return prefix_ && prefix_->background_pending();
}

void ProgramImpl::pc_make_room(std::uint32_t pages) {
    common::prefix::make_kv_room(*pool_, prefix_.get(), pages);
}

// ---- admission ---------------------------------------------------------------------------------------

// Chooses the resume source for `prompt` in lane `lane`: the deepest affordable snapshot, else the
// root, or nothing when even the root does not fit now (design §12).
std::optional<PrefixSelection> ProgramImpl::prefix_select(const PreparedPromptData& prompt,
                                                          const BasePlanImpl& base, std::uint32_t lane,
                                                          std::uint32_t max_frontier,
                                                          bool allow_off_grid) {
    pc::PrefixCacheIndex& index = prefix_->index();
    const auto n                = static_cast<std::uint32_t>(prompt.token_ids.size());
    const std::uint32_t limit   = std::min(n, max_frontier);
    const std::uint32_t E       = binding_pages(base, n);
    const auto fits = [&](PrefixSelection& s) {
        // Entries this admission pins stop being evictable: its unpinned Device path blocks and a
        // Device copy-on-write source.
        std::uint32_t evictable_on_path = 0, host_only = 0;
        const std::uint32_t k = s.frontier / kBlock;
        for (std::uint32_t b = 0; b < k; ++b) {
            const pc::NodeView view = index.node(s.path[b]);
            if (view.pins == 0 && view.device == pc::CopyState::Resident) { ++evictable_on_path; }
            if (b < s.shared && view.device != pc::CopyState::Resident) { ++host_only; }
        }
        if (s.cow_tail) {
            const pc::SnapshotView view = index.snapshot(*s.snapshot);
            if (view.tail_device_copy == pc::CopyState::Resident && view.pins == 0) { ++evictable_on_path; }
        }
        s.need                     = (E - s.shared) + host_only;
        const std::uint64_t room   = static_cast<std::uint64_t>(pool_->available_pages()) +
                                   index.device_evictable_blocks();
        return static_cast<std::uint64_t>(s.need) + evictable_on_path <= room;
    };
    std::uint32_t cached_tokens = 0; // the prompt prefix held as cached blocks
    const auto planned = [&](PrefixSelection s) {
        // Where the prompt leaves a cached path well past its resume frontier (a client re-sending
        // a long transcript with new content inserted before its end): a boundary snapshot there
        // lets the next such prompt resume at the branch instead of re-prefilling the shared
        // tokens after the frontier again.
        const std::uint32_t branch =
            cached_tokens < n && cached_tokens >= s.frontier + kBranchTapMinTokens ? cached_tokens : 0;
        s.plan          = plan_prefill(prompt, s.frontier, s.existing, true, branch);
        s.cached_tokens = cached_tokens;
        return s;
    };
    PrefixSelection root;
    root.need = E;
    if (n > 1) {
        prefix_->poll();
        pc::MatchResult match =
            index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n, allow_off_grid);
        if (prefetch_ticket_ && !prefix_->restore_events(*prefetch_ticket_).empty() &&
            std::any_of(match.candidates.begin(), match.candidates.end(),
                        [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; })) {
            // A prefetch is copying blocks this prompt resumes over: they land within a batch's
            // copy time, and skipping them would pick a shallower source.
            prefix_->await_restore(*prefetch_ticket_);
            prefetch_ticket_.reset();
            match =
                index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n, allow_off_grid);
        }
        cached_tokens = static_cast<std::uint32_t>(match.path.size()) * kBlock;
        // Every resume keeps the publishing run's call grid: a candidate's frontier is a multiple
        // of the chunk — except the prompt's own end with its head residual, the zero-token resume
        // (no prefill at all). Snapshots inside the grid (their tails) serve only that.
        const std::uint32_t chunk = static_cast<std::uint32_t>(chunk_);
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            if (c.filling_blocks != 0 || c.frontier > limit) { return true; }
            if (allow_off_grid) { return false; }
            return (c.frontier != n && c.frontier % chunk != 0) ||
                   (c.frontier == n && !c.head_residual);
        });
        // Any GPU idle-lane snapshot or landed Disk fetch needs no PCIe/Disk image transfer.
        (void)lane;
        prefix_credit(match.candidates);
        const pc::AdmissionChoice choice = index.choose(match, limit);
        std::vector<std::uint32_t> frontiers;
        for (const pc::MatchCandidate& c : match.candidates) { frontiers.push_back(c.frontier); }
        std::vector<std::size_t> order;
        if (choice.candidate) { order.push_back(*choice.candidate); }
        for (std::size_t i = 0; i < match.candidates.size(); ++i) {
            if (!choice.candidate || i != *choice.candidate) { order.push_back(i); }
        }
        for (const std::size_t i : order) {
            const pc::MatchCandidate& c = match.candidates[i];
            PrefixSelection s;
            s.snapshot = c.snapshot;
            s.frontier = c.frontier;
            s.path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
            const std::uint32_t k = c.frontier / kBlock;
            s.shared              = k;
            if (c.frontier % kBlock != 0) { s.cow_tail = true; }
            s.image_restore = !prefix_->gpu_snapshot_lane(c.snapshot).has_value();
            s.existing      = frontiers;
            if (c.frontier == limit) {
                // Either the zero-token resume at the prompt's own end (with head residual) or a
                // zero-replay resume at a paused request's frontier: no prefill calls needed.
                if (fits(s)) {
                    s.cached_tokens = cached_tokens;
                    return s;
                }
                continue;
            }
            if (fits(s)) { return planned(std::move(s)); }
        }
        if (!match.candidates.empty() && prefix_->transfers_pending()) {
            // Blocks pinned only by in-flight Host writes become evictable once those land: a
            // cached source is not given up for the root while a finished lane's writes land.
            prefix_->drain();
            for (std::size_t i : order) {
                const pc::MatchCandidate& c = match.candidates[i];
                PrefixSelection s;
                s.snapshot = c.snapshot;
                s.frontier = c.frontier;
                s.path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
                const std::uint32_t k = c.frontier / kBlock;
                s.shared              = k;
                if (c.frontier % kBlock != 0) { s.cow_tail = true; }
                s.image_restore = !prefix_->gpu_snapshot_lane(c.snapshot).has_value();
                s.existing      = frontiers;
                if (c.frontier == limit) {
                    if (fits(s)) {
                        s.cached_tokens = cached_tokens;
                        return s;
                    }
                    continue;
                }
                if (fits(s)) { return planned(std::move(s)); }
            }
        }
    }
    if (fits(root)) { return planned(std::move(root)); }
    if (prefix_->transfers_pending()) {
        // Blocks pinned only by in-flight copies become evictable once those land.
        prefix_->drain();
        if (fits(root)) { return planned(std::move(root)); }
    }
    return std::nullopt;
}

// Credits what needs no transfer (GPU idle-lane slots and landed Disk fetches), then leaves only
// sources restorable now.
void ProgramImpl::prefix_credit(std::vector<pc::MatchCandidate>& candidates) const {
    for (pc::MatchCandidate& c : candidates) {
        c.disk_bytes -= std::min(c.disk_bytes, prefix_->fetched_bytes(c));
        if (prefix_->gpu_snapshot_lane(c.snapshot).has_value()) {
            std::uint64_t& bytes = c.image_on_disk_only ? c.disk_bytes : c.restore_bytes;
            bytes -= std::min<std::uint64_t>(bytes, image_layout_->image_bytes);
        }
    }
    std::erase_if(candidates, [](const pc::MatchCandidate& c) { return c.disk_bytes != 0; });
}

bool ProgramImpl::prefix_disk_fetch(const PreparedPromptData& prompt,
                                    std::uint32_t maximum_frontier, bool allow_off_grid) {
    if (!prefix_->disk_attached()) { return false; }
    constexpr double kDiskWaitSeconds = 5.0;
    const auto start                  = std::chrono::steady_clock::now();
    const bool idle = std::all_of(lanes_.begin(), lanes_.end(),
                                  [](const Lane& lane) { return lane.phase == Phase::Free; });
    while (prefix_disk_pending(prompt, maximum_frontier, allow_off_grid)) {
        if (!idle) { return true; }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >
            kDiskWaitSeconds) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return false;
}

bool ProgramImpl::prefix_disk_pending(const PreparedPromptData& prompt,
                                      std::uint32_t maximum_frontier, bool allow_off_grid) {
    prefix_->poll();
    if (prefix_->fetch_running()) { return true; }
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n <= 1 || prompt.block_hashes.size() != n / kBlock) { return false; }
    const std::uint32_t limit   = std::min(n, maximum_frontier);
    pc::PrefixCacheIndex& index = prefix_->index();
    pc::MatchResult match =
        index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n, allow_off_grid);
    if (prefix_->disk_capture_pending(match.path, prompt.token_ids)) { return true; }
    const std::uint32_t chunk = static_cast<std::uint32_t>(chunk_);
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
        if (c.filling_blocks != 0 || c.frontier > limit || prefix_->disk_unreadable(c.snapshot)) {
            return true;
        }
        if (allow_off_grid) { return false; }
        return (c.frontier != n && c.frontier % chunk != 0) ||
               (c.frontier == n && !c.head_residual);
    });
    for (pc::MatchCandidate& c : match.candidates) {
        c.disk_bytes -= std::min(c.disk_bytes, prefix_->fetched_bytes(c));
        if (prefix_->gpu_snapshot_lane(c.snapshot).has_value() && c.image_on_disk_only) {
            c.disk_bytes -= std::min<std::uint64_t>(c.disk_bytes, image_layout_->image_bytes);
        }
    }
    const pc::AdmissionChoice choice = index.choose(match, limit);
    if (!choice.candidate) { return false; }
    const pc::MatchCandidate& c = match.candidates[*choice.candidate];
    if (c.disk_bytes == 0) { return false; }
    const std::span<const pc::NodeRef> path(match.path.data(), c.path_blocks);
    return prefix_->start_fetch(c.snapshot, path);
}

std::uint32_t ProgramImpl::hybrid_prefetch_room() const noexcept {
    if (!prefix_ || !prefix_->host_tier()) { return 0U; }
    return pool_->available_pages() + prefix_->index().device_backed_evictable_blocks();
}

// The blocked FIFO head's Host-only blocks are copied into spare Device cache while it waits
// (hybrid-prefix-cache-spec §6.6): its matched path is pinned while room is made from free pages
// and Host-backed cached blocks, least recently used first, so a prefetch never waits for a
// transfer, never grows the pool into the expert frames, and never drops a block's last copy.
std::optional<std::uint32_t> ProgramImpl::hybrid_prefetch(const RequestBasePlan& base) {
    if (!prefix_ || !prefix_->host_tier() || base.impl_ == nullptr || !base.impl_->reuse || !base.impl_->prompt) {
        return 0U;
    }
    if (transaction_lane_ || prefix_->restore_open()) { return std::nullopt; }
    prefix_->poll();
    if (prefetch_ticket_ && !prefix_->restore_events(*prefetch_ticket_).empty()) { return std::nullopt; }
    prefetch_ticket_.reset();
    const auto& prompt = PreparedPromptAccess::view(*base.impl_->prompt);
    const auto n       = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n <= 1 || prompt.block_hashes.size() != n / kBlock) { return 0U; }
    // The source the admission would choose now, as in prefix_select.
    pc::PrefixCacheIndex& index = prefix_->index();
    pc::MatchResult match       = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
    const std::uint32_t chunk   = static_cast<std::uint32_t>(chunk_);
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
        return c.filling_blocks != 0 ||
               (c.frontier != n && c.frontier % chunk != 0) || (c.frontier == n && !c.head_residual);
    });
    const pc::AdmissionChoice choice = index.choose(match, n);
    if (!choice.candidate || match.candidates[*choice.candidate].host_only_blocks == 0) { return 0U; }
    const std::span<const pc::NodeRef> path(match.path.data(), match.candidates[*choice.candidate].path_blocks);
    index.acquire_path(path);
    std::uint32_t started = 0;
    try {
        std::uint32_t wanted = std::min(match.candidates[*choice.candidate].host_only_blocks, kPrefetchBatchBlocks);
        while (pool_->available_pages() < wanted && index.evict_backed_device_blocks(1) != 0) {}
        wanted = std::min(wanted, pool_->available_pages());
        std::optional<DeviceKVPageReservation> reservation;
        if (wanted != 0) { reservation = pool_->reserve(wanted); }
        if (reservation) {
            std::vector<DeviceKVPageLease> pages;
            pages.reserve(wanted);
            pool_->materialize(*reservation, wanted, pages);
            prefix_->open_restore(device_.stream);
            for (const pc::NodeRef node : path) {
                if (started == wanted) { break; }
                const pc::NodeView view = index.node(node);
                if (view.device != pc::CopyState::Absent || view.host != pc::CopyState::Resident) { continue; }
                prefix_->restore_block(node, std::move(pages[started]));
                ++started;
            }
            if (started != 0) {
                prefetch_ticket_ = prefix_->submit_restore();
                prefix_->counters().prefetched_blocks += started;
            } else {
                prefix_->abort_restore();
            }
        }
    } catch (...) {
        prefix_->abort_restore();
        index.release_path(path);
        throw;
    }
    index.release_path(path);
    return started;
}

// The snapshot each queued request would resume from now, as prefix_select would choose it, is
// held in admission order (hybrid-prefix-cache-spec §9.6). A block landing for another admission
// does not change what the request needs, so filling candidates stay eligible.
void ProgramImpl::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue) {
    if (!prefix_) { return; }
    pc::PrefixCacheIndex& index = prefix_->index();
    std::vector<pc::SnapshotRef> holds;
    for (const RequestBasePlan* base : queue) {
        if (holds.size() == pc::kMaxQueueHolds) { break; }
        if (base == nullptr || base->impl_ == nullptr || !base->impl_->reuse || !base->impl_->prompt) { continue; }
        const auto& prompt = PreparedPromptAccess::view(*base->impl_->prompt);
        const auto n       = static_cast<std::uint32_t>(prompt.token_ids.size());
        if (n <= 1 || prompt.block_hashes.size() != n / kBlock) { continue; }
        pc::MatchResult match = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
        const std::uint32_t chunk = static_cast<std::uint32_t>(chunk_);
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            return c.filling_blocks != 0 ||
                   (c.frontier != n && c.frontier % chunk != 0) || (c.frontier == n && !c.head_residual);
        });
        const pc::AdmissionChoice choice = index.choose(match, n);
        if (choice.candidate) { holds.push_back(match.candidates[*choice.candidate].snapshot); }
    }
    index.set_queue_holds(holds);
}

std::uint64_t ProgramImpl::hybrid_cache_epoch() const noexcept {
    return prefix_ ? prefix_->index().snapshot_epoch() : 0U;
}

// Pins what a selection reads (its matched path up to the anchor and the snapshot) before room is
// made for it, so making room cannot evict them.
void ProgramImpl::prefix_pin(const PrefixSelection& s) {
    if (!s.snapshot) { return; }
    const std::span<const pc::NodeRef> path(s.path.data(), s.frontier / kBlock);
    if (!path.empty()) { prefix_->index().acquire_path(path); }
    prefix_->index().pin_snapshot(*s.snapshot);
}

void ProgramImpl::prefix_unpin(const PrefixSelection& s) noexcept {
    if (!s.snapshot) { return; }
    try {
        const std::span<const pc::NodeRef> path(s.path.data(), s.frontier / kBlock);
        if (!path.empty()) { prefix_->index().release_path(path); }
        prefix_->index().unpin_snapshot(*s.snapshot);
    } catch (...) {}
}

// Activates a pinned selection in a lane whose pages are reserved: maps shared pages, stages
// restores and copy-on-write sources, and sets the lane's frontier (design §12).
void ProgramImpl::prefix_activate(Lane& lane, std::uint32_t index, const PrefixSelection& s,
                                  DeviceKVPageReservation& reservation, std::uint32_t pages) {
    pc::PrefixCacheIndex& cache = prefix_->index();
    const cudaStream_t stream   = device_.stream;
    // A copy-out of this lane's previous state must land before anything overwrites the slot.
    if (lane.prefix.capture != 0) {
        const auto events = prefix_->capture_events(lane.prefix.capture);
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(stream, events.back(), 0)); }
    }
    // The lane keeps the pins of the blocks it maps (prefix_pin took one on each up to the anchor).
    lane.prefix.path.assign(s.path.begin(), s.path.begin() + s.shared);
    lane.pages.clear();
    lane.pages.reserve(pages - s.shared);
    pool_->materialize(reservation, pages - s.shared, lane.pages);
    lane.prefix.page_base = s.shared;
    const std::optional<std::uint32_t> gpu_src =
        s.snapshot ? prefix_->gpu_snapshot_lane(*s.snapshot) : std::nullopt;
    const bool gpu_in_place = gpu_src && *gpu_src == index;
    const bool gpu_d2d      = gpu_src && *gpu_src != index;
    const bool host_image   = s.snapshot && !gpu_in_place && !gpu_d2d;
    const bool cow_needs_restore =
        s.snapshot && s.cow_tail &&
        cache.snapshot(*s.snapshot).tail_device_copy != pc::CopyState::Resident;
    const bool restores =
        s.snapshot && (host_image || cow_needs_restore ||
                       std::any_of(lane.prefix.path.begin(), lane.prefix.path.end(), [&](pc::NodeRef n) {
                           return cache.node(n).device != pc::CopyState::Resident;
                       }));
    if (s.snapshot) {
        if (restores) { prefix_->open_restore(stream); }
        for (const pc::NodeRef node : lane.prefix.path) {
            if (cache.node(node).device != pc::CopyState::Resident) {
                prefix_->restore_block(node, pool_->materialize_one(reservation));
            }
        }
        const DeviceKVPageHandle first_private =
            lane.pages.empty() ? DeviceKVPageHandle{} : lane.pages.front().handle();
        if (s.cow_tail) {
            const pc::SnapshotView view = cache.snapshot(*s.snapshot);
            if (view.tail_device_copy == pc::CopyState::Resident) {
                pool_->copy_page(prefix_->page(view.tail_device), first_private, stream);
            } else {
                prefix_->restore_tail_page(*s.snapshot, first_private);
            }
        }
        if (gpu_in_place) {
            prefix_->note_gpu_in_place_hit();
        } else if (gpu_d2d) {
            prefix_->restore_image_from_gpu_lane(*gpu_src, index, stream);
        } else if (host_image) {
            prefix_->restore_image(*s.snapshot, index);
        }
        if (restores) { lane.prefix.restore = prefix_->submit_restore(); }
        cache.note_hit(*s.snapshot);
        cache.unpin_snapshot(*s.snapshot); // the restore batch holds its own pin while it lands
        if (prefix_->fetch_holds(*s.snapshot)) { prefix_->release_fetch(); }
        lane.prefix.resume  = s.snapshot;
        lane.prefix.deepest = s.frontier;
        ++prefix_->counters().admissions;
        prefix_->counters().reused_tokens += s.frontier;
    }
    // Mark `index` active (dropping any idle-lane GPU snapshot tag on `index` now that it owns
    // this request's mutable state).
    prefix_->set_lane_active(index, true);
    prefix_->forget_capture(lane.prefix.resident_capture);
    lane.prefix.resident_capture = 0;
    lane.prefix.captured         = false;
    if (!s.snapshot) { reset_slot(index); }
    // The block table: shared cache pages, then the private leases.
    std::vector<DeviceKVPageHandle> handles;
    handles.reserve(pages);
    for (const pc::NodeRef node : lane.prefix.path) { handles.push_back(prefix_->page(cache.node(node).device_id)); }
    for (const DeviceKVPageLease& lease : lane.pages) { handles.push_back(lease.handle()); }
    tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageHandle>(handles), stream);
    lane.state_tokens = s.frontier;
    if (s.snapshot) {
        const auto meta = prefix::unpack_state_image_header(*image_layout_, prefix_->header(*s.snapshot));
        // The zero-token resume's lane flag, read at the prefill step (the snapshot itself may be
        // evicted once its restore has landed; the lane keeps the state it restored).
        lane.prefix.head_resume = meta && meta->head_residual && s.frontier == lane.prompt_tokens;
        // Penalty counts restart with the request; the lane's state came from the snapshot.
        CUDA_CHECK(cudaMemsetAsync(static_cast<std::int32_t*>(token_counts_.p) + index * static_cast<std::size_t>(token_domain_),
                                   0, 4ULL * token_domain_, stream));
    }
    // Taps for this prompt beyond the resume frontier, realized at the plan's call boundaries.
    lane.prefix.taps = s.plan.taps;
}

// The prompt's prefill calls from `frontier`: without taps the grid from the frontier; with them,
// a tap lands on the chunk grid at or before its planned position, so each is a call end of the
// grid the publishing run used and splits nothing (the phase-aligned chunking). A branch tap (a
// cached path the prompt leaves well past its resume frontier) is exact there — it becomes the
// next chunk-grid boundary at or past it.
runtime::prefix_cache::CallPlan ProgramImpl::plan_prefill(const PreparedPromptData& prompt, std::uint32_t frontier,
                                                          std::span<const std::uint32_t> existing, bool taps,
                                                          std::uint32_t branch) const {
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    const std::uint32_t chunk = static_cast<std::uint32_t>(chunk_);
    std::vector<pc::PlannedTap> planned;
    if (taps && prefix_ && prefix_->taps().max_new_taps > 0) {
        planned = pc::plan_taps(n, frontier, prompt.tap_hints.hints, existing, {}, prefix_->taps());
        if (branch > frontier && branch < n) {
            const auto at = std::lower_bound(planned.begin(), planned.end(), branch,
                                             [](const pc::PlannedTap& tap, std::uint32_t p) { return tap.position < p; });
            if (at != planned.end() && at->position == branch) {
                at->placement = pc::TapPlacement::Exact;
                at->boundary  = true;
            } else {
                planned.insert(at, pc::PlannedTap{.position = branch, .placement = pc::TapPlacement::Exact,
                                                  .boundary = true});
            }
        }
        // Every tap to the chunk-grid position at or before it: it cuts no call and a resume from
        // it keeps the publishing run's call grid. Merge duplicates at the same grid point so a
        // non-boundary tap (e.g. PromptTail or GenerationOpener) never strips `boundary = true`
        // from a Structural, Explicit or branch tap that floored to the same chunk.
        for (pc::PlannedTap& tap : planned) { tap.position = tap.position / chunk * chunk; }
        std::erase_if(planned, [&](const pc::PlannedTap& tap) { return tap.position <= frontier; });
        std::vector<pc::PlannedTap> merged;
        merged.reserve(planned.size());
        for (const pc::PlannedTap& tap : planned) {
            if (!merged.empty() && merged.back().position == tap.position) {
                merged.back().boundary = merged.back().boundary || tap.boundary;
                if (tap.placement == pc::TapPlacement::Exact) {
                    merged.back().placement = pc::TapPlacement::Exact;
                }
            } else {
                merged.push_back(tap);
            }
        }
        planned.swap(merged);
        // The prompt's last chunk-grid position: a Tap there covers every fork and follow-up turn
        // that shares the prompt's body but changes its tail, which the off-grid prompt-end
        // capture (exact repeats only) cannot serve. Leaving `boundary = false` lets passed
        // prompt-end captures below it supersede as the conversation advances, while explicit and
        // structural boundaries merged above still stay `boundary = true`.
        const std::uint32_t tail = (n - 1U) / chunk * chunk;
        if (tail > frontier && tail >= frontier + kBlock && tail % kBlock == 0 &&
            !std::any_of(planned.begin(), planned.end(),
                         [&](const pc::PlannedTap& tap) { return tap.position == tail; }) &&
            !std::any_of(existing.begin(), existing.end(),
                         [&](std::uint32_t f) { return f + pc::kMinimumTapSeparation > tail; })) {
            planned.push_back(pc::PlannedTap{.position  = tail,
                                             .placement = pc::TapPlacement::Exact,
                                             .boundary  = false});
        }
        planned.shrink_to_fit();
    }
    return pc::plan_calls(frontier, n, chunk, planned, call_cost());
}

runtime::prefix_cache::CallCost ProgramImpl::call_cost() const {
    pc::CallCost cost;
    cost.model               = options_.prefix_cost;
    cost.span_seconds        = options_.prefix_span_seconds;
    cost.walk_min_columns    = static_cast<std::uint32_t>(kStreamMinColumns);
    cost.walk_max_tokens     = kWalkMaxTokens;
    cost.served_columns      = 8;     // calls this narrow promote at the decode rate (execution.cpp)
    cost.served_call_seconds = c_.ggml_experts ? 0.015 : 0.023; // 1x1 plain decode round
    cost.split_budget        = 0.1;   // the most an automatic exact tap may add
    return cost;
}

HybridPrefixCacheStats ProgramImpl::prefix_stats() const noexcept {
    HybridPrefixCacheStats out;
    if (!prefix_) { return out; }
    const pc::PrefixIndexStats index                = prefix_->index().stats();
    const common::prefix::TieredCacheCounters& count = prefix_->counters();
    out.nodes                   = index.nodes;
    out.snapshots               = index.snapshots;
    out.device_resident_blocks  = index.device_resident_blocks;
    out.device_evictable_blocks = index.device_evictable_blocks;
    out.host_slabs              = prefix_->host_layout().slabs;
    out.host_free_slabs         = index.host_free_slabs;
    out.host_slab_bytes         = prefix_->host_layout().slab_bytes;
    out.snapshot_hits           = index.snapshot_hits;
    out.reused_tokens           = count.reused_tokens;
    out.blocks_inserted         = count.blocks_inserted;
    out.blocks_reattached       = count.blocks_reattached;
    out.blocks_duplicate        = count.blocks_duplicate;
    out.taps_created            = count.taps_created;
    out.taps_skipped            = count.taps_skipped;
    out.prompt_end_captures     = count.prompt_end_captures;
    out.prompt_end_gated        = count.prompt_end_gated;
    out.prompt_end_failed       = count.prompt_end_failed;
    out.host_image_writes       = count.host_image_writes;
    out.host_block_writes       = count.host_block_writes;
    out.host_image_restores     = count.host_image_restores;
    out.host_block_restores     = count.host_block_restores;
    out.prefetched_blocks       = count.prefetched_blocks;
    out.host_write_bytes        = count.host_write_bytes;
    out.host_restore_bytes      = count.host_restore_bytes;
    out.evicted_blocks          = index.device_block_evictions;
    out.host_snapshot_evictions = index.host_snapshot_evictions;
    out.host_backed_evictions   = index.host_backed_evictions;
    out.host_dead_reclaims      = index.host_dead_reclaims;
    out.unbacked_node_losses    = index.unbacked_node_losses;
    out.held_snapshots          = index.held_snapshots;
    out.held_device_evictions   = index.held_device_evictions;
    out.held_snapshot_losses    = index.held_snapshot_losses;
    out.held_host_refusals      = index.held_host_refusals;
    out.disk_slots              = prefix_->disk_slots();
    out.disk_free_slots         = index.disk_free_slots;
    out.disk_image_writes       = count.disk_image_writes;
    out.disk_block_writes       = count.disk_block_writes;
    out.disk_write_bytes        = count.disk_write_bytes;
    out.disk_fetches            = count.disk_fetches;
    out.disk_image_reads        = count.disk_image_reads;
    out.disk_block_reads        = count.disk_block_reads;
    out.disk_read_bytes         = count.disk_read_bytes;
    out.disk_failures           = count.disk_failures;
    out.disk_capture_skips      = count.disk_capture_skips;
    out.disk_spill_skips        = count.disk_spill_skips;
    out.disk_snapshot_evictions = index.disk_snapshot_evictions;
    out.disk_dead_reclaims      = index.disk_dead_reclaims;
    return out;
}

// ---- publication -------------------------------------------------------------------------------------

void ProgramImpl::prefix_publish(Lane& lane, std::uint32_t frontier) {
    if (!prefix_ || !lane.prefix.reuse) { return; }
    // Only blocks prefill computed are published: decode's KV differs (route by width).
    frontier = std::min(frontier, lane.prompt_tokens);
    const std::uint32_t blocks  = frontier / kBlock;
    while (lane.prefix.path.size() < blocks) {
        const auto b = static_cast<std::uint32_t>(lane.prefix.path.size());
        const pc::NodeRef parent = b == 0 ? pc::NodeRef{} : lane.prefix.path.back();
        const std::span<const TokenId> tokens(lane.history.data() + static_cast<std::size_t>(b) * kBlock, kBlock);
        const common::prefix::BlockKeyLookup key = common::prefix::resolve_block_key(
            b, tokens, lane.prefix.hashes, lane.prefix.extras, lane.prefix.trailing_extra);
        DeviceKVPageLease& lease = lane.pages.at(b - lane.prefix.page_base);
        const pc::InsertResult result =
            prefix_->insert_block(parent, key.hash, tokens, key.extra, lease, true);
        lane.prefix.path.push_back(result.node);
    }
}

// A tap snapshot of the lane's state at its frontier F = state_tokens (Host-born).
void ProgramImpl::prefix_capture(Lane& lane, std::uint32_t index, pc::SnapshotKind kind) {
    const std::uint32_t F = lane.state_tokens;
    const std::uint32_t k = F / kBlock;
    if (F == 0 || lane.prefix.path.size() < k) { return; }
    common::prefix::TieredPrefixCache::Capture c = prefix_capture_at(lane, F, kind, false);
    const std::uint64_t id                       = c.id;
    if (prefix_->capture(index, std::move(c), device_.stream)) { prefix_captured(lane, id, F); }
}

void ProgramImpl::prefix_captured(Lane& lane, std::uint64_t id, std::uint32_t F) {
    prefix_->forget_capture(lane.prefix.capture);
    lane.prefix.capture  = id;
    lane.prefix.captured = true;
    lane.prefix.deepest  = F;
}

common::prefix::TieredPrefixCache::Capture
ProgramImpl::prefix_capture_at(Lane& lane, std::uint32_t F, pc::SnapshotKind kind,
                               bool hand_over_tail, DeviceKVPageLease* fresh_tail,
                               bool head_residual) {
    const std::uint32_t k = F / kBlock;
    common::prefix::TieredPrefixCache::Capture c;
    c.id       = ++next_capture_;
    c.anchor   = k == 0 || lane.prefix.path.size() < k ? pc::NodeRef{} : lane.prefix.path[k - 1];
    c.frontier = F;
    c.tail.assign(lane.history.begin() + static_cast<std::ptrdiff_t>(k) * kBlock, lane.history.begin() + F);
    if (!c.tail.empty()) {
        if (fresh_tail != nullptr) {
            // The prompt-end capture: the snapshot takes a private copy of the lane's page, which
            // decode keeps writing (the lane's own stays with it, its table entry unchanged).
            c.tail_page = fresh_tail->handle();
            c.tail_lease.emplace(std::move(*fresh_tail));
        } else {
            DeviceKVPageLease& page = lane.pages.at(k - lane.prefix.page_base);
            c.tail_page             = page.handle();
            if (hand_over_tail) { c.tail_lease.emplace(std::move(page)); }
        }
    }
    c.kind          = kind;
    c.head_residual = head_residual;
    c.claim         = prefix_->index().estimate_priority(lane.prefix.deepest, F, !c.tail.empty());
    prefix::StateImageHeader meta;
    meta.frontier      = F;
    meta.head_residual = head_residual;
    // The generation-opener tap (a protocol hint): it marks the split before the assistant turn.
    meta.opener = std::any_of(lane.prefix.hints.begin(), lane.prefix.hints.end(),
                              [&](const runtime::prefix_cache::TapHint& hint) {
                                  return hint.kind == runtime::prefix_cache::TapHintKind::GenerationOpener &&
                                         hint.position == F;
                              });
    meta.draft_frontier = F;
    c.header            = prefix::pack_state_image_header(*image_layout_, meta);
    // The request's first capture supersedes the snapshot it resumed from, which then serves only
    // requests diverging before this one. Its own earlier captures stay retained: its taps are
    // where edits and side calls over the history diverge (§17.1).
    if (!lane.prefix.captured && lane.prefix.resume) {
        c.supersedes = *lane.prefix.resume;
        if (prefix_->index().valid(*lane.prefix.resume)) {
            const std::uint32_t from = prefix_->index().snapshot(*lane.prefix.resume).frontier;
            if (from < F) {
                c.continuation.assign(lane.history.begin() + from, lane.history.begin() + F);
            }
        }
    }
    return c;
}

bool ProgramImpl::prefix_take_taps(Lane& lane, std::uint32_t B, std::size_t next_call, bool& boundary) {
    if (lane.prefix.taps.empty()) { return false; }
    // An exact tap ends a call; it is realized at the boundary at or past its position.
    const bool final_next = next_call + 1U == lane.calls.size();
    bool due              = false;
    std::erase_if(lane.prefix.taps, [&](const pc::PlannedTap& tap) {
        if (tap.position > B && !(final_next && tap.placement == pc::TapPlacement::Flexible)) { return false; }
        due      = true;
        boundary = boundary || tap.boundary;
        return true;
    });
    return due;
}

// After a prefill call ending at the lane's frontier: publish its blocks and realize the taps due
// at this call boundary.
void ProgramImpl::prefix_after_prefill_call(Lane& lane, std::uint32_t index, bool last) {
    if (!prefix_ || !lane.prefix.reuse) { return; }
    prefix_publish(lane, lane.state_tokens);
    if (last) {
        prefix_prompt_end_capture(lane, index);
        return;
    }
    const std::uint32_t B = lane.state_tokens;
    bool boundary         = false;
    if (prefix_take_taps(lane, B, lane.next_call, boundary) && B >= lane.prefix.deepest + kBlock) {
        prefix_capture(lane, index, boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap);
    }
}

// The zero-token resume's prompt-end capture: a snapshot at the prompt's own frontier n, with the
// head's saved residual in its image, that an exact repeat resumes from with no prefill at all.
// The lane's next round is a graph-replayed decode, so the copy must not read the lane's state
// after it: the image stages through a fixed slot on the compute stream (capture_prompt_end), and
// the tail is a private copy of the lane's page. Skips (and counts) when the frontier is within
// one tap separation of the path's deepest published frontier (what the image saves a repeat is
// the re-fill from that frontier up to n, and the image is a fixed cost beside the decode rounds
// that follow), or when unpublished blocks or no staging slot, Host slabs or free page rule it
// out. The capture does not raise the lane's `deepest`: in this family there is no finish endpoint
// above it to protect, but the value gate against the lineage's taps still reads it.
void ProgramImpl::prefix_prompt_end_capture(Lane& lane, std::uint32_t index) {
    const std::uint32_t n = lane.state_tokens, k = n / kBlock;
    if (n == 0 || lane.prefix.path.size() < k || n - lane.prefix.deepest < pc::kMinimumTapSeparation) {
        ++prefix_->counters().prompt_end_gated;
        return;
    }
    // The fresh tail page: the snapshot's own copy of the lane's last partial block, taken before
    // the capture (decode writes the lane's page without waiting). Every later device writer of a
    // pool page runs on the compute stream or after it (the restore stream waits on its event), so
    // returning the page on a refusal cannot race the copy still ordered there.
    std::optional<DeviceKVPageReservation> reservation;
    std::optional<DeviceKVPageLease> fresh;
    if (n % kBlock != 0) {
        reservation = pool_->reserve(1);
        if (!reservation) {
            ++prefix_->counters().prompt_end_failed;
            return;
        }
        fresh = pool_->materialize_one(*reservation);
        pool_->copy_page(lane.pages.at(k - lane.prefix.page_base).handle(), fresh->handle(), device_.stream);
    }
    // An off-grid prompt-end capture can only serve an exact repeat (frontier == n) on this
    // chunk-grid family, never a follow-up turn. Mark it exact_only Endpoint so it does not
    // supersede the chunk-grid tap the turn resumed from and supersedes cleanly once the
    // conversation moves past it. An on-grid prompt end can serve continuations as well.
    const bool exact_only = n % static_cast<std::uint32_t>(chunk_) != 0;
    common::prefix::TieredPrefixCache::Capture c = prefix_capture_at(
        lane, n, exact_only ? pc::SnapshotKind::Endpoint : pc::SnapshotKind::Boundary, false,
        fresh ? &*fresh : nullptr, /*head_residual=*/true);
    c.exact_only         = exact_only;
    const std::uint64_t id = c.id;
    if (prefix_->capture_prompt_end(index, std::move(c), device_.stream)) {
        prefix_captured(lane, id, n);
        // Not `deepest`: the finish's block publication still runs (its guard reads deepest +
        // kBlock); the capture's own value is what a later lineage's estimate sees.
        lane.prefix.deepest = n;
    } else {
        fresh.reset();       // the capture was refused: no staging slot or Host slabs (counted)
        reservation.reset();
    }
}

// Finish or a consistent abort: the remaining blocks and write-through. No endpoint: this family
// publishes only prefill-computed state.
void ProgramImpl::prefix_finish(Lane& lane, std::uint32_t /*index*/) {
    if (!prefix_ || !lane.prefix.reuse) { return; }
    prefix_publish(lane, lane.state_tokens);
    prefix_->write_blocks(lane.prefix.path, device_.stream);
    // The lane's slot holds the image of its latest capture until the lane is reused, but only
    // when that capture is at the lane's frontier: when the last capture is an earlier tap, its
    // state the slot no longer holds, and a resume from it must restore its image.
    lane.prefix.resident_capture = lane.prefix.deepest == lane.state_tokens ? lane.prefix.capture : 0;
}

void ProgramImpl::prefix_release(Lane& lane, std::uint32_t index) noexcept {
    if (!prefix_) { return; }
    try {
        // A lane released before its first call (cancelled, failed or aborted after binding) may
        // still have its restore landing in its private page and state slot: whatever reuses them
        // next runs on the compute stream, so that stream waits for the restore (free once it has
        // landed).
        if (lane.prefix.restore) { prefix_->order_after_restore(*lane.prefix.restore, device_.stream); }
        // A tap taken just before the release (cancel, failure) may still be copying the lane's
        // partial tail page; release() returns the lane's pages to the pool next.
        prefix_->order_page_reuse(lane.pages);
        if (!lane.prefix.path.empty()) { prefix_->index().release_path(lane.prefix.path); }
        prefix_->poll();
        // Return `index` to the GPU idle-lane pool (adopting its frontier capture if untouched).
        prefix_->set_lane_active(index, false, lane.prefix.resident_capture);
    } catch (...) {
        prefix_->set_lane_active(index, false);
    }
    lane.prefix.path.clear();
    lane.prefix.taps.clear();
    lane.prefix.hints.clear();
    lane.prefix.restore.reset();
    lane.prefix.resume.reset();
    lane.prefix.head_resume = false;
    lane.prefix.page_base = 0;
    lane.prefix.deepest   = 0;
    lane.prefix.reuse     = false;
    lane.prefix.captured  = false;
    lane.prefix.capture          = 0;
    lane.prefix.resident_capture = 0;
    lane.prefix.hashes.clear();
    lane.prefix.extras.clear();
    lane.prefix.trailing_extra = 0;
    lane.prefix.cached_tokens    = 0;
    lane.prefix.restored_bytes   = 0;
}

std::span<const cudaEvent_t> ProgramImpl::prefix_capture_wait(const Lane& lane) const noexcept {
    if (!prefix_ || lane.prefix.capture == 0) { return {}; }
    return prefix_->capture_events(lane.prefix.capture);
}

std::span<const cudaEvent_t> ProgramImpl::prefix_restore_wait(const Lane& lane) const noexcept {
    if (!prefix_ || !lane.prefix.restore) { return {}; }
    return prefix_->restore_events(*lane.prefix.restore);
}

PrefixSelection ProgramImpl::prefix_root(const PreparedPromptData& prompt, const BasePlanImpl& base) {
    PrefixSelection root;
    root.need = binding_pages(base, static_cast<std::uint32_t>(prompt.token_ids.size()));
    root.plan = plan_prefill(prompt, 0, {}, base.reuse);
    return root;
}

PreparedPromptData ProgramImpl::ledger_prompt(const PreparedPromptData& prompt,
                                              const ResumeStateImpl& r) const {
    PreparedPromptData out = prompt;
    const std::size_t n = r.history.size(), p = prompt.token_ids.size();
    if (r.prompt_tokens != p || n <= p ||
        !std::equal(prompt.token_ids.begin(), prompt.token_ids.end(), r.history.begin())) {
        throw std::logic_error("Glm5Next: a paused ledger does not extend its prompt");
    }
    out.token_ids.assign(r.history.begin(), r.history.end());
    out.token_types.resize(n, 0);
    const std::uint64_t trailing = common::prefix::all_vision_key(prompt.vision_items);
    const bool extras = !prompt.block_extras.empty();
    for (std::size_t b = out.block_hashes.size(); b < n / kBlock; ++b) {
        const std::uint64_t previous = b == 0 ? pc::kRootLookupHash : out.block_hashes[b - 1];
        const std::span<const TokenId> tokens(out.token_ids.data() + b * kBlock, kBlock);
        out.block_hashes.push_back(pc::block_lookup_hash(previous, tokens, trailing));
        if (extras) { out.block_extras.push_back(trailing); }
    }
    out.tap_hints.hints.clear();
    return out;
}

} // namespace infernix::models::glm5_next::detail
