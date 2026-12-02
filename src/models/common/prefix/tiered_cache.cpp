#include "models/common/prefix/tiered_cache.h"

#include "core/device.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace infernix::models::common::prefix {

namespace pc = runtime::prefix_cache;

namespace {

// Largest single pinned allocation of the slab pool: one very large pinned allocation can fail or
// stall where several smaller ones succeed. A slab never crosses chunks.
constexpr std::size_t kHostChunkBytes   = std::size_t{4} << 30U;
constexpr std::size_t kSlabAlignment    = 4096;
constexpr std::uint32_t kDiskRegions    = 2;
constexpr std::uint32_t kStagingRecords = 64;

std::size_t align_slab(std::size_t bytes) {
    return (bytes + kSlabAlignment - 1U) / kSlabAlignment * kSlabAlignment;
}

} // namespace

TieredHostLayout plan_tiered_host_layout(const KVPageGeometry& geometry, std::size_t image_bytes,
                                         std::uint64_t host_bytes) {
    TieredHostLayout out;
    out.page        = plan_host_kv_page_layout(geometry);
    out.slab_bytes  = align_slab(out.page.page_stride);
    out.image_bytes = image_bytes;
    out.image_slabs =
        static_cast<std::uint32_t>((image_bytes + out.slab_bytes - 1U) / out.slab_bytes);
    const std::uint64_t slabs = host_bytes / out.slab_bytes;
    if (slabs > pc::kNoId / 4U) {
        throw std::invalid_argument("prefix cache: the Host tier is too large");
    }
    out.slabs           = static_cast<std::uint32_t>(slabs);
    out.slabs_per_chunk = static_cast<std::uint32_t>(
        std::max<std::size_t>(1U, kHostChunkBytes / out.slab_bytes));
    return out;
}

std::uint64_t plan_disk_staging_bytes(const TieredHostLayout& layout,
                                      std::uint64_t disk_bytes) noexcept {
    if (layout.slabs != 0 || layout.slab_bytes == 0 || disk_bytes / layout.slab_bytes == 0) {
        return 0;
    }
    return static_cast<std::uint64_t>(kDiskRegions) * (layout.image_slabs + 1U) *
               layout.slab_bytes +
           static_cast<std::uint64_t>(kStagingRecords) * layout.slab_bytes;
}

TieredPrefixCache::TieredPrefixCache(const TieredCacheConfig& config, DeviceKVPagePool& pool,
                                     const KVPageGeometry& page_geometry,
                                     const StateImageAdapter& lanes, std::uint64_t host_bytes,
                                     std::uint64_t disk_bytes)
    : taps_(config.taps), pool_(&pool), lanes_(&lanes),
      host_(plan_tiered_host_layout(page_geometry, lanes.image_bytes(), host_bytes)) {
    if (pool.plane_count() != page_geometry.planes.size()) {
        throw std::invalid_argument("prefix cache: the page geometry does not match the pool");
    }
    const std::uint64_t disk_slots = disk_bytes / host_.slab_bytes;
    if (disk_slots > pc::kNoId / 4U) {
        throw std::invalid_argument("prefix cache: the Disk tier is too large");
    }
    disk_slots_ = static_cast<std::uint32_t>(disk_slots);
    if (host_.slabs == 0 && disk_slots_ == 0) {
        throw std::invalid_argument(
            "prefix cache needs a Host tier (--host-context-mib) or a Disk tier "
            "(--prefix-cache-disk)");
    }
    const std::uint64_t snapshot_mib =
        (static_cast<std::uint64_t>(host_.image_slabs + 2U) * host_.slab_bytes + (1U << 20U) - 1U) >>
        20U;
    if (host_.slabs != 0 && host_.slabs < host_.image_slabs + 2U) {
        throw std::invalid_argument("--host-context-mib is too small for the prefix cache: one "
                                    "snapshot needs " +
                                    std::to_string(snapshot_mib) + " MiB");
    }
    if (disk_slots_ != 0 && disk_slots_ < host_.image_slabs + 2U) {
        throw std::invalid_argument("--prefix-cache-disk-gib is too small for the prefix cache: "
                                    "one snapshot needs " +
                                    std::to_string(snapshot_mib) + " MiB");
    }
    pc::PrefixIndexConfig index = config.index;
    index.max_nodes             = config.kv_pages + host_.slabs + disk_slots_ + 1U;
    index.max_snapshots =
        host_.slabs / host_.image_slabs + disk_slots_ / host_.image_slabs + 1U;
    index.host_slabs            = host_.slabs;
    index.disk_slots            = disk_slots_;
    index.image_slabs           = host_.image_slabs;
    index.device_snapshot_slots = 0;
    index.block_bytes           = host_.page.page_stride;
    index.image_bytes           = host_.image_bytes;
    index.host_blocks           = true;

    const std::uint64_t total = static_cast<std::uint64_t>(host_.slabs) * host_.slab_bytes;
    std::uint64_t pinned      = 0;
    for (std::uint32_t first = 0; first < host_.slabs; first += host_.slabs_per_chunk) {
        const std::uint32_t slabs = std::min(host_.slabs_per_chunk, host_.slabs - first);
        const std::size_t bytes   = static_cast<std::size_t>(slabs) * host_.slab_bytes;
        try {
            chunks_.emplace_back(bytes);
        } catch (const std::exception& error) {
            throw std::runtime_error("pinning the prefix cache Host tier failed after " +
                                     std::to_string(pinned >> 20U) + " of " +
                                     std::to_string(total >> 20U) + " MiB (" + error.what() +
                                     "); lower --host-context-mib");
        }
        pinned += bytes;
    }
    if (disk_slots_ != 0) {
        const std::size_t staging_bytes =
            static_cast<std::size_t>(kStagingRecords) * host_.slab_bytes;
        if (host_.slabs == 0) {
            for (std::uint32_t r = 0; r < kDiskRegions; ++r) {
                regions_.push_back(Region{
                    DeviceBuffer(static_cast<std::size_t>(host_.image_slabs + 1U) *
                                 host_.slab_bytes),
                    PinnedHostBuffer(CuFileQueue::kAlignment), 0});
            }
            block_staging_device_ = DeviceBuffer(staging_bytes);
            block_staging_        = static_cast<std::byte*>(block_staging_device_.p);
        } else {
            block_staging_host_.emplace(staging_bytes);
            block_staging_ = static_cast<std::byte*>(block_staging_host_->data());
        }
        for (std::uint32_t i = kStagingRecords; i-- > 0;) { free_staging_.push_back(i); }
        slot_journaled_.assign(disk_slots_, false);
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&restore_stream_, cudaStreamNonBlocking));
    node_block_meta_.assign(index.max_nodes, -1);
    snapshot_headers_.assign(index.max_snapshots, PackedStateHeader{});
    gpu_lanes_.assign(lanes.lanes(), GpuLaneSlot{});
    blocks_.reserve(index.max_nodes);
    index_.emplace(index, *this);
}

TieredPrefixCache::~TieredPrefixCache() {
    if (store_) {
        try {
            store_->io().wait(completions_);
        } catch (...) {}
        store_.reset();
    }
    for (cudaStream_t stream : {transfer_, restore_stream_}) {
        if (stream != nullptr) {
            (void)cudaStreamSynchronize(stream);
            (void)cudaStreamDestroy(stream);
        }
    }
    for (PendingCapture& c : captures_) {
        for (cudaEvent_t e : c.events) { (void)cudaEventDestroy(e); }
        if (c.header_done != nullptr) { (void)cudaEventDestroy(c.header_done); }
        if (c.deferred != nullptr) { (void)cudaEventDestroy(c.deferred); }
    }
    for (auto& [id, w] : block_writes_) {
        if (w.copied != nullptr) { (void)cudaEventDestroy(w.copied); }
    }
    if (fetch_) {
        for (Fetch::Block& b : fetch_->blocks) {
            if (b.copied != nullptr) { (void)cudaEventDestroy(b.copied); }
        }
        if (fetch_->header != nullptr) { (void)cudaEventDestroy(fetch_->header); }
        if (fetch_->tail_copy != nullptr) { (void)cudaEventDestroy(fetch_->tail_copy); }
    }
    for (auto& [id, s] : staged_) {
        for (cudaEvent_t e : s.events) { (void)cudaEventDestroy(e); }
    }
    for (PendingWrite& w : writes_) {
        if (w.done != nullptr) { (void)cudaEventDestroy(w.done); }
    }
    for (cudaEvent_t e : restore_.events) { (void)cudaEventDestroy(e); }
    for (RestoreBatch& batch : landing_) {
        for (cudaEvent_t e : batch.events) { (void)cudaEventDestroy(e); }
    }
    for (cudaEvent_t e : spare_events_) { (void)cudaEventDestroy(e); }
    index_.reset();
}

std::uint64_t TieredPrefixCache::pinned_bytes() const noexcept {
    std::uint64_t bytes = 0;
    for (const PinnedHostBuffer& chunk : chunks_) { bytes += chunk.size(); }
    return bytes;
}

// ---- GPU idle-lane snapshot residency (Tier 1) -----------------------------------------------------

bool TieredPrefixCache::lane_has_inflight_io(std::uint32_t lane) const noexcept {
    for (const PendingCapture& c : captures_) {
        if (c.source_lane == lane && c.staging == nullptr) { return true; }
    }
    for (const auto& [id, s] : staged_) {
        if (s.source_lane == lane) { return true; }
    }
    for (const RestoreBatch& b : landing_) {
        if (b.image && b.image_lane == lane) { return true; }
    }
    return false;
}

void TieredPrefixCache::clear_gpu_pending_mirror(std::uint32_t lane) noexcept {
    if (lane >= gpu_lanes_.size()) { return; }
    GpuLaneSlot& slot = gpu_lanes_[lane];
    if (slot.pending_capture == 0) { return; }
    if (slot.staged_mirror) {
        if (const auto found = staged_.find(slot.pending_capture);
            found != staged_.end() && found->second.gpu_lane == lane) {
            found->second.gpu_lane.reset();
        }
    } else {
        for (PendingCapture& c : captures_) {
            if (c.capture.id == slot.pending_capture && c.gpu_lane == lane) {
                c.gpu_lane.reset();
                break;
            }
        }
    }
    slot.pending_capture = 0;
    slot.staged_mirror   = false;
}

void TieredPrefixCache::set_lane_active(std::uint32_t lane, bool active,
                                        std::uint64_t resident_capture) noexcept {
    if (lane >= gpu_lanes_.size()) { return; }
    GpuLaneSlot& slot = gpu_lanes_[lane];
    if (active) {
        clear_gpu_pending_mirror(lane);
        slot.snapshot.reset();
        slot.active = true;
        return;
    }
    slot.active = false;
    slot.snapshot.reset();
    clear_gpu_pending_mirror(lane);
    if (resident_capture == 0) { return; }
    if (const auto found = published_.find(resident_capture); found != published_.end()) {
        const pc::PublishResult& pub = found->second;
        if (pub.created && pub.snapshot.valid() && index_->valid(pub.snapshot) &&
            !gpu_snapshot_lane(pub.snapshot).has_value()) {
            slot.snapshot      = pub.snapshot;
            slot.last_use_tick = ++gpu_tick_;
        }
        return;
    }
    for (PendingCapture& c : captures_) {
        if (c.capture.id == resident_capture && !c.gpu_lane.has_value()) {
            c.gpu_lane           = lane;
            slot.pending_capture = resident_capture;
            slot.staged_mirror   = false;
            slot.claim           = c.capture.claim;
            break;
        }
    }
}

std::optional<std::uint32_t>
TieredPrefixCache::gpu_snapshot_lane(pc::SnapshotRef snapshot) const noexcept {
    if (!snapshot.valid() || !index_->valid(snapshot)) { return std::nullopt; }
    for (std::uint32_t l = 0; l < gpu_lanes_.size(); ++l) {
        const GpuLaneSlot& slot = gpu_lanes_[l];
        if (!slot.active && slot.pending_capture == 0 && slot.snapshot &&
            *slot.snapshot == snapshot) {
            return l;
        }
    }
    return std::nullopt;
}

std::optional<std::uint32_t> TieredPrefixCache::acquire_gpu_mirror_lane(
    std::uint32_t src_lane, double claim, bool exact_only,
    std::optional<pc::SnapshotRef> supersedes) noexcept {
    std::optional<std::uint32_t> empty_lane;
    std::optional<std::uint32_t> stale_lane;
    std::uint64_t stale_tick = UINT64_MAX;
    std::optional<std::uint32_t> exact_victim;
    std::uint64_t exact_tick = UINT64_MAX;
    std::optional<std::uint32_t> value_victim;
    double value_prio        = std::numeric_limits<double>::infinity();
    std::uint64_t value_tick = UINT64_MAX;

    for (std::uint32_t l = 0; l < gpu_lanes_.size(); ++l) {
        if (l == src_lane) { continue; }
        const GpuLaneSlot& slot = gpu_lanes_[l];
        if (slot.active || slot.pending_capture != 0 || lane_has_inflight_io(l)) { continue; }
        if (!slot.snapshot) {
            if (!empty_lane) { empty_lane = l; }
            continue;
        }
        const pc::SnapshotRef ref = *slot.snapshot;
        if (!index_->valid(ref)) {
            if (slot.last_use_tick < stale_tick) {
                stale_lane = l;
                stale_tick = slot.last_use_tick;
            }
            continue;
        }
        const pc::SnapshotView view = index_->snapshot(ref);
        const bool dying            = view.superseded || (!exact_only && supersedes && *supersedes == ref);
        if (dying) {
            if (slot.last_use_tick < stale_tick) {
                stale_lane = l;
                stale_tick = slot.last_use_tick;
            }
            continue;
        }
        // An exact_only prompt-end capture never displaces a retained continuation snapshot from
        // an idle GPU lane; it may replace only an older exact_only snapshot.
        if (view.exact_only) {
            if (slot.last_use_tick < exact_tick) {
                exact_victim = l;
                exact_tick   = slot.last_use_tick;
            }
            continue;
        }
        if (exact_only) { continue; }
        if (view.kind == pc::SnapshotKind::Boundary) { continue; }
        if (view.priority <= claim &&
            (view.priority < value_prio ||
             (view.priority == value_prio && slot.last_use_tick < value_tick))) {
            value_victim = l;
            value_prio   = view.priority;
            value_tick   = slot.last_use_tick;
        }
    }
    if (empty_lane) { return empty_lane; }
    if (stale_lane) { return stale_lane; }
    if (exact_victim) { return exact_victim; }
    return value_victim;
}

std::uint32_t TieredPrefixCache::choose_free_lane(std::uint32_t free_mask,
                                                  std::optional<pc::SnapshotRef> wanted) const noexcept {
    const auto is_free = [&](std::uint32_t l) {
        return l < gpu_lanes_.size() && (free_mask & (1U << l)) != 0U;
    };
    const auto is_empty_free = [&](std::uint32_t l) {
        return is_free(l) && !gpu_lanes_[l].snapshot.has_value() &&
               gpu_lanes_[l].pending_capture == 0;
    };

    // 1. If the wanted snapshot is hot in a free GPU lane, bind in place for zero copy — unless
    //    it is a shared Boundary snapshot and another empty free lane exists (then D2D copy keeps
    //    the shared system prompt hot in VRAM for concurrent conversations).
    if (wanted && wanted->valid() && index_->valid(*wanted)) {
        if (const auto hit = gpu_snapshot_lane(*wanted); hit && is_free(*hit)) {
            const bool shared_boundary =
                index_->snapshot(*wanted).kind == pc::SnapshotKind::Boundary;
            if (shared_boundary) {
                for (std::uint32_t l = 0; l < gpu_lanes_.size(); ++l) {
                    if (l != *hit && is_empty_free(l) && !lane_has_inflight_io(l)) { return l; }
                }
            }
            return *hit;
        }
    }

    // 2. Otherwise pick an empty idle lane so unrelated requests never evict a hot GPU snapshot
    //    (preferring lanes without in-flight transfer I/O so admission doesn't wait on D2H copies).
    for (std::uint32_t l = 0; l < gpu_lanes_.size(); ++l) {
        if (is_empty_free(l) && !lane_has_inflight_io(l)) { return l; }
    }
    for (std::uint32_t l = 0; l < gpu_lanes_.size(); ++l) {
        if (is_empty_free(l)) { return l; }
    }

    // 3. Every free lane holds a GPU snapshot or pending mirror: evict the least valuable one
    //    (stale/superseded -> exact_only -> non-Boundary lowest priority -> Boundary lowest
    //    priority -> pending mirror). Its Tier 2 RAM/SSD copy stays intact.
    std::uint32_t best_lane = kNoLane;
    int best_tier           = 100;
    double best_prio        = std::numeric_limits<double>::infinity();
    std::uint64_t best_tick = UINT64_MAX;
    for (std::uint32_t l = 0; l < gpu_lanes_.size(); ++l) {
        if (!is_free(l)) { continue; }
        const GpuLaneSlot& slot = gpu_lanes_[l];
        int tier                = 4;
        double prio             = slot.claim;
        std::uint64_t tick      = slot.last_use_tick;
        if (slot.pending_capture != 0) {
            tier = 4;
        } else if (!slot.snapshot || !index_->valid(*slot.snapshot)) {
            tier = 0;
            prio = 0.0;
        } else {
            const pc::SnapshotView view = index_->snapshot(*slot.snapshot);
            prio                        = view.priority;
            if (view.superseded) {
                tier = 0;
            } else if (view.exact_only) {
                tier = 1;
            } else if (view.kind != pc::SnapshotKind::Boundary) {
                tier = 2;
            } else {
                tier = 3;
            }
        }
        if (best_lane == kNoLane || tier < best_tier ||
            (tier == best_tier &&
             (prio < best_prio || (prio == best_prio && tick < best_tick)))) {
            best_lane = l;
            best_tier = tier;
            best_prio = prio;
            best_tick = tick;
        }
    }
    if (best_lane != kNoLane) { return best_lane; }
    for (std::uint32_t l = 0; l < 32U; ++l) {
        if ((free_mask & (1U << l)) != 0U) { return l; }
    }
    return 0U;
}

void TieredPrefixCache::restore_image_from_gpu_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                                                    cudaStream_t stream) {
    if (src_lane >= gpu_lanes_.size() || dst_lane >= gpu_lanes_.size() || src_lane == dst_lane) {
        throw std::invalid_argument("prefix cache: invalid GPU lane-to-lane restore");
    }
    lanes_->copy_lane_to_lane(src_lane, dst_lane, stream);
    gpu_lanes_[src_lane].last_use_tick = ++gpu_tick_;
    ++counters_.gpu_snapshot_hits;
    ++counters_.gpu_d2d_copies;
}

std::uint32_t TieredPrefixCache::gpu_snapshot_slots_used() const noexcept {
    std::uint32_t count = 0;
    for (const GpuLaneSlot& slot : gpu_lanes_) {
        if (!slot.active && slot.snapshot && index_->valid(*slot.snapshot)) { ++count; }
    }
    return count;
}

// ---- ids, events, slabs ----------------------------------------------------------------------------

std::uint32_t TieredPrefixCache::allocate_block_id(DeviceKVPageLease&& lease) {
    if (!free_blocks_.empty()) {
        const std::uint32_t id = free_blocks_.back();
        free_blocks_.pop_back();
        blocks_[id].emplace(std::move(lease));
        return id;
    }
    if (blocks_.size() >= pc::kNoId - 1U) {
        throw std::overflow_error("prefix cache block ids exhausted");
    }
    blocks_.emplace_back(std::move(lease));
    return static_cast<std::uint32_t>(blocks_.size() - 1U);
}

DeviceKVPageHandle TieredPrefixCache::page(std::uint32_t device_id) const {
    if (device_id >= blocks_.size() || !blocks_[device_id]) {
        throw std::logic_error("prefix cache block id is not registered");
    }
    return blocks_[device_id]->handle();
}

std::byte* TieredPrefixCache::slab(std::uint32_t id) const noexcept {
    const std::uint32_t chunk = id / host_.slabs_per_chunk;
    return static_cast<std::byte*>(chunks_[chunk].data()) +
           static_cast<std::size_t>(id % host_.slabs_per_chunk) * host_.slab_bytes;
}

cudaEvent_t TieredPrefixCache::take_event() {
    if (!spare_events_.empty()) {
        cudaEvent_t event = spare_events_.back();
        spare_events_.pop_back();
        return event;
    }
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

void TieredPrefixCache::recycle(cudaEvent_t event) noexcept {
    if (event != nullptr) { spare_events_.push_back(event); }
}

// ---- blocks --------------------------------------------------------------------------------------

pc::InsertResult TieredPrefixCache::insert_block(pc::NodeRef parent, std::uint64_t lookup_hash,
                                                 std::span<const TokenId> tokens,
                                                 std::uint64_t extra, DeviceKVPageLease& lease,
                                                 bool attach, std::int32_t block_meta) {
    if (!lease.valid()) { throw std::invalid_argument("prefix cache: a block needs its page"); }
    const std::uint32_t id = allocate_block_id(std::move(lease));
    pc::InsertResult result;
    try {
        result = index_->insert_block(parent, lookup_hash, tokens, extra, id, attach);
    } catch (...) {
        lease = std::move(*blocks_[id]);
        blocks_[id].reset();
        free_blocks_.push_back(id);
        throw;
    }
    if (!result.device_attached) {
        lease = std::move(*blocks_[id]);
        blocks_[id].reset();
        free_blocks_.push_back(id);
        ++counters_.blocks_duplicate;
    } else {
        if (result.replaced_device_id != pc::kNoId) {
            release_device_block(result.replaced_device_id);
        }
        node_block_meta_[result.node.index] = block_meta;
        ++(result.inserted ? counters_.blocks_inserted : counters_.blocks_reattached);
    }
    return result;
}

std::int32_t TieredPrefixCache::block_meta(pc::NodeRef node) const {
    if (!index_->valid(node)) { throw std::logic_error("prefix cache: stale node"); }
    return node_block_meta_[node.index];
}

std::uint32_t TieredPrefixCache::adopt_tail(DeviceKVPageLease&& lease) {
    return allocate_block_id(std::move(lease));
}

const PackedStateHeader& TieredPrefixCache::header(pc::SnapshotRef snapshot) const {
    if (!index_->valid(snapshot)) { throw std::logic_error("prefix cache: stale snapshot"); }
    return snapshot_headers_[snapshot.index];
}

// ---- captures and write-through ------------------------------------------------------------------

bool TieredPrefixCache::capture(std::uint32_t lane, Capture&& capture, cudaStream_t producer) {
    const bool tail = !capture.tail.empty();
    if (tail != capture.tail_page.has_value() || capture.tail.size() >= pc::kBlockTokens) {
        throw std::invalid_argument("prefix cache: a capture's tail does not match its page");
    }
    auto image = reserve_image(tail, capture.claim);
    if (!image) {
        ++counters_.taps_skipped;
        return false;
    }
    if (capture.anchor.valid()) { index_->pin_node(capture.anchor); }
    // Mirror D2D into a free idle GPU lane before `producer` advances `lane` (Tier 1).
    const std::optional<std::uint32_t> gpu_dst =
        capture.mirror_to_idle_lane
            ? acquire_gpu_mirror_lane(lane, capture.claim, capture.exact_only, capture.supersedes)
            : std::nullopt;
    if (gpu_dst) {
        GpuLaneSlot& dst = gpu_lanes_[*gpu_dst];
        dst.snapshot.reset();
        dst.pending_capture = capture.id;
        dst.staged_mirror   = false;
        dst.claim           = capture.claim;
        lanes_->copy_lane_to_lane(lane, *gpu_dst, producer);
        ++counters_.gpu_d2d_copies;
    }
    cudaEvent_t start = take_event();
    CUDA_CHECK(cudaEventRecord(start, producer));
    CUDA_CHECK(cudaStreamWaitEvent(transfer_, start, 0));
    recycle(start);
    const std::vector<std::byte*> segments = image_segments(*image);
    write_header(*image, capture.header, transfer_);
    const HostImage destination{segments, host_.slab_bytes};
    std::byte* const record                           = tail ? tail_record(*image) : nullptr;
    const std::uint32_t group                         = tail ? tail_group(*image) : 0U;
    const std::optional<DeviceKVPageHandle> tail_page = capture.tail_page;
    const bool host                                   = !image->disk;
    PendingCapture pending{std::move(capture), std::move(*image), {}, nullptr, lane, gpu_dst};
    for (std::uint32_t g = 0; g < lanes_->groups(); ++g) {
        copy_capture_group(g, lane, destination, record, group, tail_page);
        cudaEvent_t event = take_event();
        CUDA_CHECK(cudaEventRecord(event, transfer_));
        pending.events.push_back(event);
    }
    if (host) {
        counters_.host_write_bytes += host_.image_bytes + (tail ? host_.page.page_stride : 0U);
        ++counters_.host_image_writes;
    }
    captures_.push_back(std::move(pending));
    return true;
}

void TieredPrefixCache::set_prompt_end_staging(std::vector<std::byte*> slots) {
    prompt_end_headers_.clear();
    prompt_end_headers_.reserve(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        prompt_end_headers_.emplace_back(kStateHeaderBytes);
    }
    prompt_end_slots_ = std::move(slots);
}

bool TieredPrefixCache::capture_prompt_end(std::uint32_t lane, Capture&& capture,
                                           cudaStream_t producer) {
    const bool tail = !capture.tail.empty();
    if (tail != capture.tail_page.has_value() || tail != capture.tail_lease.has_value() ||
        capture.tail.size() >= pc::kBlockTokens) {
        throw std::invalid_argument(
            "prefix cache: a prompt-end capture's tail does not match its page");
    }
    if (capture.anchor_pending && (tail || capture.anchor.valid() || capture.frontier == 0)) {
        throw std::invalid_argument(
            "prefix cache: only a block-aligned prompt end awaits its anchor");
    }
    std::size_t slot = prompt_end_slots_.size();
    for (std::size_t i = 0; i < prompt_end_slots_.size() && slot == prompt_end_slots_.size(); ++i) {
        if (std::none_of(captures_.begin(), captures_.end(),
                         [&](const PendingCapture& c) { return c.staging == prompt_end_slots_[i]; })) {
            slot = i;
        }
    }
    if (slot == prompt_end_slots_.size()) {
        ++counters_.prompt_end_failed;
        return false;
    }
    std::byte* const staging = prompt_end_slots_[slot];
    const bool defer =
        !host_tier() && disk_writable() &&
        std::none_of(regions_.begin(), regions_.end(), [](const Region& r) { return r.users == 0; });
    std::optional<ImageTarget> image;
    if (!defer) {
        image = reserve_image(tail, capture.claim);
        if (!image) {
            ++counters_.prompt_end_failed;
            return false;
        }
    }
    if (capture.anchor.valid()) { index_->pin_node(capture.anchor); }
    // Mirror D2D into a free idle GPU lane on `producer` (before decode mutates `lane`).
    const std::optional<std::uint32_t> gpu_dst =
        acquire_gpu_mirror_lane(lane, capture.claim, capture.exact_only, capture.supersedes);
    if (gpu_dst) {
        GpuLaneSlot& dst = gpu_lanes_[*gpu_dst];
        dst.snapshot.reset();
        dst.pending_capture = capture.id;
        dst.staged_mirror   = false;
        dst.claim           = capture.claim;
        lanes_->copy_lane_to_lane(lane, *gpu_dst, producer);
        ++counters_.gpu_d2d_copies;
    }
    std::memcpy(prompt_end_headers_[slot].data(), capture.header.data(), kStateHeaderBytes);
    CUDA_CHECK(cudaMemcpyAsync(staging, prompt_end_headers_[slot].data(), kStateHeaderBytes,
                               cudaMemcpyHostToDevice, producer));
    lanes_->copy_lane_to_packed(lane, staging, producer);
    cudaEvent_t start = take_event();
    CUDA_CHECK(cudaEventRecord(start, producer));
    ++counters_.prompt_end_captures;
    PendingCapture pending{std::move(capture), {}, {}, staging, lane, gpu_dst};
    if (defer) {
        pending.deferred = start;
        captures_.push_back(std::move(pending));
        return true;
    }
    pending.image = std::move(*image);
    copy_prompt_end(pending, start);
    recycle(start);
    captures_.push_back(std::move(pending));
    return true;
}

void TieredPrefixCache::copy_prompt_end(PendingCapture& c, cudaEvent_t after) {
    CUDA_CHECK(cudaStreamWaitEvent(transfer_, after, 0));
    const bool tail                        = !c.capture.tail.empty();
    const std::vector<std::byte*> segments = image_segments(c.image);
    lanes_->copy_packed_to_host(c.staging, HostImage{segments, host_.slab_bytes}, transfer_);
    if (tail) {
        copy_tail_page_to_record(*c.capture.tail_page, tail_record(c.image), tail_group(c.image),
                                 transfer_);
    }
    for (std::uint32_t g = 0; g < lanes_->groups(); ++g) {
        cudaEvent_t event = take_event();
        CUDA_CHECK(cudaEventRecord(event, transfer_));
        c.events.push_back(event);
    }
    if (!c.image.disk) {
        counters_.host_write_bytes += host_.image_bytes + (tail ? host_.page.page_stride : 0U);
        ++counters_.host_image_writes;
    }
}

bool TieredPrefixCache::start_deferred(PendingCapture& c, bool& dropped) {
    dropped = false;
    if (std::none_of(regions_.begin(), regions_.end(), [](const Region& r) { return r.users == 0; })) {
        return false;
    }
    std::optional<ImageTarget> image = reserve_image(!c.capture.tail.empty(), c.capture.claim);
    if (!image) {
        dropped = true;
        ++counters_.prompt_end_failed;
        return false;
    }
    c.image = std::move(*image);
    copy_prompt_end(c, c.deferred);
    recycle(c.deferred);
    c.deferred = nullptr;
    return true;
}

void TieredPrefixCache::copy_tail_page_to_record(DeviceKVPageHandle page, std::byte* record,
                                                 std::uint32_t group, cudaStream_t stream) const {
    const std::uint32_t layers = lanes_->kv_layers();
    for (std::uint32_t k = 0; k < layers; ++k) {
        const KvPlaneRange planes         = lanes_->kv_layer_planes(k);
        const DeviceKVPageHandle pages[1] = {page};
        std::byte* const records[1]       = {record};
        const std::uint32_t groups[1]     = {group};
        pool_->copy_to_host_records(std::span(pages, 1), std::span(records, 1),
                                    std::span(groups, 1), host_.page, planes.begin, planes.end,
                                    stream);
    }
}

std::vector<std::byte*> TieredPrefixCache::image_segments(const ImageTarget& image) const {
    std::vector<std::byte*> segments;
    segments.reserve(host_.image_slabs);
    for (std::uint32_t i = 0; i < host_.image_slabs; ++i) {
        segments.push_back(image.disk ? region_base(image.region) +
                                            static_cast<std::size_t>(i) * host_.slab_bytes
                                      : slab(image.host.slabs[i]));
    }
    return segments;
}

std::byte* TieredPrefixCache::tail_record(const ImageTarget& image) const {
    return image.disk
               ? region_base(image.region) +
                     static_cast<std::size_t>(host_.image_slabs) * host_.slab_bytes
               : slab(image.host.slabs.back());
}

std::uint32_t TieredPrefixCache::tail_group(const ImageTarget& image) const {
    return image.disk ? kNoRegion - 1U - image.region : slab_group(image.host.slabs.back());
}

std::optional<TieredPrefixCache::ImageTarget> TieredPrefixCache::reserve_image(bool tail,
                                                                               double claim) {
    if (host_tier()) {
        auto host = index_->reserve_host_image(tail, claim);
        if (!host) { return std::nullopt; }
        return ImageTarget{std::move(*host), std::nullopt, kNoRegion};
    }
    if (!disk_writable()) { return std::nullopt; }
    const std::optional<std::uint32_t> region = take_region();
    if (!region) {
        ++counters_.disk_capture_skips;
        return std::nullopt;
    }
    auto disk = index_->reserve_disk_image(tail, claim);
    if (!disk) {
        release_region(*region);
        ++counters_.disk_capture_skips;
        return std::nullopt;
    }
    return ImageTarget{{}, std::move(*disk), *region};
}

void TieredPrefixCache::release_image(ImageTarget&& image) noexcept {
    if (image.disk) {
        index_->release_disk_image(std::move(*image.disk));
        image.disk.reset();
        release_region(image.region);
        image.region = kNoRegion;
    } else {
        index_->release_host_image(std::move(image.host));
    }
}

void TieredPrefixCache::write_header(const ImageTarget& image, const PackedStateHeader& header,
                                     cudaStream_t stream) {
    if (!image.disk) {
        std::memcpy(slab(image.host.slabs.front()), header.data(), kStateHeaderBytes);
        return;
    }
    auto* pinned = static_cast<std::byte*>(regions_[image.region].header.data());
    std::memcpy(pinned, header.data(), kStateHeaderBytes);
    CUDA_CHECK(cudaMemcpyAsync(region_base(image.region), pinned, kStateHeaderBytes,
                               cudaMemcpyHostToDevice, stream));
}

void TieredPrefixCache::copy_capture_group(std::uint32_t group, std::uint32_t lane,
                                           const HostImage& destination, std::byte* tail_record,
                                           std::uint32_t tail_group,
                                           std::optional<DeviceKVPageHandle> tail_page) {
    const KvPlaneRange planes = lanes_->group_kv_planes(group);
    if (tail_page && !planes.empty()) {
        std::byte* const records[1]       = {tail_record};
        const std::uint32_t groups[1]     = {tail_group};
        const DeviceKVPageHandle pages[1] = {*tail_page};
        pool_->copy_to_host_records(pages, records, groups, host_.page, planes.begin, planes.end,
                                    transfer_);
    }
    lanes_->copy_group_to_host(group, lane, destination, transfer_);
}

std::optional<std::uint64_t> TieredPrefixCache::open_staged_capture(std::uint32_t src_lane,
                                                                    bool tail, double claim) {
    auto image = reserve_image(tail, claim);
    if (!image) {
        ++counters_.taps_skipped;
        return std::nullopt;
    }
    const std::uint64_t id = next_staged_++;
    const std::optional<std::uint32_t> gpu_dst =
        acquire_gpu_mirror_lane(src_lane, claim, /*exact_only=*/false);
    if (gpu_dst) {
        GpuLaneSlot& dst = gpu_lanes_[*gpu_dst];
        dst.snapshot.reset();
        dst.pending_capture = id;
        dst.staged_mirror   = true;
        dst.claim           = claim;
    }
    StagedCapture staged{std::move(*image), tail, src_lane, gpu_dst, {}, 0};
    for (std::uint32_t g = 0; g < lanes_->groups(); ++g) { staged.events.push_back(take_event()); }
    staged_.emplace(id, std::move(staged));
    return id;
}

void TieredPrefixCache::capture_group(std::uint64_t staged, std::uint32_t group, std::uint32_t lane,
                                      std::optional<DeviceKVPageHandle> tail_page,
                                      cudaStream_t producer) {
    StagedCapture& s = staged_.at(staged);
    if (group != s.copied || tail_page.has_value() != s.tail) {
        throw std::logic_error("prefix cache: a staged capture's groups are copied out of order");
    }
    if (s.gpu_lane) {
        const GpuLaneSlot& dst = gpu_lanes_[*s.gpu_lane];
        if (!dst.active && dst.staged_mirror && dst.pending_capture == staged) {
            lanes_->copy_group_lane_to_lane(group, lane, *s.gpu_lane, producer);
        } else {
            s.gpu_lane.reset();
        }
    }
    cudaEvent_t start = take_event();
    CUDA_CHECK(cudaEventRecord(start, producer));
    CUDA_CHECK(cudaStreamWaitEvent(transfer_, start, 0));
    recycle(start);
    const std::vector<std::byte*> segments = image_segments(s.image);
    copy_capture_group(group, lane, HostImage{segments, host_.slab_bytes},
                       s.tail ? tail_record(s.image) : nullptr,
                       s.tail ? tail_group(s.image) : 0U, tail_page);
    CUDA_CHECK(cudaEventRecord(s.events[group], transfer_));
    ++s.copied;
}

std::span<const cudaEvent_t> TieredPrefixCache::staged_events(std::uint64_t staged) const {
    return staged_.at(staged).events;
}

void TieredPrefixCache::commit_staged_capture(std::uint64_t staged, Capture&& capture) {
    const auto found = staged_.find(staged);
    if (found == staged_.end() || found->second.copied != lanes_->groups() ||
        found->second.tail != !capture.tail.empty() || capture.tail.size() >= pc::kBlockTokens) {
        throw std::logic_error(
            "prefix cache: a staged capture is committed incomplete or with another tail");
    }
    StagedCapture s = std::move(found->second);
    staged_.erase(found);
    if (capture.anchor.valid()) { index_->pin_node(capture.anchor); }
    write_header(s.image, capture.header, transfer_);
    if (s.gpu_lane) {
        GpuLaneSlot& dst = gpu_lanes_[*s.gpu_lane];
        if (!dst.active && dst.staged_mirror && dst.pending_capture == staged) {
            dst.pending_capture = capture.id;
            dst.staged_mirror   = false;
            dst.claim           = capture.claim;
            ++counters_.gpu_d2d_copies;
        } else {
            s.gpu_lane.reset();
        }
    }
    PendingCapture pending{
        std::move(capture), std::move(s.image), std::move(s.events), nullptr, s.source_lane,
        s.gpu_lane};
    if (pending.image.disk) {
        pending.header_done = take_event();
        CUDA_CHECK(cudaEventRecord(pending.header_done, transfer_));
    } else {
        counters_.host_write_bytes += host_.image_bytes + (s.tail ? host_.page.page_stride : 0U);
        ++counters_.host_image_writes;
    }
    captures_.push_back(std::move(pending));
}

void TieredPrefixCache::abandon_staged_capture(std::uint64_t staged) noexcept {
    const auto found = staged_.find(staged);
    if (found == staged_.end()) { return; }
    if (found->second.gpu_lane) {
        GpuLaneSlot& dst = gpu_lanes_[*found->second.gpu_lane];
        if (dst.staged_mirror && dst.pending_capture == staged) {
            dst.pending_capture = 0;
            dst.staged_mirror   = false;
        }
    }
    for (cudaEvent_t event : found->second.events) {
        (void)cudaEventSynchronize(event);
        recycle(event);
    }
    release_image(std::move(found->second.image));
    staged_.erase(found);
}

std::span<const cudaEvent_t> TieredPrefixCache::capture_events(std::uint64_t id) const noexcept {
    for (const PendingCapture& c : captures_) {
        if (c.capture.id == id) { return c.events; }
    }
    return {};
}

void TieredPrefixCache::order_page_reuse(std::span<const DeviceKVPageLease> pages) const {
    for (const PendingCapture& c : captures_) {
        if (c.staging != nullptr || !c.capture.tail_page || c.capture.tail_lease ||
            c.events.empty()) {
            continue;
        }
        const bool reads = std::any_of(pages.begin(), pages.end(), [&](const DeviceKVPageLease& p) {
            return p.valid() && p.handle() == *c.capture.tail_page;
        });
        if (reads) { CUDA_CHECK(cudaStreamWaitEvent(producer_, c.events.back(), 0)); }
    }
}

void TieredPrefixCache::write_blocks(std::span<const pc::NodeRef> nodes, cudaStream_t producer) {
    if (!host_tier() || nodes.empty() || !index_->valid(nodes.back())) { return; }
    double claim = index_->path_claim(nodes.back());
    for (const PendingCapture& c : captures_) {
        if (std::find(nodes.begin(), nodes.end(), c.capture.anchor) != nodes.end()) {
            claim = std::max(claim, c.capture.claim);
        }
    }
    std::vector<pc::NodeRef> written;
    std::vector<DeviceKVPageHandle> pages;
    std::vector<std::byte*> records;
    std::vector<std::uint32_t> groups;
    for (const pc::NodeRef node : nodes) {
        if (!index_->valid(node)) { continue; }
        const pc::NodeView view = index_->node(node);
        if (view.device != pc::CopyState::Resident || view.host != pc::CopyState::Absent) {
            continue;
        }
        index_->pin_node(node);
        const auto slab_id = index_->begin_host_fill(node, claim);
        if (!slab_id) {
            index_->unpin_node(node);
            break;
        }
        written.push_back(node);
        pages.push_back(page(view.device_id));
        records.push_back(slab(*slab_id));
        groups.push_back(slab_group(*slab_id));
    }
    if (written.empty()) { return; }
    cudaEvent_t start = take_event();
    CUDA_CHECK(cudaEventRecord(start, producer));
    CUDA_CHECK(cudaStreamWaitEvent(transfer_, start, 0));
    recycle(start);
    pool_->copy_to_host_records(pages, records, groups, host_.page, transfer_);
    cudaEvent_t done = take_event();
    CUDA_CHECK(cudaEventRecord(done, transfer_));
    counters_.host_block_writes += written.size();
    counters_.host_write_bytes += written.size() * host_.page.page_stride;
    writes_.push_back(PendingWrite{std::move(written), done});
}

void TieredPrefixCache::resolve_capture_anchor(std::uint64_t id, pc::NodeRef anchor) {
    for (PendingCapture& c : captures_) {
        if (c.capture.id != id) { continue; }
        if (!c.capture.anchor_pending || !anchor.valid()) {
            throw std::logic_error(
                "prefix cache: a capture's anchor is resolved twice or to no block");
        }
        index_->pin_node(anchor);
        c.capture.anchor         = anchor;
        c.capture.anchor_pending = false;
        return;
    }
    throw std::logic_error("prefix cache: an anchor resolved for no pending capture");
}

void TieredPrefixCache::abandon_capture(std::uint64_t id) noexcept {
    const auto found = std::find_if(captures_.begin(), captures_.end(),
                                    [&](const PendingCapture& c) { return c.capture.id == id; });
    if (found == captures_.end()) { return; }
    if (found->gpu_lane) {
        GpuLaneSlot& dst = gpu_lanes_[*found->gpu_lane];
        if (!dst.staged_mirror && dst.pending_capture == id) { dst.pending_capture = 0; }
    }
    if (found->deferred != nullptr) {
        (void)cudaEventSynchronize(found->deferred);
        recycle(found->deferred);
        if (found->capture.anchor.valid()) { index_->unpin_node(found->capture.anchor); }
        captures_.erase(found);
        return;
    }
    (void)cudaEventSynchronize(found->events.back());
    if (found->header_done != nullptr) { (void)cudaEventSynchronize(found->header_done); }
    try {
        while (found->writes != 0) {
            reap_disk();
            if (found->writes != 0) { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
        }
    } catch (...) { std::terminate(); }
    for (cudaEvent_t event : found->events) { recycle(event); }
    recycle(found->header_done);
    if (found->capture.anchor.valid()) { index_->unpin_node(found->capture.anchor); }
    release_image(std::move(found->image));
    captures_.erase(found);
}

void TieredPrefixCache::publish_capture(PendingCapture& c) {
    pc::PublishResult result;
    if (c.image.disk) {
        release_region(c.image.region);
        c.image.region = kNoRegion;
    }
    if (c.image.disk && c.write_failed) {
        index_->release_disk_image(std::move(*c.image.disk));
        c.capture.tail_lease.reset();
    } else {
        std::optional<std::uint32_t> tail_device;
        if (c.capture.tail_lease) { tail_device = adopt_tail(std::move(*c.capture.tail_lease)); }
        result = c.image.disk
                     ? index_->publish_disk_snapshot(c.capture.anchor, c.capture.frontier,
                                                     c.capture.tail, tail_device,
                                                     std::move(*c.image.disk), c.capture.kind,
                                                     c.capture.head_residual, c.capture.exact_only)
                     : index_->publish_host_snapshot(c.capture.anchor, c.capture.frontier,
                                                     c.capture.tail, tail_device,
                                                     std::move(c.image.host), c.capture.kind,
                                                     c.capture.head_residual, c.capture.exact_only);
    }
    if (result.created) {
        snapshot_headers_[result.snapshot.index] = c.capture.header;
        if (c.capture.kind == pc::SnapshotKind::Endpoint && !c.capture.exact_only) {
            ++counters_.endpoints_created;
        } else {
            ++counters_.taps_created;
        }
        if (c.image.disk) {
            journal_waits_.push_back(JournalWait{{}, result.snapshot});
            if (c.capture.anchor.valid()) { path_jobs_.push_back(result.snapshot); }
        }
    }
    // Bind the GPU idle-lane mirror to the published snapshot ref (if the lane stayed idle).
    if (c.gpu_lane) {
        GpuLaneSlot& dst = gpu_lanes_[*c.gpu_lane];
        if (!dst.active && !dst.staged_mirror && dst.pending_capture == c.capture.id) {
            dst.pending_capture = 0;
            if (result.snapshot.valid() && index_->valid(result.snapshot)) {
                if (const auto existing = gpu_snapshot_lane(result.snapshot)) {
                    gpu_lanes_[*existing].last_use_tick = ++gpu_tick_;
                } else if (result.created) {
                    dst.snapshot      = result.snapshot;
                    dst.last_use_tick = ++gpu_tick_;
                }
            }
        }
    }
    if (c.capture.supersedes && index_->valid(*c.capture.supersedes) &&
        (!result.snapshot.valid() || *c.capture.supersedes != result.snapshot)) {
        if (c.capture.exact_only) {
            index_->supersede_passed(*c.capture.supersedes, c.capture.continuation, result.snapshot);
        } else {
            index_->supersede(*c.capture.supersedes, c.capture.continuation);
        }
    }
    if (c.capture.anchor.valid()) { index_->unpin_node(c.capture.anchor); }
    published_[c.capture.id] = result;
    for (cudaEvent_t event : c.events) { recycle(event); }
    c.events.clear();
    recycle(c.header_done);
    c.header_done = nullptr;
}

void TieredPrefixCache::poll() {
    if (store_) { reap_disk(); }
    for (auto it = captures_.begin(); it != captures_.end();) {
        PendingCapture& c = *it;
        if (c.deferred != nullptr) {
            bool dropped = false;
            if (!start_deferred(c, dropped)) {
                if (dropped) {
                    if (c.gpu_lane) {
                        GpuLaneSlot& dst = gpu_lanes_[*c.gpu_lane];
                        if (!dst.staged_mirror && dst.pending_capture == c.capture.id) {
                            dst.pending_capture = 0;
                        }
                    }
                    (void)cudaEventSynchronize(c.deferred);
                    recycle(c.deferred);
                    if (c.capture.anchor.valid()) { index_->unpin_node(c.capture.anchor); }
                    it = captures_.erase(it);
                } else {
                    ++it;
                }
                continue;
            }
        }
        const cudaError_t status =
            cudaEventQuery(c.header_done != nullptr ? c.header_done : c.events.back());
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        c.staging     = nullptr;
        c.source_lane = kNoLane;
        if (c.image.disk) {
            if (!c.writes_issued) { issue_capture_writes(c); }
            if (!c.writes_issued || c.writes != 0) {
                ++it;
                continue;
            }
        }
        if (c.capture.anchor_pending) {
            ++it;
            continue;
        }
        publish_capture(c);
        it = captures_.erase(it);
    }
    while (!writes_.empty()) {
        PendingWrite& w          = writes_.front();
        const cudaError_t status = cudaEventQuery(w.done);
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        for (const pc::NodeRef node : w.nodes) {
            index_->complete_host_fill(node);
            index_->unpin_node(node);
        }
        recycle(w.done);
        writes_.pop_front();
    }
    while (!landing_.empty()) {
        RestoreBatch& batch      = landing_.front();
        const cudaError_t status = cudaEventQuery(batch.events.back());
        if (status == cudaErrorNotReady) { break; }
        CUDA_CHECK(status);
        finish_restore(batch);
        landing_.pop_front();
    }
    if (store_) { poll_disk(); }
}

void TieredPrefixCache::drain() {
    CUDA_CHECK(cudaStreamSynchronize(transfer_));
    CUDA_CHECK(cudaStreamSynchronize(restore_stream_));
    poll();
}

bool TieredPrefixCache::await_extended_endpoint(std::span<const pc::NodeRef> path,
                                                std::span<const TokenId> tokens) {
    for (const PendingCapture& c : captures_) {
        if (c.capture.kind != pc::SnapshotKind::Endpoint || c.capture.exact_only ||
            tokens.size() <= c.capture.frontier) {
            continue;
        }
        const std::uint32_t k = c.capture.frontier / pc::kBlockTokens;
        if (k > 0 && (path.size() < k || path[k - 1] != c.capture.anchor)) { continue; }
        if (!std::equal(c.capture.tail.begin(), c.capture.tail.end(),
                        tokens.begin() + static_cast<std::ptrdiff_t>(k) * pc::kBlockTokens)) {
            continue;
        }
        const std::uint64_t id = c.capture.id;
        CUDA_CHECK(cudaEventSynchronize(c.events.back()));
        poll();
        while (std::any_of(captures_.begin(), captures_.end(),
                           [&](const PendingCapture& p) { return p.capture.id == id; })) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            poll();
        }
        return true;
    }
    return false;
}

std::optional<pc::PublishResult> TieredPrefixCache::capture_result(std::uint64_t id) const {
    const auto found = published_.find(id);
    if (found == published_.end()) { return std::nullopt; }
    return found->second;
}

void TieredPrefixCache::forget_capture(std::uint64_t id) noexcept { published_.erase(id); }

// ---- restores --------------------------------------------------------------------------------------

void TieredPrefixCache::open_restore(cudaStream_t producer) {
    if (restore_.open) { throw std::logic_error("prefix cache: a restore is already open"); }
    restore_          = RestoreBatch{};
    restore_.open     = true;
    restore_.ticket   = RestoreTicket{next_ticket_++};
    cudaEvent_t start = take_event();
    CUDA_CHECK(cudaEventRecord(start, producer));
    CUDA_CHECK(cudaStreamWaitEvent(restore_stream_, start, 0));
    recycle(start);
}

void TieredPrefixCache::restore_block(pc::NodeRef node, DeviceKVPageLease&& destination) {
    if (!restore_.open) { throw std::logic_error("prefix cache: no restore is open"); }
    const pc::NodeView view = index_->node(node);
    if (view.host != pc::CopyState::Resident || view.device != pc::CopyState::Absent) {
        throw std::logic_error("prefix cache: restored block is not Host-only");
    }
    const DeviceKVPageHandle handle = destination.handle();
    const std::uint32_t id          = allocate_block_id(std::move(destination));
    index_->begin_device_fill(node, id);
    index_->pin_node(node);
    restore_.pins.push_back(node);
    restore_.nodes.push_back(node);
    restore_.pages.push_back(PageCopy{handle, slab(view.host_slab), slab_group(view.host_slab)});
    ++counters_.host_block_restores;
}

void TieredPrefixCache::restore_node_page(pc::NodeRef node, DeviceKVPageHandle destination) {
    if (!restore_.open) { throw std::logic_error("prefix cache: no restore is open"); }
    const pc::NodeView view = index_->node(node);
    if (view.host != pc::CopyState::Resident) {
        throw std::logic_error("prefix cache: copied block has no Host copy");
    }
    index_->pin_node(node);
    restore_.pins.push_back(node);
    restore_.pages.push_back(
        PageCopy{destination, slab(view.host_slab), slab_group(view.host_slab)});
}

void TieredPrefixCache::restore_tail_page(pc::SnapshotRef snapshot, DeviceKVPageHandle destination) {
    if (!restore_.open) { throw std::logic_error("prefix cache: no restore is open"); }
    const pc::SnapshotView view = index_->snapshot(snapshot);
    const bool fetched =
        fetch_ && fetch_->ready && !fetch_->failed && fetch_->snapshot == snapshot && fetch_->tail;
    if (view.tail_len == 0 || (view.host != pc::CopyState::Resident && !fetched)) {
        throw std::logic_error("prefix cache: restored tail has no Host copy");
    }
    index_->pin_snapshot(snapshot);
    restore_.snapshot_pins.push_back(snapshot);
    if (view.host == pc::CopyState::Resident) {
        const std::uint32_t tail_slab = view.host_slabs.back();
        restore_.pages.push_back(PageCopy{destination, slab(tail_slab), slab_group(tail_slab)});
        ++counters_.host_tail_restores;
        return;
    }
    ++regions_[fetch_->region].users;
    restore_.regions.push_back(fetch_->region);
    restore_.pages.push_back(
        PageCopy{destination,
                 region_base(fetch_->region) +
                     static_cast<std::size_t>(host_.image_slabs) * host_.slab_bytes,
                 kNoRegion - 1U - fetch_->region});
}

void TieredPrefixCache::restore_image(pc::SnapshotRef snapshot, std::uint32_t lane) {
    if (!restore_.open || restore_.image) {
        throw std::logic_error("prefix cache: image restore is not open");
    }
    const pc::SnapshotView view = index_->snapshot(snapshot);
    const bool fetched = fetch_ && fetch_->ready && !fetch_->failed &&
                         fetch_->snapshot == snapshot && fetch_->region != kNoRegion;
    if (view.host != pc::CopyState::Resident && !fetched) {
        throw std::logic_error("prefix cache: restored image is not on the Host");
    }
    index_->pin_snapshot(snapshot);
    restore_.snapshot_pins.push_back(snapshot);
    restore_.image      = snapshot;
    restore_.image_lane = lane;
    if (view.host == pc::CopyState::Resident) {
        ++counters_.host_image_restores;
        return;
    }
    restore_.image_region = fetch_->region;
    ++regions_[fetch_->region].users;
    restore_.regions.push_back(fetch_->region);
}

void TieredPrefixCache::copy_pages_from_host(std::span<const PageCopy> copies,
                                             std::size_t plane_begin, std::size_t plane_end,
                                             cudaStream_t stream) const {
    if (copies.empty()) { return; }
    std::vector<const std::byte*> records;
    std::vector<std::uint32_t> groups;
    std::vector<DeviceKVPageHandle> pages;
    records.reserve(copies.size());
    groups.reserve(copies.size());
    pages.reserve(copies.size());
    for (const PageCopy& c : copies) {
        records.push_back(c.record);
        groups.push_back(c.group);
        pages.push_back(c.page);
    }
    pool_->copy_from_host_records(records, groups, pages, host_.page, plane_begin, plane_end,
                                  stream);
}

RestoreTicket TieredPrefixCache::submit_restore() {
    if (!restore_.open) { throw std::logic_error("prefix cache: no restore is open"); }
    std::vector<const std::byte*> segments;
    if (restore_.image && restore_.image_region == kNoRegion) {
        const pc::SnapshotView view = index_->snapshot(*restore_.image);
        for (std::uint32_t i = 0; i < host_.image_slabs; ++i) {
            segments.push_back(slab(view.host_slabs[i]));
        }
    }
    const HostImageConst image{segments, host_.slab_bytes};
    for (std::uint32_t g = 0; g < lanes_->groups(); ++g) {
        const KvPlaneRange planes = lanes_->group_kv_planes(g);
        if (!planes.empty()) {
            copy_pages_from_host(restore_.pages, planes.begin, planes.end, restore_stream_);
        }
        if (restore_.image_region != kNoRegion) {
            lanes_->copy_group_from_packed(g, region_base(restore_.image_region),
                                           restore_.image_lane, restore_stream_);
        } else if (restore_.image) {
            lanes_->copy_group_from_host(g, image, restore_.image_lane, restore_stream_);
        }
        cudaEvent_t event = take_event();
        CUDA_CHECK(cudaEventRecord(event, restore_stream_));
        restore_.events.push_back(event);
    }
    counters_.host_restore_bytes +=
        restore_.pages.size() * host_.page.page_stride +
        (restore_.image && restore_.image_region == kNoRegion ? host_.image_bytes : 0U);
    restore_.open              = false;
    const RestoreTicket ticket = restore_.ticket;
    landing_.push_back(std::move(restore_));
    restore_ = RestoreBatch{};
    return ticket;
}

std::span<const cudaEvent_t> TieredPrefixCache::restore_events(RestoreTicket ticket) const noexcept {
    for (const RestoreBatch& batch : landing_) {
        if (batch.ticket.id == ticket.id) { return batch.events; }
    }
    return {};
}

void TieredPrefixCache::order_after_restore(RestoreTicket ticket, cudaStream_t consumer) const {
    const auto events = restore_events(ticket);
    if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(consumer, events.back(), 0)); }
}

void TieredPrefixCache::await_restore(RestoreTicket ticket) {
    const auto events = restore_events(ticket);
    if (!events.empty()) { CUDA_CHECK(cudaEventSynchronize(events.back())); }
    poll();
}

void TieredPrefixCache::finish_restore(RestoreBatch& batch) noexcept {
    for (const pc::NodeRef node : batch.nodes) { index_->complete_device_fill(node); }
    for (const pc::NodeRef node : batch.pins) { index_->unpin_node(node); }
    for (const pc::SnapshotRef snapshot : batch.snapshot_pins) { index_->unpin_snapshot(snapshot); }
    for (const std::uint32_t region : batch.regions) { release_region(region); }
    batch.regions.clear();
    for (cudaEvent_t event : batch.events) { recycle(event); }
    batch.events.clear();
}

void TieredPrefixCache::abort_restore() noexcept {
    if (!restore_.open) { return; }
    for (const pc::NodeRef node : restore_.nodes) { index_->abort_device_fill(node); }
    for (const pc::NodeRef node : restore_.pins) { index_->unpin_node(node); }
    for (const pc::SnapshotRef snapshot : restore_.snapshot_pins) {
        index_->unpin_snapshot(snapshot);
    }
    for (const std::uint32_t region : restore_.regions) { release_region(region); }
    restore_ = RestoreBatch{};
}

void TieredPrefixCache::clear() noexcept {
    try {
        drain();
        if (store_) { drain_disk(); }
        while (fetch_running()) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            poll();
        }
        CUDA_CHECK(cudaStreamSynchronize(transfer_));
        poll();
    } catch (...) {}
    release_fetch();
    for (RestoreBatch& batch : landing_) {
        for (cudaEvent_t event : batch.events) { recycle(event); }
    }
    landing_.clear();
    while (!staged_.empty()) { abandon_staged_capture(staged_.begin()->first); }
    while (!captures_.empty()) { abandon_capture(captures_.front().capture.id); }
    for (PendingWrite& w : writes_) { recycle(w.done); }
    writes_.clear();
    published_.clear();
    for (auto& [id, w] : block_writes_) { recycle(w.copied); }
    block_writes_.clear();
    writer_.reset();
    path_jobs_.clear();
    writer_refused_.clear();
    scanned_epoch_ = UINT64_MAX;
    journal_waits_.clear();
    unreadable_.clear();
    journaled_snapshots_.clear();
    std::fill(slot_journaled_.begin(), slot_journaled_.end(), false);
    for (Region& region : regions_) { region.users = 0; }
    free_staging_.clear();
    for (std::uint32_t i = kStagingRecords; block_staging_ != nullptr && i-- > 0;) {
        free_staging_.push_back(i);
    }
    for (GpuLaneSlot& slot : gpu_lanes_) {
        slot.snapshot.reset();
        slot.pending_capture = 0;
        slot.staged_mirror   = false;
    }
    if (store_) {
        try {
            store_->compact({}, {});
        } catch (...) { disk_broken_ = true; }
    }
    pc::PrefixIndexConfig config = index_->config();
    index_.reset();
    blocks_.clear();
    free_blocks_.clear();
    std::fill(node_block_meta_.begin(), node_block_meta_.end(), -1);
    std::fill(snapshot_headers_.begin(), snapshot_headers_.end(), PackedStateHeader{});
    index_.emplace(config, *this);
}

// ---- PrefixIndexBackend --------------------------------------------------------------------------

void TieredPrefixCache::release_device_block(std::uint32_t device_id) noexcept {
    if (device_id >= blocks_.size() || !blocks_[device_id]) { std::terminate(); }
    try {
        order_page_reuse(std::span<const DeviceKVPageLease>(&*blocks_[device_id], 1));
    } catch (...) { std::terminate(); }
    blocks_[device_id].reset();
    free_blocks_.push_back(device_id);
}

void TieredPrefixCache::release_snapshot(pc::SnapshotRef snapshot) noexcept {
    if (snapshot.index < snapshot_headers_.size()) {
        snapshot_headers_[snapshot.index] = PackedStateHeader{};
    }
    for (GpuLaneSlot& slot : gpu_lanes_) {
        if (slot.snapshot && *slot.snapshot == snapshot) { slot.snapshot.reset(); }
    }
}

void TieredPrefixCache::drop_snapshot_device_image(pc::SnapshotRef) noexcept {}

} // namespace infernix::models::common::prefix
