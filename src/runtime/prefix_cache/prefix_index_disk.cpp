#include "runtime/prefix_cache/prefix_index_internal.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace infernix::runtime::prefix_cache {

// ---- disk residency ----------------------------------------------------------------------------

void PrefixCacheIndex::free_disk_slot(std::uint32_t slot) {
    free_disk_slots_.push_back(slot);
    std::push_heap(free_disk_slots_.begin(), free_disk_slots_.end(), std::greater<>{});
}

std::uint32_t PrefixCacheIndex::pick_disk_victim(std::uint32_t protect) const {
    std::uint32_t superseded = kNoId;
    std::uint32_t retained   = kNoId;
    for (std::uint32_t i = 0; i < snapshots_.size(); ++i) {
        const Snapshot& snapshot = snapshots_[i];
        if (!snapshot.occupied || i == protect || snapshot.pins != 0 || snapshot.hold != kNoHold ||
            snapshot.disk != CopyState::Resident) {
            continue;
        }
        if (snapshot.superseded) {
            if (superseded == kNoId ||
                snapshot.superseded_tick < snapshots_[superseded].superseded_tick) {
                superseded = i;
            }
        } else if (retained == kNoId || snapshot.priority < snapshots_[retained].priority ||
                   (snapshot.priority == snapshots_[retained].priority &&
                    snapshot.last_hit_tick < snapshots_[retained].last_hit_tick)) {
            retained = i;
        }
    }
    return superseded != kNoId ? superseded : retained;
}

void PrefixCacheIndex::drop_snapshot_disk_copy(std::uint32_t index) {
    Snapshot& snapshot = snapshots_[index];
    if (snapshot.disk != CopyState::Resident) { invariant("prefix cache drops a non-resident record"); }
    backend_->release_disk_record(snapshot.disk_slots);
    for (const std::uint32_t slot : snapshot.disk_slots) { free_disk_slot(slot); }
    snapshot.disk_slots.clear();
    snapshot.disk = CopyState::Absent;
    refresh_tail(index);
}

bool PrefixCacheIndex::allocate_disk_slots(std::uint32_t count, std::vector<std::uint32_t>& out,
                                           std::uint32_t protect_snapshot, double claim) {
    if (rebuilding_) { invariant("prefix cache allocates Disk slots during a rebuild"); }
    out.clear();
    if (count > config_.disk_slots) { return false; }
    while (free_disk_slots_.size() < count) {
        if (dead_[kDiskTier].head != kNoId) {
            const std::uint32_t victim = dead_[kDiskTier].head;
            ++counters_.disk_dead_reclaims;
            if (nodes_[victim].device == CopyState::Absent && nodes_[victim].host == CopyState::Absent) {
                remove_subtree(victim);
            } else {
                drop_node_disk_copy(victim);
            }
            continue;
        }
        const std::uint32_t victim = pick_disk_victim(protect_snapshot);
        if (victim == kNoId) { return false; }
        const Snapshot& chosen = snapshots_[victim];
        if (!chosen.superseded && chosen.priority > claim) { return false; }
        if (!chosen.superseded) { inflation_ = std::max(inflation_, chosen.priority); }
        const bool elsewhere =
            chosen.host == CopyState::Resident ||
            (chosen.device_slot != kNoId &&
             (chosen.tail_len == 0 || chosen.tail_device_copy == CopyState::Resident));
        if (elsewhere) {
            drop_snapshot_disk_copy(victim);
        } else {
            remove_snapshot(victim);
        }
        ++counters_.disk_snapshot_evictions;
    }
    for (std::uint32_t taken = 0; taken < count; ++taken) {
        std::pop_heap(free_disk_slots_.begin(), free_disk_slots_.end(), std::greater<>{});
        out.push_back(free_disk_slots_.back());
        free_disk_slots_.pop_back();
    }
    return true;
}

std::optional<std::uint32_t> PrefixCacheIndex::begin_node_disk_fill(NodeRef ref, double claim) {
    Node& node = require(ref);
    if (node.disk != CopyState::Absent || node.pins == 0 ||
        (node.device != CopyState::Resident && node.host != CopyState::Resident)) {
        invariant("prefix cache disk fill requires a pinned node with a Device or Host copy");
    }
    if (config_.disk_slots == 0) { return std::nullopt; }
    std::vector<std::uint32_t> slot;
    if (!allocate_disk_slots(1, slot, kNoId, claim)) { return std::nullopt; }
    Node& filled     = nodes_[ref.index];
    filled.disk      = CopyState::Filling;
    filled.disk_slot = slot.front();
    refresh_node(ref.index);
    return slot.front();
}

void PrefixCacheIndex::complete_node_disk_fill(NodeRef ref) {
    Node& node = require(ref);
    if (node.disk != CopyState::Filling) { invariant("prefix cache disk fill not open"); }
    node.disk = CopyState::Resident;
    refresh_node(ref.index);
}

void PrefixCacheIndex::abort_node_disk_fill(NodeRef ref) {
    Node& node = require(ref);
    if (node.disk != CopyState::Filling) { invariant("prefix cache disk fill not open"); }
    free_disk_slot(node.disk_slot);
    node.disk      = CopyState::Absent;
    node.disk_slot = kNoId;
    refresh_node(ref.index);
}

bool PrefixCacheIndex::begin_snapshot_disk_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.disk != CopyState::Absent || snapshot.pins == 0 || !snapshot_valid(snapshot)) {
        invariant("prefix cache snapshot disk fill requires a pinned snapshot without a Disk copy");
    }
    if (config_.disk_slots == 0) { return false; }
    std::vector<std::uint32_t> slots;
    const std::uint32_t count = config_.image_slabs + (snapshot.tail_len != 0 ? 1U : 0U);
    if (!allocate_disk_slots(count, slots, ref.index, snapshot.priority)) { return false; }
    Snapshot& filled  = snapshots_[ref.index];
    filled.disk_slots = std::move(slots);
    filled.disk       = CopyState::Filling;
    return true;
}

void PrefixCacheIndex::complete_snapshot_disk_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.disk != CopyState::Filling) { invariant("prefix cache snapshot disk fill not open"); }
    snapshot.disk = CopyState::Resident;
    refresh_tail(ref.index);
}

void PrefixCacheIndex::abort_snapshot_disk_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.disk != CopyState::Filling) { invariant("prefix cache snapshot disk fill not open"); }
    for (const std::uint32_t slot : snapshot.disk_slots) { free_disk_slot(slot); }
    snapshot.disk_slots.clear();
    snapshot.disk = CopyState::Absent;
    refresh_tail(ref.index);
}

std::vector<SnapshotRef> PrefixCacheIndex::disk_write_candidates(std::size_t count) const {
    std::vector<std::uint32_t> order;
    for (std::uint32_t i = 0; i < snapshots_.size(); ++i) {
        const Snapshot& snapshot = snapshots_[i];
        if (snapshot.occupied && !snapshot.superseded && snapshot.host == CopyState::Resident &&
            snapshot.disk == CopyState::Absent) {
            order.push_back(i);
        }
    }
    const auto first = [&](std::uint32_t left, std::uint32_t right) {
        const Snapshot& a = snapshots_[left];
        const Snapshot& b = snapshots_[right];
        if (a.hold != b.hold) { return a.hold < b.hold; } // kNoHold sorts last
        if (a.priority != b.priority) { return a.priority > b.priority; }
        return a.last_hit_tick > b.last_hit_tick;
    };
    const std::size_t kept = std::min(count, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kept), order.end(), first);
    std::vector<SnapshotRef> out;
    out.reserve(kept);
    for (std::size_t i = 0; i < kept; ++i) { out.push_back(ref_of_snapshot(order[i])); }
    return out;
}

double PrefixCacheIndex::path_claim(NodeRef ref) const {
    (void)require(ref);
    double claim = 0.0;
    for (std::uint32_t current = ref.index; current != kNoId; current = nodes_[current].parent) {
        for (const std::uint32_t index : nodes_[current].snapshots) {
            if (!snapshots_[index].superseded) { claim = std::max(claim, snapshots_[index].priority); }
        }
    }
    for (const std::uint32_t index : root_snapshots_) {
        if (!snapshots_[index].superseded) { claim = std::max(claim, snapshots_[index].priority); }
    }
    return claim;
}

void PrefixCacheIndex::disk_records_below(NodeRef node, std::vector<NodeRef>& blocks,
                                          std::vector<SnapshotRef>& snapshots) const {
    (void)require(node);
    std::vector<std::uint32_t> level{node.index};
    while (!level.empty()) {
        std::vector<std::uint32_t> next;
        for (const std::uint32_t index : level) {
            for (const std::uint32_t snapshot : nodes_[index].snapshots) {
                if (snapshots_[snapshot].disk == CopyState::Resident) { snapshots.push_back(ref_of_snapshot(snapshot)); }
            }
            for (const std::uint32_t child : nodes_[index].children) {
                if (nodes_[child].disk == CopyState::Resident) { blocks.push_back(ref_of_node(child)); }
                next.push_back(child);
            }
        }
        level.swap(next);
    }
}

void PrefixCacheIndex::begin_disk_rebuild() {
    if (config_.disk_slots == 0 || node_count_ != 0 || snapshot_count_ != 0 || rebuilding_) {
        invariant("prefix cache Disk rebuild requires an empty index with a Disk tier");
    }
    rebuilding_ = true;
    disk_rebuilt_.assign(config_.disk_slots, false);
}

std::optional<NodeRef> PrefixCacheIndex::restore_disk_block(NodeRef parent, std::uint64_t lookup_hash,
                                                            std::span<const TokenId> tokens,
                                                            std::uint64_t extra, std::uint32_t slot) {
    if (!rebuilding_ || tokens.size() != kBlockTokens) {
        throw std::invalid_argument("prefix cache Disk block restore outside a rebuild");
    }
    if (parent.valid() && require(parent).disk != CopyState::Resident) {
        invariant("prefix cache restored Disk block has no Disk-resident parent");
    }
    if (slot >= config_.disk_slots || disk_rebuilt_[slot] || free_nodes_.empty() ||
        find_child(parent, lookup_hash, tokens, extra)) {
        return std::nullopt;
    }
    const std::uint32_t index = emplace_node(parent.valid() ? parent.index : kNoId, lookup_hash, tokens, extra);
    Node& node                = nodes_[index];
    node.disk_slot            = slot;
    node.disk                 = CopyState::Resident;
    disk_rebuilt_[slot]       = true;
    refresh_node(index);
    return ref_of_node(index);
}

std::optional<SnapshotRef> PrefixCacheIndex::restore_disk_snapshot(
    NodeRef anchor, std::uint32_t frontier, std::span<const TokenId> tail, SnapshotKind kind,
    std::uint32_t hits, bool head_residual, std::span<const std::uint32_t> slots,
    bool exact_only) {
    if (!rebuilding_ || tail.size() >= kBlockTokens || (exact_only && !head_residual)) {
        throw std::invalid_argument("prefix cache Disk snapshot restore outside a rebuild");
    }
    const std::uint32_t anchor_index = anchor.valid() ? anchor.index : kNoId;
    const std::uint32_t base = anchor.valid() ? (require(anchor).depth + 1U) * kBlockTokens : 0U;
    if (frontier == 0 || frontier != base + static_cast<std::uint32_t>(tail.size()) ||
        (anchor.valid() && nodes_[anchor_index].disk != CopyState::Resident)) {
        throw std::invalid_argument("prefix cache restored Disk snapshot does not match its anchor");
    }
    if (slots.size() != config_.image_slabs + (tail.empty() ? 0U : 1U) || free_snapshots_.empty()) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] >= config_.disk_slots || disk_rebuilt_[slots[i]] ||
            std::find(slots.begin(), slots.begin() + static_cast<std::ptrdiff_t>(i), slots[i]) !=
                slots.begin() + static_cast<std::ptrdiff_t>(i)) {
            return std::nullopt;
        }
    }
    const std::vector<std::uint32_t>& anchored =
        anchor.valid() ? nodes_[anchor_index].snapshots : root_snapshots_;
    for (const std::uint32_t existing : anchored) {
        const Snapshot& other = snapshots_[existing];
        if (other.tail_len == tail.size() && std::equal(tail.begin(), tail.end(), other.tail.begin())) {
            return std::nullopt;
        }
    }
    const std::uint32_t index =
        emplace_snapshot(anchor_index, frontier, tail, kind, hits, head_residual, exact_only);
    Snapshot& snapshot        = snapshots_[index];
    snapshot.disk_slots.assign(slots.begin(), slots.end());
    snapshot.disk = CopyState::Resident;
    for (const std::uint32_t slot : slots) { disk_rebuilt_[slot] = true; }
    refresh_tail(index);
    return ref_of_snapshot(index);
}

void PrefixCacheIndex::end_disk_rebuild() {
    if (!rebuilding_) { invariant("prefix cache Disk rebuild was not begun"); }
    rebuilding_ = false;
    free_disk_slots_.clear();
    for (std::uint32_t slot = 0; slot < config_.disk_slots; ++slot) {
        if (!disk_rebuilt_[slot]) { free_disk_slots_.push_back(slot); }
    }
    std::make_heap(free_disk_slots_.begin(), free_disk_slots_.end(), std::greater<>{});
    disk_rebuilt_.clear();
}

} // namespace infernix::runtime::prefix_cache
