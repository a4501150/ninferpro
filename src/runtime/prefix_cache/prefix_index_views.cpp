#include "runtime/prefix_cache/prefix_index_internal.h"

#include <algorithm>

namespace infernix::runtime::prefix_cache {

// ---- views -------------------------------------------------------------------------------------

NodeView PrefixCacheIndex::node(NodeRef ref) const {
    const Node& node = require(ref);
    NodeView view;
    view.depth                = node.depth;
    view.parent               = ref_of_node(node.parent);
    view.device_id            = node.device_id;
    view.device               = node.device;
    view.host_slab            = node.host_slab;
    view.host                 = node.host;
    view.disk_slot            = node.disk_slot;
    view.disk                 = node.disk;
    view.pins                 = node.pins;
    view.live_snapshots_below = node.live_below;
    return view;
}

SnapshotView PrefixCacheIndex::snapshot(SnapshotRef ref) const {
    const Snapshot& snapshot = require(ref);
    SnapshotView view;
    view.anchor           = ref_of_node(snapshot.anchor);
    view.frontier         = snapshot.frontier;
    view.tail_len         = snapshot.tail_len;
    view.tail_device      = snapshot.tail_device;
    view.tail_device_copy = snapshot.tail_device_copy;
    view.device_slot      = snapshot.device_slot;
    view.host             = snapshot.host;
    view.host_slabs       = snapshot.host_slabs;
    view.disk             = snapshot.disk;
    view.disk_slots       = snapshot.disk_slots;
    view.pins             = snapshot.pins;
    view.kind             = snapshot.kind;
    view.hits             = snapshot.hits;
    view.superseded       = snapshot.superseded;
    view.head_residual    = snapshot.head_residual;
    view.exact_only       = snapshot.exact_only;
    view.priority         = snapshot.priority;
    view.tail             = std::span<const TokenId>(snapshot.tail.data(), snapshot.tail_len);
    return view;
}

BlockIdentity PrefixCacheIndex::block_identity(NodeRef ref) const {
    const Node& node = require(ref);
    return BlockIdentity{
        .parent      = ref_of_node(node.parent),
        .lookup_hash = node.hash,
        .extra       = node.extra,
        .tokens      = std::span<const TokenId>(node.tokens.data(), node.tokens.size()),
    };
}

std::optional<SnapshotRef> PrefixCacheIndex::slot_owner(std::uint32_t slot) const {
    if (slot >= slot_state_.size() || slot_state_[slot] != SlotState::Owned) {
        return std::nullopt;
    }
    return ref_of_snapshot(slot_owner_[slot]);
}

PrefixIndexStats PrefixCacheIndex::stats() const noexcept {
    PrefixIndexStats stats        = counters_;
    stats.nodes                   = node_count_;
    stats.snapshots               = snapshot_count_;
    stats.host_free_slabs         = static_cast<std::uint32_t>(free_slabs_.size());
    stats.disk_free_slots         = static_cast<std::uint32_t>(free_disk_slots_.size());
    stats.host_backed_slabs       = host_backed_slabs_;
    stats.gdsf_inflation          = inflation_;
    stats.device_evictable_blocks = device_evictable_blocks();
    stats.device_resident_blocks  = device_resident_;
    stats.free_device_slots       = free_slots_;
    stats.held_snapshots          = static_cast<std::uint32_t>(
        std::count_if(holds_.begin(), holds_.end(), [](std::uint32_t held) { return held != kNoId; }));
    return stats;
}

void PrefixCacheIndex::check_invariants() const {
    if (rebuilding_) { invariant("prefix cache checked during a Disk rebuild"); }
    std::vector<std::uint32_t> live(nodes_.size(), 0);
    std::vector<std::uint32_t> slab_uses(config_.host_slabs, 0);
    std::vector<std::uint32_t> slot_uses(config_.disk_slots, 0);
    std::uint32_t occupied_nodes = 0;
    for (std::uint32_t i = 0; i < nodes_.size(); ++i) {
        const Node& node = nodes_[i];
        if (!node.occupied) {
            if (lru_links_[i].list != kNoList || host_lru_links_[i].list != kNoList || node.dead[kHostTier].linked ||
                node.dead[kDiskTier].linked) {
                invariant("free node is linked");
            }
            continue;
        }
        ++occupied_nodes;
        if (node.parent != kNoId) {
            const Node& parent = nodes_[node.parent];
            if (!parent.occupied || parent.depth + 1U != node.depth) {
                invariant("node parent is inconsistent");
            }
            if (parent.pins < node.pins) { invariant("pinned node has a less pinned parent"); }
        } else if (node.depth != 0) {
            invariant("root child has nonzero depth");
        }
        if (node.device == CopyState::Absent && node.host == CopyState::Absent &&
            node.disk == CopyState::Absent) {
            invariant("node has no copy");
        }
        if (node.host != CopyState::Absent) {
            if (node.host_slab >= config_.host_slabs) { invariant("node slab out of range"); }
            ++slab_uses[node.host_slab];
        }
        if (node.disk != CopyState::Absent) {
            if (node.disk_slot >= config_.disk_slots) { invariant("node disk slot out of range"); }
            ++slot_uses[node.disk_slot];
            if (node.disk == CopyState::Filling && node.pins == 0) {
                invariant("node disk fill is not pinned");
            }
        }
        const bool lru = node.device == CopyState::Resident && node.pins == 0;
        const std::uint8_t list = lru ? lru_list(node_backed(node), node.hold) : kNoList;
        if (lru_links_[i].list != list) { invariant("node LRU membership is inconsistent"); }
        const bool host_backed =
            node.host == CopyState::Resident && node.disk == CopyState::Resident && node.pins == 0;
        if (host_lru_links_[i].list != (host_backed ? (node.hold != kNoHold ? 1 : 0) : kNoList)) {
            invariant("node Host-backed membership is inconsistent");
        }
        for (const std::size_t tier : {kHostTier, kDiskTier}) {
            const CopyState copy = tier == kHostTier ? node.host : node.disk;
            const bool dead = copy == CopyState::Resident && node.live_below == 0 && node.pins == 0;
            if (dead != node.dead[tier].linked) { invariant("node dead membership is inconsistent"); }
        }
    }
    for (const std::size_t tier : {kHostTier, kDiskTier}) {
        std::uint32_t previous = kNoId;
        for (std::uint32_t entry = dead_[tier].head; entry != kNoId;
             entry               = nodes_[entry].dead[tier].next) {
            if (!nodes_[entry].dead[tier].linked || nodes_[entry].dead[tier].prev != previous) {
                invariant("dead list is inconsistent");
            }
            previous = entry;
        }
        if (previous != dead_[tier].tail) { invariant("dead list tail is inconsistent"); }
    }
    if (occupied_nodes != node_count_) { invariant("node count mismatch"); }
    std::uint32_t resident = 0;
    for (const Node& node : nodes_) {
        if (node.occupied && node.device == CopyState::Resident) { ++resident; }
    }
    if (resident != device_resident_) { invariant("device resident count mismatch"); }
    if (static_cast<std::uint32_t>(
            std::count(slot_state_.begin(), slot_state_.end(), SlotState::Free)) != free_slots_) {
        invariant("free device slot count mismatch");
    }
    std::uint32_t occupied_snapshots = 0;
    std::vector<std::uint32_t> retained(nodes_.size(), 0);
    std::uint32_t top_level = 0;
    for (std::uint32_t i = 0; i < snapshots_.size(); ++i) {
        const Snapshot& snapshot = snapshots_[i];
        if (!snapshot.occupied) { continue; }
        ++occupied_snapshots;
        if (!snapshot_valid(snapshot)) { invariant("indexed snapshot is not valid"); }
        if (snapshot.exact_only && !snapshot.head_residual) {
            invariant("exact-only snapshot requires head_residual");
        }
        for (std::uint32_t current = snapshot.anchor; current != kNoId;
             current               = nodes_[current].parent) {
            ++live[current];
            if (!snapshot.superseded) { ++retained[current]; }
        }
        if (snapshot.ancestor != find_ancestor(i)) {
            invariant("snapshot ancestor is not the nearest snapshot above it");
        }
        const std::vector<std::uint32_t>& siblings =
            snapshot.ancestor == kNoId ? top_snapshots_ : snapshots_[snapshot.ancestor].dependents;
        if (std::count(siblings.begin(), siblings.end(), i) != 1) {
            invariant("snapshot is not listed once under its ancestor");
        }
        if (snapshot.ancestor == kNoId) { ++top_level; }
        for (const std::uint32_t other : snapshot.dependents) {
            if (!snapshots_[other].occupied || snapshots_[other].ancestor != i) {
                invariant("snapshot dependent does not name it as its ancestor");
            }
        }
        for (const std::uint32_t slab : snapshot.host_slabs) {
            if (slab >= config_.host_slabs) { invariant("snapshot slab out of range"); }
            ++slab_uses[slab];
        }
        if ((snapshot.disk == CopyState::Absent) != snapshot.disk_slots.empty() ||
            (snapshot.disk != CopyState::Absent &&
             snapshot.disk_slots.size() != config_.image_slabs + (snapshot.tail_len != 0 ? 1U : 0U))) {
            invariant("snapshot disk slots do not match its Disk copy");
        }
        if (snapshot.disk == CopyState::Filling && snapshot.pins == 0) {
            invariant("snapshot disk fill is not pinned");
        }
        for (const std::uint32_t slot : snapshot.disk_slots) {
            if (slot >= config_.disk_slots) { invariant("snapshot disk slot out of range"); }
            ++slot_uses[slot];
        }
        if (snapshot.device_slot != kNoId &&
            (slot_state_[snapshot.device_slot] != SlotState::Owned ||
             slot_owner_[snapshot.device_slot] != i)) {
            invariant("snapshot slot ownership is inconsistent");
        }
    }
    if (occupied_snapshots != snapshot_count_) { invariant("snapshot count mismatch"); }
    if (top_level != top_snapshots_.size()) {
        invariant("top-level snapshot list is inconsistent");
    }
    for (std::uint32_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].occupied && nodes_[i].live_below != live[i]) {
            invariant("live snapshot count is inconsistent");
        }
        if (nodes_[i].occupied && nodes_[i].retained_below != retained[i]) {
            invariant("retained snapshot count is inconsistent");
        }
    }
    for (const std::uint32_t slab : free_slabs_) { ++slab_uses[slab]; }
    // Free + owned + reserved = every slab, each exactly once.
    for (std::uint32_t slab = 0; slab < slab_reserved_.size(); ++slab) {
        if (slab_reserved_[slab]) { ++slab_uses[slab]; }
    }
    for (const std::uint32_t uses : slab_uses) {
        if (uses != 1) { invariant("host slab is leaked or shared"); }
    }
    for (const std::uint32_t slot : free_disk_slots_) { ++slot_uses[slot]; }
    for (std::uint32_t slot = 0; slot < disk_reserved_.size(); ++slot) {
        if (disk_reserved_[slot]) { ++slot_uses[slot]; }
    }
    for (const std::uint32_t uses : slot_uses) {
        if (uses != 1) { invariant("disk slot is leaked or shared"); }
    }
    std::array<std::uint32_t, 2> kinds{};
    for (std::size_t list = 0; list < kLruLists; ++list) {
        std::uint32_t counted = 0;
        for (std::uint32_t entry = lru_[list].head; entry != kNoId;
             entry               = lru_links_[entry].next) {
            ++counted;
        }
        if (counted != lru_[list].count) { invariant("LRU count mismatch"); }
        kinds[list % 2] += counted;
    }
    if (kinds[kBacked] != lru_backed_ || kinds[kUnbacked] != lru_unbacked_) {
        invariant("LRU totals mismatch");
    }
    // Queue holds: each held snapshot names its rank, and each node carries the lowest rank of a
    // held snapshot on whose anchor path it lies.
    std::vector<std::uint8_t> holds(nodes_.size(), kNoHold);
    for (std::uint32_t rank = 0; rank < holds_.size(); ++rank) {
        const std::uint32_t held = holds_[rank];
        if (held == kNoId) { continue; }
        if (!snapshots_[held].occupied || snapshots_[held].hold != rank) {
            invariant("held snapshot does not carry its rank");
        }
        for (std::uint32_t current = snapshots_[held].anchor; current != kNoId;
             current               = nodes_[current].parent) {
            holds[current] = std::min(holds[current], static_cast<std::uint8_t>(rank));
        }
    }
    for (std::uint32_t i = 0; i < snapshots_.size(); ++i) {
        const Snapshot& snapshot = snapshots_[i];
        if (snapshot.hold != kNoHold &&
            (!snapshot.occupied || snapshot.hold >= holds_.size() || holds_[snapshot.hold] != i)) {
            invariant("snapshot hold is not in the queue holds");
        }
        const std::uint32_t entry = config_.max_nodes + i;
        const bool lru            = snapshot.occupied && snapshot.tail_len != 0 &&
                         snapshot.tail_device_copy == CopyState::Resident && snapshot.pins == 0;
        if (lru_links_[entry].list != (lru ? lru_list(tail_backed(snapshot), snapshot.hold) : kNoList)) {
            invariant("snapshot tail LRU membership is inconsistent");
        }
        const bool host_backed = snapshot.occupied && snapshot.host == CopyState::Resident &&
                                 snapshot.disk == CopyState::Resident && snapshot.pins == 0;
        if (host_lru_links_[entry].list != (host_backed ? (snapshot.hold != kNoHold ? 1 : 0) : kNoList)) {
            invariant("snapshot Host-backed membership is inconsistent");
        }
    }
    std::uint32_t backed_slabs = 0;
    for (std::size_t list = 0; list < host_lru_.size(); ++list) {
        std::uint32_t counted = 0;
        for (std::uint32_t entry = host_lru_[list].head; entry != kNoId; entry = host_lru_links_[entry].next) {
            ++counted;
            backed_slabs += host_lru_slabs_[entry];
        }
        if (counted != host_lru_[list].count) { invariant("Host-backed list count mismatch"); }
    }
    if (backed_slabs != host_backed_slabs_) { invariant("Host-backed slab total mismatch"); }
    for (std::uint32_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].occupied && nodes_[i].hold != holds[i]) {
            invariant("node hold is inconsistent");
        }
    }
}

} // namespace infernix::runtime::prefix_cache
