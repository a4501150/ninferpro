#include "runtime/prefix_cache/prefix_index_internal.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace infernix::runtime::prefix_cache {

// ---- membership maintenance ------------------------------------------------------------------

std::uint8_t PrefixCacheIndex::lru_list(bool backed, std::uint8_t hold) noexcept {
    const std::uint8_t kind = backed ? kBacked : kUnbacked;
    return hold == kNoHold ? kind : static_cast<std::uint8_t>(2U + 2U * hold + kind);
}

void PrefixCacheIndex::refresh_node(std::uint32_t index) {
    const Node& node = nodes_[index];
    const bool lru   = node.occupied && node.device == CopyState::Resident && node.pins == 0;
    const std::uint8_t list = lru ? lru_list(node_backed(node), node.hold) : kNoList;
    if (lru_links_[index].list != list) {
        if (lru_links_[index].list != kNoList) { lru_remove(index); }
        if (list != kNoList) { lru_append(index, list); }
    }
    host_lru_update(index,
                    node.occupied && node.host == CopyState::Resident && node.disk == CopyState::Resident &&
                        node.pins == 0,
                    node.hold != kNoHold);
    for (const std::size_t tier : {kHostTier, kDiskTier}) {
        const CopyState copy = tier == kHostTier ? node.host : node.disk;
        const bool dead      = node.occupied && copy == CopyState::Resident &&
                          node.live_below == 0 && node.pins == 0;
        if (dead == node.dead[tier].linked) { continue; }
        if (dead) {
            dead_append(index, tier);
        } else {
            dead_remove(index, tier);
        }
    }
}

void PrefixCacheIndex::refresh_tail(std::uint32_t index) {
    const Snapshot& snapshot  = snapshots_[index];
    const std::uint32_t entry = config_.max_nodes + index;
    const bool lru    = snapshot.occupied && snapshot.tail_len != 0 &&
                        snapshot.tail_device_copy == CopyState::Resident && snapshot.pins == 0;
    const std::uint8_t list = lru ? lru_list(tail_backed(snapshot), snapshot.hold) : kNoList;
    if (lru_links_[entry].list != list) {
        if (lru_links_[entry].list != kNoList) { lru_remove(entry); }
        if (list != kNoList) { lru_append(entry, list); }
    }
    host_lru_update(entry,
                    snapshot.occupied && snapshot.host == CopyState::Resident &&
                        snapshot.disk == CopyState::Resident && snapshot.pins == 0,
                    snapshot.hold != kNoHold);
}

void PrefixCacheIndex::host_lru_update(std::uint32_t entry, bool backed, bool held) {
    const std::uint8_t list = backed ? (held ? 1 : 0) : kNoList;
    LruLink& link           = host_lru_links_[entry];
    if (link.list == list) { return; }
    host_lru_remove(entry);
    if (list == kNoList) { return; }
    LruList& target = host_lru_[list];
    link.list       = list;
    link.prev       = target.tail;
    link.next       = kNoId;
    if (target.tail != kNoId) {
        host_lru_links_[target.tail].next = entry;
    } else {
        target.head = entry;
    }
    target.tail = entry;
    ++target.count;
    host_lru_slabs_[entry] = entry < config_.max_nodes
                                 ? 1U
                                 : static_cast<std::uint32_t>(snapshots_[entry - config_.max_nodes].host_slabs.size());
    host_backed_slabs_ += host_lru_slabs_[entry];
}

void PrefixCacheIndex::host_lru_remove(std::uint32_t entry) {
    LruLink& link = host_lru_links_[entry];
    if (link.list == kNoList) { return; }
    LruList& list = host_lru_[link.list];
    if (link.prev != kNoId) {
        host_lru_links_[link.prev].next = link.next;
    } else {
        list.head = link.next;
    }
    if (link.next != kNoId) {
        host_lru_links_[link.next].prev = link.prev;
    } else {
        list.tail = link.prev;
    }
    --list.count;
    host_backed_slabs_ -= host_lru_slabs_[entry];
    host_lru_slabs_[entry] = 0;
    link                   = LruLink{};
}

bool PrefixCacheIndex::evict_host_backed() {
    const std::uint32_t entry = host_lru_[0].head != kNoId ? host_lru_[0].head : host_lru_[1].head;
    if (entry == kNoId) { return false; }
    ++counters_.host_backed_evictions;
    if (entry < config_.max_nodes) {
        drop_node_host_copy(entry);
        return true;
    }
    const std::uint32_t index = entry - config_.max_nodes;
    Snapshot& snapshot        = snapshots_[index];
    for (const std::uint32_t slab : snapshot.host_slabs) { free_slab(slab); }
    snapshot.host_slabs.clear();
    snapshot.host = CopyState::Absent;
    refresh_tail(index);
    return true;
}

void PrefixCacheIndex::lru_remove(std::uint32_t entry) {
    LruLink& link = lru_links_[entry];
    if (link.list == kNoList) { return; }
    LruList& list = lru_[link.list];
    if (link.prev != kNoId) {
        lru_links_[link.prev].next = link.next;
    } else {
        list.head = link.next;
    }
    if (link.next != kNoId) {
        lru_links_[link.next].prev = link.prev;
    } else {
        list.tail = link.prev;
    }
    --list.count;
    --(link.list % 2 == 0 ? lru_backed_ : lru_unbacked_);
    link = LruLink{};
}

void PrefixCacheIndex::lru_append(std::uint32_t entry, std::uint8_t list_id) {
    LruLink& link = lru_links_[entry];
    LruList& list = lru_[list_id];
    link.list     = list_id;
    link.prev     = list.tail;
    link.next     = kNoId;
    if (list.tail != kNoId) {
        lru_links_[list.tail].next = entry;
    } else {
        list.head = entry;
    }
    list.tail = entry;
    ++list.count;
    ++(list_id % 2 == 0 ? lru_backed_ : lru_unbacked_);
}

std::uint32_t PrefixCacheIndex::lru_pop(std::uint8_t list_id) {
    const std::uint32_t entry = lru_[list_id].head;
    if (entry != kNoId) { lru_remove(entry); }
    return entry;
}

std::uint32_t PrefixCacheIndex::lru_pop_victim(bool unbacked) {
    for (const bool backed : {true, false}) {
        if (!backed && !unbacked) { break; }
        const std::uint8_t unheld = lru_list(backed, kNoHold);
        if (lru_[unheld].count != 0) { return lru_pop(unheld); }
        for (std::uint32_t rank = kMaxQueueHolds; rank-- > 0;) {
            const std::uint8_t list = lru_list(backed, static_cast<std::uint8_t>(rank));
            if (lru_[list].count != 0) {
                ++counters_.held_device_evictions;
                return lru_pop(list);
            }
        }
    }
    return kNoId;
}

void PrefixCacheIndex::dead_remove(std::uint32_t index, std::size_t tier) {
    DeadLink& link = nodes_[index].dead[tier];
    if (!link.linked) { return; }
    DeadList& list = dead_[tier];
    if (link.prev != kNoId) {
        nodes_[link.prev].dead[tier].next = link.next;
    } else {
        list.head = link.next;
    }
    if (link.next != kNoId) {
        nodes_[link.next].dead[tier].prev = link.prev;
    } else {
        list.tail = link.prev;
    }
    link = DeadLink{};
}

void PrefixCacheIndex::dead_append(std::uint32_t index, std::size_t tier) {
    DeadLink& link = nodes_[index].dead[tier];
    DeadList& list = dead_[tier];
    link.prev      = list.tail;
    link.next      = kNoId;
    if (list.tail != kNoId) {
        nodes_[list.tail].dead[tier].next = index;
    } else {
        list.head = index;
    }
    list.tail   = index;
    link.linked = true;
}

void PrefixCacheIndex::adjust_live(std::uint32_t anchor, int delta) {
    for (std::uint32_t current = anchor; current != kNoId; current = nodes_[current].parent) {
        Node& node = nodes_[current];
        if (delta < 0 && node.live_below == 0) {
            invariant("prefix cache live snapshot count underflow");
        }
        node.live_below = delta < 0 ? node.live_below - 1U : node.live_below + 1U;
        refresh_node(current);
    }
}

void PrefixCacheIndex::set_device(Node& node, CopyState state) noexcept {
    if (node.device == CopyState::Resident) { --device_resident_; }
    if (state == CopyState::Resident) { ++device_resident_; }
    node.device = state;
}

void PrefixCacheIndex::set_slot(std::uint32_t slot, SlotState state) noexcept {
    if (slot_state_[slot] == SlotState::Free) { --free_slots_; }
    if (state == SlotState::Free) { ++free_slots_; }
    slot_state_[slot] = state;
}

// ---- tree mutation -----------------------------------------------------------------------------

InsertResult PrefixCacheIndex::insert_block(NodeRef parent, std::uint64_t lookup_hash,
                                            std::span<const TokenId> block_tokens,
                                            std::uint64_t extra, std::uint32_t device_id,
                                            bool attach) {
    const std::uint32_t parent_index = parent.valid() ? parent.index : kNoId;
    if (parent.valid() && require(parent).pins == 0) {
        invariant("prefix cache insertion parent is not pinned by the inserting sequence");
    }
    if (device_id == kNoId) { throw std::invalid_argument("prefix cache block has no device id"); }
    if (const auto existing = find_child(parent, lookup_hash, block_tokens, extra)) {
        Node& node = nodes_[existing->index];
        InsertResult result{*existing, false, false};
        // A fill in flight reads a record the page would displace (a Disk write the Host record, a
        // fetch the Disk record into the Host): no attach then, and the page stays private.
        const bool filling = node.host == CopyState::Filling || node.disk == CopyState::Filling;
        const bool unpinned = node.pins == 0;
        if (attach && node.device == CopyState::Absent && !filling) {
            // A host-only block recomputed by this sequence regains its Device copy.
            node.device_id = device_id;
            set_device(node, CopyState::Resident);
            result.device_attached = true;
        } else if (attach && node.device == CopyState::Resident && unpinned && !filling) {
            // A block recomputed by this sequence whose Device copy nobody maps: the sequence's page
            // replaces it, so the two never hold two pages for one block (the sequence pins its
            // own, and an evictable copy would otherwise become pinned beside it).
            result.replaced_device_id = node.device_id;
            node.device_id            = device_id;
            result.device_attached    = true;
        }
        // The recomputation's page differs from the record whenever it ran on another call grid
        // (a resume inside the block), so a Host record the page displaced no longer describes
        // the block: it would serve a later Host restore, and a snapshot over the path, bits the
        // recomputing sequence's own state contradicts. The record is dropped and the sequence's
        // release writes the page back through. No fill is in flight once the page attached, so
        // both records are only ever resident or absent here. A pinned node's records stay: a
        // restore copy may still be reading the Host slab (it serves the bits the snapshot it was
        // pinned for recorded, and a Disk write may be reading it into its slot), and neither is
        // the sequence's to free. The Disk record goes with the Host one, so the two never
        // disagree about which computation they hold.
        if (result.device_attached && unpinned && node.host == CopyState::Resident) {
            drop_node_host_copy(existing->index);
        }
        if (result.device_attached && unpinned && node.disk == CopyState::Resident) {
            drop_node_disk_copy(existing->index);
            backend_->disk_record_replaced(*existing);
        }
        ++node.pins;
        refresh_node(existing->index);
        return result;
    }
    const std::uint32_t index = emplace_node(parent_index, lookup_hash, block_tokens, extra);
    Node& node                = nodes_[index];
    node.device_id            = device_id;
    set_device(node, CopyState::Resident);
    node.pins = 1;
    refresh_node(index);
    return InsertResult{ref_of_node(index), true, true};
}

std::uint32_t PrefixCacheIndex::emplace_node(std::uint32_t parent, std::uint64_t lookup_hash,
                                             std::span<const TokenId> tokens, std::uint64_t extra) {
    if (free_nodes_.empty()) { invariant("prefix cache node capacity exhausted"); }
    const std::uint32_t index = free_nodes_.back();
    free_nodes_.pop_back();
    Node& node    = nodes_[index];
    node.occupied = true;
    node.parent   = parent;
    node.depth    = parent != kNoId ? nodes_[parent].depth + 1U : 0U;
    node.hash     = lookup_hash;
    node.extra    = extra;
    std::copy(tokens.begin(), tokens.end(), node.tokens.begin());
    node.children.clear();
    node.snapshots.clear();
    node.device_id      = kNoId;
    node.device         = CopyState::Absent;
    node.host_slab      = kNoId;
    node.host           = CopyState::Absent;
    node.disk_slot      = kNoId;
    node.disk           = CopyState::Absent;
    node.pins           = 0;
    node.live_below     = 0;
    node.retained_below = 0;
    node.hold           = kNoHold;
    if (parent != kNoId) {
        nodes_[parent].children.push_back(index);
    } else {
        root_children_.push_back(index);
    }
    children_.emplace(child_key(parent, lookup_hash), index);
    ++node_count_;
    return index;
}

void PrefixCacheIndex::begin_device_fill(NodeRef ref, std::uint32_t device_id) {
    Node& node = require(ref);
    if (node.device != CopyState::Absent || !node_backed(node) || node.pins == 0 ||
        device_id == kNoId) {
        invariant("prefix cache device fill requires a pinned node with a Host or Disk copy");
    }
    set_device(node, CopyState::Filling);
    node.device_id = device_id;
    refresh_node(ref.index);
}

void PrefixCacheIndex::complete_device_fill(NodeRef ref) {
    Node& node = require(ref);
    if (node.device != CopyState::Filling) { invariant("prefix cache device fill not open"); }
    set_device(node, CopyState::Resident);
    refresh_node(ref.index);
}

void PrefixCacheIndex::abort_device_fill(NodeRef ref) {
    Node& node = require(ref);
    if (node.device != CopyState::Filling) { invariant("prefix cache device fill not open"); }
    const std::uint32_t id = node.device_id;
    set_device(node, CopyState::Absent);
    node.device_id = kNoId;
    refresh_node(ref.index);
    backend_->release_device_block(id);
}

std::uint32_t PrefixCacheIndex::device_evictable_blocks() const noexcept {
    return lru_backed_ + lru_unbacked_;
}

std::uint32_t PrefixCacheIndex::device_backed_evictable_blocks() const noexcept {
    return lru_backed_;
}

void PrefixCacheIndex::drop_node_device_copy(std::uint32_t index) {
    Node& node = nodes_[index];
    if (node.device != CopyState::Resident) { invariant("prefix cache drops a non-resident page"); }
    const std::uint32_t id = node.device_id;
    set_device(node, CopyState::Absent);
    node.device_id = kNoId;
    refresh_node(index);
    backend_->release_device_block(id);
}

void PrefixCacheIndex::drop_node_host_copy(std::uint32_t index) {
    Node& node = nodes_[index];
    if (node.host != CopyState::Resident) { invariant("prefix cache drops a non-resident slab"); }
    const std::uint32_t slab = node.host_slab;
    node.host                = CopyState::Absent;
    node.host_slab           = kNoId;
    free_slab(slab);
    refresh_node(index);
}

void PrefixCacheIndex::drop_node_disk_copy(std::uint32_t index) {
    Node& node = nodes_[index];
    if (node.disk != CopyState::Resident) { invariant("prefix cache drops a non-resident slot"); }
    const std::uint32_t slot = node.disk_slot;
    backend_->release_disk_record(std::span<const std::uint32_t>(&slot, 1));
    node.disk      = CopyState::Absent;
    node.disk_slot = kNoId;
    free_disk_slot(slot);
    refresh_node(index);
}

std::uint32_t PrefixCacheIndex::evict_device_blocks(std::uint32_t blocks) {
    return evict_device_entries(blocks, true);
}

std::uint32_t PrefixCacheIndex::evict_backed_device_blocks(std::uint32_t blocks) {
    return evict_device_entries(blocks, false);
}

std::uint32_t PrefixCacheIndex::evict_device_entries(std::uint32_t blocks, bool unbacked) {
    std::uint32_t released = 0;
    while (released < blocks) {
        const std::uint32_t entry = lru_pop_victim(unbacked);
        if (entry == kNoId) { break; }
        if (entry < config_.max_nodes) {
            Node& node = nodes_[entry];
            if (node_backed(node)) {
                drop_node_device_copy(entry);
                ++counters_.device_block_evictions;
                ++released;
            } else {
                // Unbacked: the node loses its only copy together with its (unpinned) subtree.
                std::uint32_t pages = 0;
                std::vector<std::uint32_t> stack{entry};
                while (!stack.empty()) {
                    const std::uint32_t current = stack.back();
                    stack.pop_back();
                    if (nodes_[current].device == CopyState::Resident) { ++pages; }
                    for (const std::uint32_t snapshot : nodes_[current].snapshots) {
                        if (snapshots_[snapshot].tail_device_copy == CopyState::Resident) {
                            ++pages;
                        }
                    }
                    for (const std::uint32_t child : nodes_[current].children) {
                        stack.push_back(child);
                    }
                }
                remove_subtree(entry);
                ++counters_.unbacked_node_losses;
                counters_.device_block_evictions += pages;
                released += pages;
            }
        } else {
            const std::uint32_t index = entry - config_.max_nodes;
            Snapshot& snapshot        = snapshots_[index];
            ++counters_.device_block_evictions;
            ++released;
            if (tail_backed(snapshot)) {
                const std::uint32_t id    = snapshot.tail_device;
                snapshot.tail_device      = kNoId;
                snapshot.tail_device_copy = CopyState::Absent;
                refresh_tail(index);
                backend_->release_device_block(id);
            } else {
                remove_snapshot(index);
            }
        }
    }
    return released;
}

// ---- host residency ---------------------------------------------------------------------------

void PrefixCacheIndex::free_slab(std::uint32_t slab) {
    free_slabs_.push_back(slab);
    std::push_heap(free_slabs_.begin(), free_slabs_.end(), std::greater<>{});
}

bool PrefixCacheIndex::allocate_slabs(std::uint32_t count, std::vector<std::uint32_t>& out,
                                      std::uint32_t protect_snapshot, double claim) {
    out.clear();
    if (count > config_.host_slabs) { return false; }
    while (free_slabs_.size() < count) {
        if (dead_[kHostTier].head != kNoId) {
            const std::uint32_t victim = dead_[kHostTier].head;
            ++counters_.host_dead_reclaims;
            if (nodes_[victim].device == CopyState::Absent && nodes_[victim].disk == CopyState::Absent) {
                // The dead node has no other copy; its subtree is dead and unpinned too.
                remove_subtree(victim);
            } else {
                drop_node_host_copy(victim);
            }
            continue;
        }
        // A copy the Disk also holds goes next, whatever its value: nothing is lost.
        if (evict_host_backed()) { continue; }
        const std::uint32_t victim = pick_victim(true, protect_snapshot);
        if (victim == kNoId) {
            // A held snapshot's slabs serve a queued request sooner than anything new would.
            if (std::any_of(holds_.begin(), holds_.end(), [&](std::uint32_t held) {
                    return held != kNoId && snapshots_[held].host == CopyState::Resident;
                })) {
                ++counters_.held_host_refusals;
            }
            return false;
        }
        Snapshot& chosen = snapshots_[victim];
        // A retained snapshot only yields its slabs to something worth at least as much: GDSF
        // never inserts what it would evict next.
        if (!chosen.superseded && chosen.priority > claim) { return false; }
        const auto drop_host_copy = [&] {
            for (const std::uint32_t slab : chosen.host_slabs) { free_slab(slab); }
            chosen.host_slabs.clear();
            chosen.host = CopyState::Absent;
            refresh_tail(victim);
        };
        // Complete on the Disk, it keeps that copy whatever its state: the Disk tier evicts it in
        // its own order.
        const bool on_disk = chosen.disk == CopyState::Resident;
        if (chosen.superseded) {
            // Only requests diverging before its lineage's newer snapshot could use it: both
            // memory copies go, and GDSF time does not advance.
            if (on_disk) {
                drop_host_copy();
            } else {
                remove_snapshot(victim);
            }
            ++counters_.superseded_evictions;
            ++counters_.host_snapshot_evictions;
            continue;
        }
        inflation_ = std::max(inflation_, chosen.priority);
        if (on_disk || (chosen.device_slot != kNoId &&
                        (chosen.tail_len == 0 || chosen.tail_device_copy == CopyState::Resident))) {
            // Still complete on the Disk or the Device: only its host copy yields its slabs.
            drop_host_copy();
        } else {
            remove_snapshot(victim);
        }
        ++counters_.host_snapshot_evictions;
    }
    for (std::uint32_t taken = 0; taken < count; ++taken) {
        std::pop_heap(free_slabs_.begin(), free_slabs_.end(), std::greater<>{});
        out.push_back(free_slabs_.back());
        free_slabs_.pop_back();
    }
    return true;
}

std::optional<std::uint32_t> PrefixCacheIndex::begin_host_fill(NodeRef ref, double claim) {
    Node& node = require(ref);
    if ((node.device != CopyState::Resident && node.disk != CopyState::Resident) || node.host != CopyState::Absent ||
        node.pins == 0) {
        invariant("prefix cache host fill requires a pinned node with a Device or Disk copy and no Host copy");
    }
    if (!config_.host_blocks) { return std::nullopt; }
    std::vector<std::uint32_t> slab;
    if (!allocate_slabs(1, slab, kNoId, claim)) { return std::nullopt; }
    Node& filled     = nodes_[ref.index];
    filled.host      = CopyState::Filling;
    filled.host_slab = slab.front();
    refresh_node(ref.index);
    return slab.front();
}

void PrefixCacheIndex::complete_host_fill(NodeRef ref) {
    Node& node = require(ref);
    if (node.host != CopyState::Filling) { invariant("prefix cache host fill not open"); }
    node.host = CopyState::Resident;
    refresh_node(ref.index);
}

void PrefixCacheIndex::abort_host_fill(NodeRef ref) {
    Node& node = require(ref);
    if (node.host != CopyState::Filling) { invariant("prefix cache host fill not open"); }
    free_slab(node.host_slab);
    node.host      = CopyState::Absent;
    node.host_slab = kNoId;
    refresh_node(ref.index);
}

bool PrefixCacheIndex::begin_snapshot_host_fill(SnapshotRef ref, std::optional<double> claim) {
    Snapshot& snapshot = require(ref);
    if (snapshot.host != CopyState::Absent || snapshot.pins == 0) {
        invariant("prefix cache snapshot host fill requires a pinned device-only snapshot");
    }
    const std::uint32_t count =
        config_.image_slabs + (config_.host_blocks && snapshot.tail_len != 0 ? 1U : 0U);
    std::vector<std::uint32_t> slabs;
    // The image goes to the Host only if it is worth what it displaces; otherwise it stays
    // Device-only.
    if (!allocate_slabs(count, slabs, ref.index, claim.value_or(snapshot.priority))) { return false; }
    Snapshot& filled  = snapshots_[ref.index];
    filled.host_slabs = std::move(slabs);
    filled.host       = CopyState::Filling;
    return true;
}

void PrefixCacheIndex::complete_snapshot_host_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.host != CopyState::Filling) { invariant("prefix cache snapshot fill not open"); }
    snapshot.host = CopyState::Resident;
    refresh_tail(ref.index);
}

void PrefixCacheIndex::abort_snapshot_host_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.host != CopyState::Filling) { invariant("prefix cache snapshot fill not open"); }
    for (const std::uint32_t slab : snapshot.host_slabs) { free_slab(slab); }
    snapshot.host_slabs.clear();
    snapshot.host = CopyState::Absent;
    refresh_tail(ref.index);
}

void PrefixCacheIndex::begin_tail_device_fill(SnapshotRef ref, std::uint32_t device_id) {
    Snapshot& snapshot = require(ref);
    if (snapshot.tail_len == 0 || snapshot.tail_device_copy != CopyState::Absent ||
        !tail_backed(snapshot) || snapshot.pins == 0 || device_id == kNoId) {
        invariant("prefix cache tail fill requires a pinned host- or disk-backed tail");
    }
    snapshot.tail_device      = device_id;
    snapshot.tail_device_copy = CopyState::Filling;
    refresh_tail(ref.index);
}

void PrefixCacheIndex::complete_tail_device_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.tail_device_copy != CopyState::Filling) {
        invariant("prefix cache tail fill not open");
    }
    snapshot.tail_device_copy = CopyState::Resident;
    refresh_tail(ref.index);
}

void PrefixCacheIndex::abort_tail_device_fill(SnapshotRef ref) {
    Snapshot& snapshot = require(ref);
    if (snapshot.tail_device_copy != CopyState::Filling) {
        invariant("prefix cache tail fill not open");
    }
    const std::uint32_t id    = snapshot.tail_device;
    snapshot.tail_device      = kNoId;
    snapshot.tail_device_copy = CopyState::Absent;
    refresh_tail(ref.index);
    backend_->release_device_block(id);
}

} // namespace infernix::runtime::prefix_cache
