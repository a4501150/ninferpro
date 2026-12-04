#include "runtime/prefix_cache/prefix_index_internal.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::runtime::prefix_cache {

// ---- snapshots ---------------------------------------------------------------------------------

std::optional<std::uint32_t> PrefixCacheIndex::acquire_device_slot(double claim) {
    for (std::uint32_t slot = 0; slot < slot_state_.size(); ++slot) {
        if (slot_state_[slot] == SlotState::Free) {
            set_slot(slot, SlotState::Staging);
            return slot;
        }
    }
    const auto take = [&](std::uint32_t slot) {
        ++counters_.device_slot_evictions;
        set_slot(slot, SlotState::Staging);
        return slot;
    };
    const auto drop_device_copy = [&](std::uint32_t slot) {
        const std::uint32_t owner = slot_owner_[slot];
        backend_->drop_snapshot_device_image(ref_of_snapshot(owner));
        snapshots_[owner].device_slot = kNoId;
        slot_owner_[slot]             = kNoId;
        return take(slot);
    };
    // A superseded owner goes first, backed or not: its lineage resumes from a newer snapshot.
    std::uint32_t superseded = kNoId;
    std::uint32_t unbacked   = kNoId;
    std::uint32_t backed     = kNoId;
    // Owned slots whose (retained) owner has no Host or Disk copy, evictable or not.
    std::uint32_t device_only_slots = 0;
    for (std::uint32_t slot = 0; slot < slot_state_.size(); ++slot) {
        if (slot_state_[slot] != SlotState::Owned) { continue; }
        const Snapshot& owner = snapshots_[slot_owner_[slot]];
        if (!owner.superseded && !image_backed(owner)) { ++device_only_slots; }
        if (owner.pins != 0) { continue; }
        // A held owner without a Host or Disk copy would be lost with its slot.
        if (owner.hold != kNoHold && !image_backed(owner)) { continue; }
        if (owner.superseded) {
            if (superseded == kNoId ||
                owner.superseded_tick < snapshots_[slot_owner_[superseded]].superseded_tick) {
                superseded = slot;
            }
        } else if (!image_backed(owner)) {
            const Snapshot* best = unbacked == kNoId ? nullptr : &snapshots_[slot_owner_[unbacked]];
            if (best == nullptr || owner.priority < best->priority ||
                (owner.priority == best->priority && owner.last_hit_tick < best->last_hit_tick)) {
                unbacked = slot;
            }
        } else if (backed == kNoId ||
                   owner.last_hit_tick < snapshots_[slot_owner_[backed]].last_hit_tick) {
            backed = slot;
        }
    }
    if (superseded != kNoId) {
        if (image_backed(snapshots_[slot_owner_[superseded]])) {
            return drop_device_copy(superseded);
        }
        remove_snapshot(slot_owner_[superseded]);
        return take(superseded);
    }
    // A Device-only owner is lost when its slot is taken, so value decides: the least valuable
    // goes, before any backed owner gives up its Device copy, but only for a new snapshot worth
    // at least as much. Host eviction leaves such owners behind, and without this they hold their
    // slots for good; a short request's snapshots must not push out the one a long conversation
    // resumes from.
    // Device-only owners hold at most D - 1 slots, though: GDSF time advances only on an eviction,
    // so owners worth more than every new claim would otherwise keep all D slots for the rest of
    // the session and no new conversation could publish a snapshot (issue #29). The least
    // valuable evictable owner yields, unless it is the most valuable Device-only owner (the
    // others pinned or held): that one keeps its slot. A single slot keeps value's rule alone.
    bool rotate = false;
    if (unbacked != kNoId && slot_state_.size() >= 2 && device_only_slots == slot_state_.size()) {
        const double candidate = snapshots_[slot_owner_[unbacked]].priority;
        for (std::uint32_t slot = 0; slot < slot_state_.size() && !rotate; ++slot) {
            const Snapshot& owner = snapshots_[slot_owner_[slot]];
            rotate = slot != unbacked && !owner.superseded && !image_backed(owner) &&
                     owner.priority >= candidate;
        }
    }
    if (unbacked != kNoId && (snapshots_[slot_owner_[unbacked]].priority <= claim || rotate)) {
        inflation_ = std::max(inflation_, snapshots_[slot_owner_[unbacked]].priority);
        remove_snapshot(slot_owner_[unbacked]);
        return take(unbacked);
    }
    // A backed owner keeps its Host copy: the least recently hit gives up its Device copy.
    if (backed != kNoId) { return drop_device_copy(backed); }
    if (!slot_state_.empty()) { ++counters_.device_slot_refusals; }
    return std::nullopt;
}

double PrefixCacheIndex::estimate_priority(std::uint32_t base_frontier, std::uint32_t frontier,
                                           bool tail) const noexcept {
    // update_priority for a snapshot that has not been published yet: no hits, and the blocks
    // between its nearest retained snapshot and itself are its own.
    if (frontier <= base_frontier) { return inflation_; }
    const double saved = config_.cost.prefill_seconds(base_frontier, frontier - base_frontier) -
                         config_.cost.restore_seconds(config_.image_bytes);
    const std::uint64_t exclusive_blocks = frontier / kBlockTokens - base_frontier / kBlockTokens;
    const double size =
        static_cast<double>(config_.image_bytes) +
        static_cast<double>(tail ? config_.block_bytes : 0ULL) +
        static_cast<double>(exclusive_blocks) * static_cast<double>(config_.block_bytes);
    return inflation_ + std::max(0.0, saved) / std::max(size, 1.0);
}

void PrefixCacheIndex::release_device_slot(std::uint32_t slot) {
    if (slot >= slot_state_.size() || slot_state_[slot] != SlotState::Staging) {
        invariant("prefix cache releases a device slot it did not stage");
    }
    set_slot(slot, SlotState::Free);
}

PublishResult PrefixCacheIndex::publish_snapshot(NodeRef anchor, std::uint32_t frontier,
                                                 std::span<const TokenId> tail,
                                                 std::optional<std::uint32_t> tail_device_id,
                                                 std::uint32_t device_slot, SnapshotKind kind,
                                                 bool head_residual, bool exact_only) {
    if (device_slot >= slot_state_.size() || slot_state_[device_slot] != SlotState::Staging) {
        invariant("prefix cache snapshot image is not in a staging slot");
    }
    // A Device image's tail lives on the Device until a Host fill backs the whole snapshot.
    if (!tail.empty() && !tail_device_id) {
        throw std::invalid_argument("prefix cache snapshot tail is inconsistent");
    }
    return publish_image(anchor, frontier, tail, tail_device_id, device_slot, {}, {}, kind,
                         head_residual, exact_only);
}

std::optional<HostImageReservation> PrefixCacheIndex::reserve_host_image(bool tail, double claim) {
    // A Host-resident snapshot always has its tail on the Host (snapshot_valid, refresh_tail).
    if (tail && !config_.host_blocks) {
        throw std::invalid_argument("prefix cache Host-born snapshot tail requires Host blocks");
    }
    if (config_.host_slabs == 0) { return std::nullopt; }
    HostImageReservation reservation;
    reservation.tail = tail;
    if (!allocate_slabs(config_.image_slabs + (tail ? 1U : 0U), reservation.slabs, kNoId, claim)) {
        return std::nullopt;
    }
    for (const std::uint32_t slab : reservation.slabs) { slab_reserved_[slab] = true; }
    return reservation;
}

void PrefixCacheIndex::release_host_image(HostImageReservation&& reservation) noexcept {
    for (const std::uint32_t slab : reservation.slabs) {
        // Only slabs still reserved: a reservation already released or published frees nothing.
        if (slab < slab_reserved_.size() && slab_reserved_[slab]) {
            slab_reserved_[slab] = false;
            free_slab(slab);
        }
    }
    reservation.slabs.clear();
    reservation.tail = false;
}

PublishResult PrefixCacheIndex::publish_host_snapshot(NodeRef anchor, std::uint32_t frontier,
                                                      std::span<const TokenId> tail,
                                                      std::optional<std::uint32_t> tail_device_id,
                                                      HostImageReservation&& image,
                                                      SnapshotKind kind, bool head_residual,
                                                      bool exact_only) {
    if (image.tail != !tail.empty()) {
        throw std::invalid_argument(
            "prefix cache Host-born snapshot tail does not match its reservation");
    }
    if (image.slabs.size() != config_.image_slabs + (image.tail ? 1U : 0U) ||
        !std::all_of(image.slabs.begin(), image.slabs.end(), [&](std::uint32_t slab) {
            return slab < slab_reserved_.size() && slab_reserved_[slab];
        })) {
        invariant("prefix cache Host-born snapshot image is not a reservation");
    }
    const PublishResult result =
        publish_image(anchor, frontier, tail, tail_device_id, kNoId, std::move(image.slabs), {},
                      kind, head_residual, exact_only);
    image.slabs.clear();
    image.tail = false;
    return result;
}

std::optional<DiskImageReservation> PrefixCacheIndex::reserve_disk_image(bool tail, double claim) {
    if (config_.disk_slots == 0) { return std::nullopt; }
    DiskImageReservation reservation;
    reservation.tail = tail;
    if (!allocate_disk_slots(config_.image_slabs + (tail ? 1U : 0U), reservation.slots, kNoId,
                             claim)) {
        return std::nullopt;
    }
    for (const std::uint32_t slot : reservation.slots) { disk_reserved_[slot] = true; }
    return reservation;
}

void PrefixCacheIndex::release_disk_image(DiskImageReservation&& reservation) noexcept {
    for (const std::uint32_t slot : reservation.slots) {
        if (slot < disk_reserved_.size() && disk_reserved_[slot]) {
            disk_reserved_[slot] = false;
            free_disk_slot(slot);
        }
    }
    reservation.slots.clear();
    reservation.tail = false;
}

PublishResult PrefixCacheIndex::publish_disk_snapshot(NodeRef anchor, std::uint32_t frontier,
                                                      std::span<const TokenId> tail,
                                                      std::optional<std::uint32_t> tail_device_id,
                                                      DiskImageReservation&& image,
                                                      SnapshotKind kind, bool head_residual,
                                                      bool exact_only) {
    if (image.tail != !tail.empty()) {
        throw std::invalid_argument(
            "prefix cache Disk-born snapshot tail does not match its reservation");
    }
    if (image.slots.size() != config_.image_slabs + (image.tail ? 1U : 0U) ||
        !std::all_of(image.slots.begin(), image.slots.end(), [&](std::uint32_t slot) {
            return slot < disk_reserved_.size() && disk_reserved_[slot];
        })) {
        invariant("prefix cache Disk-born snapshot image is not a reservation");
    }
    const PublishResult result = publish_image(anchor, frontier, tail, tail_device_id, kNoId, {},
                                               std::move(image.slots), kind, head_residual,
                                               exact_only);
    image.slots.clear();
    image.tail = false;
    return result;
}

PublishResult PrefixCacheIndex::publish_image(NodeRef anchor, std::uint32_t frontier,
                                              std::span<const TokenId> tail,
                                              std::optional<std::uint32_t> tail_device_id,
                                              std::uint32_t device_slot,
                                              std::vector<std::uint32_t>&& host_slabs,
                                              std::vector<std::uint32_t>&& disk_slots,
                                              SnapshotKind kind, bool head_residual,
                                              bool exact_only) {
    if (tail.size() >= kBlockTokens || (tail.empty() && tail_device_id) ||
        (tail_device_id && *tail_device_id == kNoId) || (exact_only && !head_residual)) {
        throw std::invalid_argument("prefix cache snapshot tail is inconsistent");
    }
    const std::uint32_t anchor_index = anchor.valid() ? anchor.index : kNoId;
    const std::uint32_t base = anchor.valid() ? (require(anchor).depth + 1U) * kBlockTokens : 0U;
    if (frontier == 0 || frontier != base + static_cast<std::uint32_t>(tail.size())) {
        throw std::invalid_argument("prefix cache snapshot frontier does not match its anchor");
    }
    // Validated: the reserved slabs and slots now belong to this publication.
    for (const std::uint32_t slab : host_slabs) { slab_reserved_[slab] = false; }
    for (const std::uint32_t slot : disk_slots) { disk_reserved_[slot] = false; }
    const auto release_image = [&] {
        if (device_slot != kNoId) { set_slot(device_slot, SlotState::Free); }
        for (const std::uint32_t slab : host_slabs) { free_slab(slab); }
        host_slabs.clear();
        for (const std::uint32_t slot : disk_slots) { free_disk_slot(slot); }
        disk_slots.clear();
        if (tail_device_id) { backend_->release_device_block(*tail_device_id); }
    };
    std::vector<std::uint32_t>& anchored =
        anchor.valid() ? nodes_[anchor_index].snapshots : root_snapshots_;
    for (const std::uint32_t existing : anchored) {
        const Snapshot& snapshot = snapshots_[existing];
        if (snapshot.tail_len == tail.size() &&
            std::equal(tail.begin(), tail.end(), snapshot.tail.begin())) {
            release_image();
            return PublishResult{ref_of_snapshot(existing), false};
        }
    }
    if (free_snapshots_.empty()) {
        // Make room by evicting a superseded snapshot, otherwise the GDSF minimum.
        const std::uint32_t victim = pick_victim(false, kNoId);
        if (victim == kNoId) {
            release_image();
            return PublishResult{};
        }
        if (snapshots_[victim].superseded) {
            ++counters_.superseded_evictions;
        } else {
            inflation_ = std::max(inflation_, snapshots_[victim].priority);
        }
        remove_snapshot(victim);
        ++counters_.host_snapshot_evictions;
    }
    const std::uint32_t index =
        emplace_snapshot(anchor_index, frontier, tail, kind, 0, head_residual, exact_only);
    Snapshot& snapshot        = snapshots_[index];
    snapshot.tail_device      = tail_device_id.value_or(kNoId);
    snapshot.tail_device_copy = tail_device_id ? CopyState::Resident : CopyState::Absent;
    snapshot.device_slot      = device_slot;
    snapshot.host             = host_slabs.empty() ? CopyState::Absent : CopyState::Resident;
    snapshot.host_slabs       = std::move(host_slabs);
    snapshot.disk             = disk_slots.empty() ? CopyState::Absent : CopyState::Resident;
    snapshot.disk_slots       = std::move(disk_slots);
    if (device_slot != kNoId) {
        set_slot(device_slot, SlotState::Owned);
        slot_owner_[device_slot] = index;
    }
    refresh_tail(index);
    return PublishResult{ref_of_snapshot(index), true};
}

std::uint32_t PrefixCacheIndex::emplace_snapshot(std::uint32_t anchor, std::uint32_t frontier,
                                                 std::span<const TokenId> tail, SnapshotKind kind,
                                                 std::uint32_t hits, bool head_residual,
                                                 bool exact_only) {
    const std::uint32_t index = free_snapshots_.back();
    free_snapshots_.pop_back();
    Snapshot& snapshot = snapshots_[index];
    snapshot.occupied  = true;
    snapshot.anchor    = anchor;
    snapshot.frontier  = frontier;
    snapshot.tail_len  = static_cast<std::uint32_t>(tail.size());
    std::copy(tail.begin(), tail.end(), snapshot.tail.begin());
    snapshot.tail_device      = kNoId;
    snapshot.tail_device_copy = CopyState::Absent;
    snapshot.device_slot      = kNoId;
    snapshot.host_slabs.clear();
    snapshot.host = CopyState::Absent;
    snapshot.disk_slots.clear();
    snapshot.disk            = CopyState::Absent;
    snapshot.pins            = 0;
    snapshot.kind            = kind;
    snapshot.head_residual   = head_residual;
    snapshot.exact_only      = exact_only;
    snapshot.hits            = hits;
    snapshot.last_hit_tick   = ++tick_;
    snapshot.priority_base   = inflation_;
    snapshot.superseded      = false;
    snapshot.superseded_tick = 0;
    snapshot.hold            = kNoHold;
    ++snapshot_epoch_;
    (anchor != kNoId ? nodes_[anchor].snapshots : root_snapshots_).push_back(index);
    ++snapshot_count_;
    if (anchor != kNoId) {
        adjust_live(anchor, +1);
        adjust_retained(anchor, +1);
    }
    link_snapshot(index);
    std::vector<std::uint32_t> dependents;
    collect_retained_dependents(index, dependents);
    revalue_around(index, dependents);
    return index;
}

void PrefixCacheIndex::update_priority(std::uint32_t index) {
    // GDSF value of keeping this snapshot, given that superseded snapshots go first: without it,
    // a request continuing its lineage resumes from the nearest retained snapshot above it and
    // prefills the rest, and evicting it frees its image, its tail and the blocks no other
    // retained snapshot keeps.
    Snapshot& snapshot                    = snapshots_[index];
    const std::uint32_t ancestor          = retained_ancestor(index);
    const std::uint32_t ancestor_frontier = ancestor == kNoId ? 0U : snapshots_[ancestor].frontier;
    const std::uint32_t own               = snapshot.superseded ? 0U : 1U;
    std::uint64_t exclusive_blocks        = 0;
    for (std::uint32_t current = snapshot.anchor;
         current != kNoId && nodes_[current].retained_below <= own;
         current = nodes_[current].parent) {
        ++exclusive_blocks;
    }
    const double saved =
        config_.cost.prefill_seconds(ancestor_frontier, snapshot.frontier - ancestor_frontier) -
        config_.cost.restore_seconds(config_.image_bytes);
    const double cost = std::max(0.0, saved);
    const double size =
        static_cast<double>(config_.image_bytes) +
        static_cast<double>(snapshot.tail_len != 0 ? config_.block_bytes : 0ULL) +
        static_cast<double>(exclusive_blocks) * static_cast<double>(config_.block_bytes);
    const double frequency = 1.0 + static_cast<double>(snapshot.hits);
    snapshot.priority      = snapshot.priority_base + frequency * cost / std::max(size, 1.0);
}

// ---- snapshot ancestry -------------------------------------------------------------------------

bool PrefixCacheIndex::on_path(const Snapshot& above, const Snapshot& below) const noexcept {
    if (above.frontier >= below.frontier) { return false; }
    const std::uint32_t above_blocks = above.anchor == kNoId ? 0U : nodes_[above.anchor].depth + 1U;
    const std::uint32_t below_blocks = below.anchor == kNoId ? 0U : nodes_[below.anchor].depth + 1U;
    if (above_blocks > below_blocks) { return false; }
    // `tail_block` is the node of `below`'s path holding `above`'s tail tokens (absent when both
    // share an anchor); the node above it must be `above`'s anchor.
    std::uint32_t tail_block = kNoId;
    std::uint32_t current    = below.anchor;
    while (current != kNoId && nodes_[current].depth >= above_blocks) {
        tail_block = current;
        current    = nodes_[current].parent;
    }
    if (current != above.anchor) { return false; }
    const auto tail = above.tail.begin();
    if (tail_block == kNoId) { return std::equal(tail, tail + above.tail_len, below.tail.begin()); }
    return std::equal(tail, tail + above.tail_len, nodes_[tail_block].tokens.begin());
}

std::uint32_t PrefixCacheIndex::find_ancestor(std::uint32_t index) const noexcept {
    // Walk up the anchor path; the first node anchoring a snapshot on this path holds the nearest.
    const Snapshot& snapshot = snapshots_[index];
    std::uint32_t best       = kNoId;
    std::uint32_t previous   = kNoId;
    std::uint32_t current    = snapshot.anchor;
    for (;;) {
        const std::vector<std::uint32_t>& anchored =
            current != kNoId ? nodes_[current].snapshots : root_snapshots_;
        // Tokens right after this node on the path: the snapshot's own tail at its anchor.
        const TokenId* next =
            previous == kNoId ? snapshot.tail.data() : nodes_[previous].tokens.data();
        for (const std::uint32_t other : anchored) {
            const Snapshot& candidate = snapshots_[other];
            if (other == index || candidate.frontier >= snapshot.frontier ||
                !std::equal(candidate.tail.begin(), candidate.tail.begin() + candidate.tail_len,
                            next)) {
                continue;
            }
            if (best == kNoId || candidate.frontier > snapshots_[best].frontier) { best = other; }
        }
        if (best != kNoId || current == kNoId) { return best; }
        previous = current;
        current  = nodes_[current].parent;
    }
}

std::vector<std::uint32_t>& PrefixCacheIndex::dependents_of(std::uint32_t snapshot) noexcept {
    return snapshot == kNoId ? top_snapshots_ : snapshots_[snapshot].dependents;
}

void PrefixCacheIndex::link_snapshot(std::uint32_t index) {
    Snapshot& snapshot = snapshots_[index];
    snapshot.ancestor  = find_ancestor(index);
    snapshot.dependents.clear();
    // Snapshots below the new one had its ancestor as their nearest; they now hang from it.
    std::vector<std::uint32_t>& siblings = dependents_of(snapshot.ancestor);
    for (std::size_t i = 0; i < siblings.size();) {
        const std::uint32_t other = siblings[i];
        if (on_path(snapshot, snapshots_[other])) {
            snapshots_[other].ancestor = index;
            snapshot.dependents.push_back(other);
            siblings[i] = siblings.back();
            siblings.pop_back();
        } else {
            ++i;
        }
    }
    siblings.push_back(index);
}

void PrefixCacheIndex::unlink_snapshot(std::uint32_t index) {
    Snapshot& snapshot                   = snapshots_[index];
    std::vector<std::uint32_t>& siblings = dependents_of(snapshot.ancestor);
    siblings.erase(std::find(siblings.begin(), siblings.end(), index));
    for (const std::uint32_t other : snapshot.dependents) {
        snapshots_[other].ancestor = snapshot.ancestor;
        siblings.push_back(other);
    }
    snapshot.dependents.clear();
    snapshot.ancestor = kNoId;
}

std::uint32_t PrefixCacheIndex::retained_ancestor(std::uint32_t index) const noexcept {
    std::uint32_t current = snapshots_[index].ancestor;
    while (current != kNoId && (snapshots_[current].superseded || snapshots_[current].exact_only)) {
        current = snapshots_[current].ancestor;
    }
    return current;
}

void PrefixCacheIndex::collect_retained_dependents(std::uint32_t index,
                                                   std::vector<std::uint32_t>& out) const {
    if (snapshots_[index].exact_only) { return; }
    std::vector<std::uint32_t> stack(snapshots_[index].dependents);
    while (!stack.empty()) {
        const std::uint32_t current = stack.back();
        stack.pop_back();
        const Snapshot& snapshot = snapshots_[current];
        if (snapshot.superseded) {
            stack.insert(stack.end(), snapshot.dependents.begin(), snapshot.dependents.end());
        } else if (snapshot.exact_only) {
            out.push_back(current);
            stack.insert(stack.end(), snapshot.dependents.begin(), snapshot.dependents.end());
        } else {
            out.push_back(current);
        }
    }
}

void PrefixCacheIndex::adjust_retained(std::uint32_t anchor, int delta) {
    for (std::uint32_t current = anchor; current != kNoId; current = nodes_[current].parent) {
        Node& node = nodes_[current];
        if (delta < 0 && node.retained_below == 0) {
            invariant("prefix cache retained snapshot count underflow");
        }
        node.retained_below = delta < 0 ? node.retained_below - 1U : node.retained_below + 1U;
    }
}

void PrefixCacheIndex::revalue_around(std::uint32_t index,
                                      std::span<const std::uint32_t> dependents) {
    update_priority(index);
    for (const std::uint32_t other : dependents) { update_priority(other); }
    const std::uint32_t ancestor = retained_ancestor(index);
    if (ancestor != kNoId) { update_priority(ancestor); }
}

std::uint32_t PrefixCacheIndex::pick_victim(bool host_resident, std::uint32_t protect) const {
    std::uint32_t superseded = kNoId;
    std::uint32_t retained   = kNoId;
    for (std::uint32_t i = 0; i < snapshots_.size(); ++i) {
        const Snapshot& snapshot = snapshots_[i];
        if (!snapshot.occupied || i == protect || snapshot.pins != 0 || snapshot.hold != kNoHold ||
            (host_resident ? snapshot.host != CopyState::Resident
                           : snapshot.host == CopyState::Filling)) {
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

void PrefixCacheIndex::remove_snapshot(std::uint32_t index) {
    Snapshot& snapshot = snapshots_[index];
    if (!snapshot.occupied) { invariant("prefix cache removes a free snapshot"); }
    if (snapshot.pins != 0) { invariant("prefix cache removes a pinned snapshot"); }
    // Snapshots valued against this one are revalued once it is gone.
    std::vector<std::uint32_t> dependents;
    std::uint32_t retained_above = kNoId;
    if (!snapshot.superseded) {
        collect_retained_dependents(index, dependents);
        retained_above = retained_ancestor(index);
        adjust_retained(snapshot.anchor, -1);
    }
    unlink_snapshot(index);
    snapshot.superseded      = false;
    snapshot.superseded_tick = 0;
    ++snapshot_epoch_;
    const bool held = snapshot.hold != kNoHold;
    if (held) {
        // Every unheld victim was gone: the queued request resumes from an earlier source.
        holds_[snapshot.hold] = kNoId;
        snapshot.hold         = kNoHold;
        ++counters_.held_snapshot_losses;
    }
    backend_->release_snapshot(ref_of_snapshot(index));
    std::vector<std::uint32_t>& anchored =
        snapshot.anchor != kNoId ? nodes_[snapshot.anchor].snapshots : root_snapshots_;
    anchored.erase(std::find(anchored.begin(), anchored.end(), index));
    if (snapshot.device_slot != kNoId) {
        set_slot(snapshot.device_slot, SlotState::Free);
        slot_owner_[snapshot.device_slot] = kNoId;
        snapshot.device_slot              = kNoId;
    }
    for (const std::uint32_t slab : snapshot.host_slabs) { free_slab(slab); }
    snapshot.host_slabs.clear();
    snapshot.host = CopyState::Absent;
    if (snapshot.disk == CopyState::Filling) { invariant("prefix cache removes a snapshot being written"); }
    if (snapshot.disk == CopyState::Resident) { backend_->release_disk_record(snapshot.disk_slots); }
    for (const std::uint32_t slot : snapshot.disk_slots) { free_disk_slot(slot); }
    snapshot.disk_slots.clear();
    snapshot.disk                   = CopyState::Absent;
    snapshot.head_residual          = false;
    snapshot.exact_only             = false;
    const std::uint32_t tail_device = snapshot.tail_device;
    const bool release_tail         = snapshot.tail_device_copy == CopyState::Resident;
    snapshot.tail_device            = kNoId;
    snapshot.tail_device_copy       = CopyState::Absent;
    snapshot.occupied               = false;
    lru_remove(config_.max_nodes + index);
    host_lru_remove(config_.max_nodes + index);
    const std::uint32_t anchor = snapshot.anchor;
    snapshot.anchor            = kNoId;
    ++snapshot.generation;
    free_snapshots_.push_back(index);
    --snapshot_count_;
    if (anchor != kNoId) { adjust_live(anchor, -1); }
    if (release_tail) { backend_->release_device_block(tail_device); }
    for (const std::uint32_t other : dependents) { update_priority(other); }
    if (retained_above != kNoId) { update_priority(retained_above); }
    if (held) { refresh_holds(); }
}

void PrefixCacheIndex::release_node_storage(std::uint32_t index) {
    Node& node = nodes_[index];
    if (node.pins != 0 || node.device == CopyState::Filling || node.host == CopyState::Filling ||
        node.disk == CopyState::Filling) {
        invariant("prefix cache removes a pinned or transferring node");
    }
    if (node.host == CopyState::Resident) { free_slab(node.host_slab); }
    node.host      = CopyState::Absent;
    node.host_slab = kNoId;
    if (node.disk == CopyState::Resident) {
        backend_->release_disk_record(std::span<const std::uint32_t>(&node.disk_slot, 1));
        free_disk_slot(node.disk_slot);
    }
    node.disk      = CopyState::Absent;
    node.disk_slot = kNoId;
    lru_remove(index);
    host_lru_remove(index);
    dead_remove(index, kHostTier);
    dead_remove(index, kDiskTier);
    const bool release_device = node.device == CopyState::Resident;
    const std::uint32_t id    = node.device_id;
    set_device(node, CopyState::Absent);
    node.device_id = kNoId;
    if (release_device) { backend_->release_device_block(id); }
}

void PrefixCacheIndex::remove_subtree(std::uint32_t root) {
    std::vector<std::uint32_t> order{root};
    for (std::size_t i = 0; i < order.size(); ++i) {
        for (const std::uint32_t child : nodes_[order[i]].children) { order.push_back(child); }
    }
    for (const std::uint32_t index : order) {
        while (!nodes_[index].snapshots.empty()) {
            remove_snapshot(nodes_[index].snapshots.back());
        }
    }
    // Detach the subtree root from its parent; descendants disappear with it.
    Node& top = nodes_[root];
    std::vector<std::uint32_t>& siblings =
        top.parent != kNoId ? nodes_[top.parent].children : root_children_;
    siblings.erase(std::find(siblings.begin(), siblings.end(), root));
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const std::uint32_t index = *it;
        Node& node                = nodes_[index];
        release_node_storage(index);
        const auto [begin, end] = children_.equal_range(child_key(node.parent, node.hash));
        for (auto entry = begin; entry != end; ++entry) {
            if (entry->second == index) {
                children_.erase(entry);
                break;
            }
        }
        node.children.clear();
        node.occupied       = false;
        node.parent         = kNoId;
        node.live_below     = 0;
        node.retained_below = 0;
        node.hold           = kNoHold;
        ++node.generation;
        free_nodes_.push_back(index);
        --node_count_;
    }
}

} // namespace infernix::runtime::prefix_cache
