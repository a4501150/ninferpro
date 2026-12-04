#include "runtime/prefix_cache/prefix_index_internal.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::runtime::prefix_cache {

PrefixCacheIndex::PrefixCacheIndex(const PrefixIndexConfig& config, PrefixIndexBackend& backend)
    : config_(config), backend_(&backend) {
    if (config.max_nodes == 0 || config.max_snapshots == 0) {
        throw std::invalid_argument("prefix cache index requires node and snapshot capacity");
    }
    if (config.max_nodes > kNoId / 2 || config.max_snapshots > kNoId / 2) {
        throw std::invalid_argument("prefix cache index capacity is not representable");
    }
    if (config.host_slabs != 0 && config.image_slabs == 0) {
        throw std::invalid_argument("prefix cache host tier requires a positive image slab count");
    }
    nodes_.resize(config.max_nodes);
    free_nodes_.resize(config.max_nodes);
    for (std::uint32_t i = 0; i < config.max_nodes; ++i) {
        free_nodes_[i] = config.max_nodes - 1U - i;
    }
    snapshots_.resize(config.max_snapshots);
    free_snapshots_.resize(config.max_snapshots);
    for (std::uint32_t i = 0; i < config.max_snapshots; ++i) {
        free_snapshots_[i] = config.max_snapshots - 1U - i;
    }
    lru_links_.resize(static_cast<std::size_t>(config.max_nodes) + config.max_snapshots);
    host_lru_links_.resize(lru_links_.size());
    host_lru_slabs_.assign(lru_links_.size(), 0);
    // A min-heap: allocation always takes the lowest free slab, so a batch of single-slab
    // allocations comes out ascending and mostly consecutive and its copies coalesce into runs.
    free_slabs_.resize(config.host_slabs);
    for (std::uint32_t i = 0; i < config.host_slabs; ++i) { free_slabs_[i] = i; }
    slab_reserved_.assign(config.host_slabs, false);
    free_disk_slots_.resize(config.disk_slots);
    for (std::uint32_t i = 0; i < config.disk_slots; ++i) { free_disk_slots_[i] = i; }
    disk_reserved_.assign(config.disk_slots, false);
    slot_state_.assign(config.device_snapshot_slots, SlotState::Free);
    free_slots_ = config.device_snapshot_slots;
    slot_owner_.assign(config.device_snapshot_slots, kNoId);
    children_.reserve(config.max_nodes);
}

void PrefixCacheIndex::set_cost(const CacheCostModel& cost) {
    config_.cost = cost;
    for (std::uint32_t index = 0; index < snapshots_.size(); ++index) {
        if (snapshots_[index].occupied) { update_priority(index); }
    }
}

// ---- handles -----------------------------------------------------------------------------------

bool PrefixCacheIndex::valid(NodeRef node) const noexcept {
    return node.index < nodes_.size() && nodes_[node.index].occupied &&
           nodes_[node.index].generation == node.generation;
}

bool PrefixCacheIndex::valid(SnapshotRef snapshot) const noexcept {
    return snapshot.index < snapshots_.size() && snapshots_[snapshot.index].occupied &&
           snapshots_[snapshot.index].generation == snapshot.generation;
}

PrefixCacheIndex::Node& PrefixCacheIndex::require(NodeRef node) {
    if (!valid(node)) { invariant("stale prefix cache node reference"); }
    return nodes_[node.index];
}

const PrefixCacheIndex::Node& PrefixCacheIndex::require(NodeRef node) const {
    if (!valid(node)) { invariant("stale prefix cache node reference"); }
    return nodes_[node.index];
}

PrefixCacheIndex::Snapshot& PrefixCacheIndex::require(SnapshotRef snapshot) {
    if (!valid(snapshot)) { invariant("stale prefix cache snapshot reference"); }
    return snapshots_[snapshot.index];
}

const PrefixCacheIndex::Snapshot& PrefixCacheIndex::require(SnapshotRef snapshot) const {
    if (!valid(snapshot)) { invariant("stale prefix cache snapshot reference"); }
    return snapshots_[snapshot.index];
}

NodeRef PrefixCacheIndex::ref_of_node(std::uint32_t index) const noexcept {
    if (index == kNoId) { return {}; }
    return NodeRef{index, nodes_[index].generation};
}

SnapshotRef PrefixCacheIndex::ref_of_snapshot(std::uint32_t index) const noexcept {
    return SnapshotRef{index, snapshots_[index].generation};
}

std::uint64_t PrefixCacheIndex::child_key(std::uint32_t parent,
                                          std::uint64_t lookup_hash) noexcept {
    return lookup_hash ^ ((static_cast<std::uint64_t>(parent) + 1ULL) * 0x9e3779b97f4a7c15ULL);
}

// ---- lookup ------------------------------------------------------------------------------------

std::optional<NodeRef> PrefixCacheIndex::find_child(NodeRef parent, std::uint64_t lookup_hash,
                                                    std::span<const TokenId> block_tokens,
                                                    std::uint64_t extra) const {
    if (block_tokens.size() != kBlockTokens) {
        throw std::invalid_argument("prefix cache block must contain 64 tokens");
    }
    const std::uint32_t parent_index = parent.valid() ? parent.index : kNoId;
    if (parent.valid()) { (void)require(parent); }
    const auto [begin, end] = children_.equal_range(child_key(parent_index, lookup_hash));
    for (auto it = begin; it != end; ++it) {
        const Node& node = nodes_[it->second];
        if (node.parent == parent_index && node.hash == lookup_hash && node.extra == extra &&
            std::equal(block_tokens.begin(), block_tokens.end(), node.tokens.begin())) {
            return ref_of_node(it->second);
        }
    }
    return std::nullopt;
}

bool PrefixCacheIndex::node_backed(const Node& node) const noexcept {
    return node.host == CopyState::Resident || node.disk == CopyState::Resident;
}

bool PrefixCacheIndex::image_backed(const Snapshot& snapshot) const noexcept {
    return snapshot.host == CopyState::Resident || snapshot.disk == CopyState::Resident;
}

bool PrefixCacheIndex::tail_backed(const Snapshot& snapshot) const noexcept {
    // A Disk record always carries the tail; a Host one only with Host blocks.
    return (config_.host_blocks && snapshot.host == CopyState::Resident) ||
           snapshot.disk == CopyState::Resident;
}

bool PrefixCacheIndex::snapshot_valid(const Snapshot& snapshot) const noexcept {
    const bool image = snapshot.device_slot != kNoId || image_backed(snapshot);
    const bool tail  = snapshot.tail_len == 0 || snapshot.tail_device_copy == CopyState::Resident ||
                       tail_backed(snapshot);
    return image && tail;
}

bool PrefixCacheIndex::tail_matches(const Snapshot& snapshot,
                                    std::span<const TokenId> prompt) const noexcept {
    const std::uint32_t begin = snapshot.frontier - snapshot.tail_len;
    if (prompt.size() < snapshot.frontier) { return false; }
    return std::equal(snapshot.tail.begin(), snapshot.tail.begin() + snapshot.tail_len,
                      prompt.begin() + begin);
}

MatchResult PrefixCacheIndex::match(std::span<const TokenId> tokens,
                                    std::span<const std::uint64_t> block_hashes,
                                    std::span<const std::uint64_t> block_extras,
                                    std::uint32_t prompt_tokens,
                                    bool allow_exact_only_prefix) const {
    if (tokens.size() < prompt_tokens) {
        throw std::invalid_argument("prefix cache match prompt exceeds its tokens");
    }
    MatchResult result;
    if (prompt_tokens < 2) { return result; }
    // A block-aligned prompt's own end anchors on its last full block's node: walking only
    // (prompt_tokens - 1)'s blocks never reaches it, and its prompt-end snapshot is never considered.
    const std::uint32_t max_blocks = prompt_tokens / kBlockTokens;

    std::vector<std::uint32_t> host_only;
    std::vector<std::uint32_t> disk_only;
    std::vector<std::uint32_t> filling;
    NodeRef parent;
    for (std::uint32_t block = 0; block < max_blocks && block < block_hashes.size(); ++block) {
        const std::uint64_t extra = block_extras.empty() ? 0ULL : block_extras[block];
        const auto child          = find_child(
            parent, block_hashes[block],
            tokens.subspan(static_cast<std::size_t>(block) * kBlockTokens, kBlockTokens), extra);
        if (!child) { break; }
        const Node& node                    = nodes_[child->index];
        const std::uint32_t prior_host_only = host_only.empty() ? 0U : host_only.back();
        const std::uint32_t prior_disk_only = disk_only.empty() ? 0U : disk_only.back();
        const std::uint32_t prior_filling   = filling.empty() ? 0U : filling.back();
        const bool absent                   = node.device == CopyState::Absent;
        host_only.push_back(prior_host_only + (absent ? 1U : 0U));
        disk_only.push_back(prior_disk_only + (absent && node.host != CopyState::Resident ? 1U : 0U));
        filling.push_back(prior_filling + (node.device == CopyState::Filling ? 1U : 0U));
        result.path.push_back(*child);
        parent = *child;
    }

    auto consider = [&](std::uint32_t snapshot_index, std::uint32_t path_blocks) {
        const Snapshot& snapshot = snapshots_[snapshot_index];
        // A snapshot at the prompt's own length serves only the zero-token resume; one without
        // its head residual (a tap never sits at a prompt end, but a restored file is checked)
        // stays unexposed.
        if (snapshot.frontier > prompt_tokens ||
            (snapshot.frontier == prompt_tokens && !snapshot.head_residual) ||
            (snapshot.exact_only && !allow_exact_only_prefix && snapshot.frontier < prompt_tokens) ||
            !snapshot_valid(snapshot) || !tail_matches(snapshot, tokens)) {
            return;
        }
        MatchCandidate candidate;
        candidate.snapshot         = ref_of_snapshot(snapshot_index);
        candidate.frontier         = snapshot.frontier;
        candidate.path_blocks      = path_blocks;
        candidate.host_only_blocks = path_blocks == 0 ? 0U : host_only[path_blocks - 1U];
        candidate.disk_only_blocks = path_blocks == 0 ? 0U : disk_only[path_blocks - 1U];
        candidate.filling_blocks   = path_blocks == 0 ? 0U : filling[path_blocks - 1U];
        candidate.tail             = snapshot.tail_len != 0;
        candidate.tail_on_device   = snapshot.tail_device_copy == CopyState::Resident;
        candidate.image_on_device  = snapshot.device_slot != kNoId;
        candidate.image_on_disk_only =
            !candidate.image_on_device && snapshot.host != CopyState::Resident;
        candidate.tail_on_disk_only = candidate.tail && !candidate.tail_on_device &&
                                      !(config_.host_blocks && snapshot.host == CopyState::Resident);
        candidate.head_residual = snapshot.head_residual;
        candidate.exact_only    = snapshot.exact_only;
        const std::uint32_t host_blocks = candidate.host_only_blocks - candidate.disk_only_blocks;
        candidate.restore_bytes =
            static_cast<std::uint64_t>(host_blocks) * config_.block_bytes +
            (candidate.image_on_device || candidate.image_on_disk_only ? 0ULL : config_.image_bytes) +
            (candidate.tail && !candidate.tail_on_device && !candidate.tail_on_disk_only
                 ? config_.block_bytes
                 : 0ULL);
        candidate.disk_bytes =
            static_cast<std::uint64_t>(candidate.disk_only_blocks) * config_.block_bytes +
            (candidate.image_on_disk_only ? config_.image_bytes : 0ULL) +
            (candidate.tail_on_disk_only ? config_.block_bytes : 0ULL);
        result.candidates.push_back(candidate);
    };
    for (const std::uint32_t snapshot : root_snapshots_) { consider(snapshot, 0); }
    for (std::size_t depth = 0; depth < result.path.size(); ++depth) {
        for (const std::uint32_t snapshot : nodes_[result.path[depth].index].snapshots) {
            consider(snapshot, static_cast<std::uint32_t>(depth + 1));
        }
    }
    std::stable_sort(result.candidates.begin(), result.candidates.end(),
                     [](const MatchCandidate& left, const MatchCandidate& right) {
                         return left.frontier > right.frontier;
                     });
    return result;
}

AdmissionChoice PrefixCacheIndex::choose(const MatchResult& match,
                                         std::uint32_t prompt_tokens) const {
    AdmissionChoice best;
    best.predicted_seconds     = config_.cost.prefill_seconds(0, prompt_tokens);
    std::uint64_t best_restore = 0;
    for (std::size_t i = 0; i < match.candidates.size(); ++i) {
        const MatchCandidate& candidate = match.candidates[i];
        const double seconds =
            config_.cost.restore_seconds(candidate.restore_bytes) +
            config_.cost.disk_seconds(candidate.disk_bytes) +
            config_.cost.prefill_seconds(candidate.frontier, prompt_tokens - candidate.frontier);
        const std::uint64_t moved = candidate.restore_bytes + candidate.disk_bytes;
        const bool better         = seconds < best.predicted_seconds ||
                            (seconds == best.predicted_seconds && best.candidate &&
                             moved < best_restore);
        if (better) {
            best.candidate         = i;
            best.predicted_seconds = seconds;
            best_restore           = moved;
        }
    }
    return best;
}

void PrefixCacheIndex::note_hit(SnapshotRef snapshot) {
    Snapshot& entry = require(snapshot);
    ++entry.hits;
    ++counters_.snapshot_hits;
    entry.last_hit_tick = ++tick_;
    entry.priority_base = inflation_;
    if (!entry.superseded) {
        update_priority(snapshot.index);
        return;
    }
    // Resumed from again (a retry, or a second branch): retained until this lineage moves on.
    entry.superseded      = false;
    entry.superseded_tick = 0;
    adjust_retained(entry.anchor, +1);
    std::vector<std::uint32_t> dependents;
    collect_retained_dependents(snapshot.index, dependents);
    revalue_around(snapshot.index, dependents);
}

bool PrefixCacheIndex::shared_below(const Snapshot& snapshot) const noexcept {
    // The blocks right after the snapshot: children of its anchor whose tokens begin with its
    // tail. Two of them, or a branch further down the one chain they start, mean another
    // conversation has continued from this prefix differently.
    const std::vector<std::uint32_t>& first =
        snapshot.anchor == kNoId ? root_children_ : nodes_[snapshot.anchor].children;
    std::uint32_t chain = kNoId;
    for (const std::uint32_t child : first) {
        const auto tail = snapshot.tail.begin();
        if (!std::equal(tail, tail + snapshot.tail_len, nodes_[child].tokens.begin())) { continue; }
        if (chain != kNoId) { return true; }
        chain = child;
    }
    while (chain != kNoId) {
        const std::vector<std::uint32_t>& children = nodes_[chain].children;
        if (children.size() > 1) { return true; }
        chain = children.empty() ? kNoId : children.front();
    }
    return false;
}

// ---- queue holds -------------------------------------------------------------------------------

void PrefixCacheIndex::set_queue_holds(std::span<const SnapshotRef> holds) {
    std::vector<std::uint32_t> previous;
    previous.swap(holds_);
    for (const std::uint32_t index : previous) {
        if (index == kNoId) { continue; }
        snapshots_[index].hold = kNoHold;
        refresh_tail(index);
    }
    for (const SnapshotRef ref : holds) {
        if (holds_.size() == kMaxQueueHolds) { break; }
        if (!valid(ref) || snapshots_[ref.index].hold != kNoHold) { continue; }
        snapshots_[ref.index].hold = static_cast<std::uint8_t>(holds_.size());
        holds_.push_back(ref.index);
        refresh_tail(ref.index);
    }
    refresh_holds();
}

void PrefixCacheIndex::refresh_holds() {
    std::vector<std::uint32_t> previous;
    previous.swap(held_nodes_);
    for (const std::uint32_t index : previous) { nodes_[index].hold = kNoHold; }
    // Ranks in admission order: a node already marked lies on a lower rank's path, and so does
    // every node above it.
    for (std::uint32_t rank = 0; rank < holds_.size(); ++rank) {
        if (holds_[rank] == kNoId) { continue; }
        for (std::uint32_t current = snapshots_[holds_[rank]].anchor;
             current != kNoId && nodes_[current].hold == kNoHold; current = nodes_[current].parent) {
            nodes_[current].hold = static_cast<std::uint8_t>(rank);
            held_nodes_.push_back(current);
        }
    }
    for (const std::uint32_t index : previous) { refresh_node(index); }
    for (const std::uint32_t index : held_nodes_) { refresh_node(index); }
}

bool PrefixCacheIndex::leaves_path(const Snapshot& snapshot, std::uint32_t from,
                                   std::span<const TokenId> continuation) const noexcept {
    const std::uint32_t end = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(snapshot.frontier, std::uint64_t{from} + continuation.size()));
    const std::uint32_t anchored = snapshot.frontier - snapshot.tail_len;
    for (std::uint32_t p = std::max(from, anchored); p < end; ++p) {
        if (snapshot.tail[p - anchored] != continuation[p - from]) { return true; }
    }
    // The anchor chain, deepest block first, down to the block holding `from`.
    std::uint32_t node = snapshot.anchor;
    for (std::uint32_t begin = anchored; node != kNoId && begin > from;
         node = nodes_[node].parent) {
        begin -= kBlockTokens;
        for (std::uint32_t p = std::max(from, begin); p < std::min(end, begin + kBlockTokens); ++p) {
            if (nodes_[node].tokens[p - begin] != continuation[p - from]) { return true; }
        }
    }
    return false;
}

void PrefixCacheIndex::supersede_passed(SnapshotRef snapshot,
                                        std::span<const TokenId> continuation,
                                        SnapshotRef exclude) {
    if (continuation.empty()) { return; }
    const Snapshot& source   = require(snapshot);
    const bool shared_parent = source.kind == SnapshotKind::Boundary;
    const std::uint64_t end  = static_cast<std::uint64_t>(source.frontier) + continuation.size();
    std::vector<std::uint32_t> passed;
    std::vector<std::uint32_t> stack(dependents_of(snapshot.index));
    while (!stack.empty()) {
        const std::uint32_t dependent = stack.back();
        stack.pop_back();
        if (exclude.valid() && dependent == exclude.index &&
            snapshots_[dependent].generation == exclude.generation) {
            continue;
        }
        const Snapshot& entry = snapshots_[dependent];
        if (entry.exact_only) {
            // An exact-only snapshot may sit above another snapshot on a growing chain; keep
            // walking below it so earlier turns on the same lineage are reached too.
            stack.insert(stack.end(), entry.dependents.begin(), entry.dependents.end());
        }
        if (entry.kind != SnapshotKind::Endpoint || entry.hits != 0 || entry.superseded) {
            continue;
        }
        const bool diverged = leaves_path(entry, source.frontier, continuation);
        // Below a Boundary the endpoints on a diverging path may be other conversations'; a
        // continuation extending straight past an unhit exact-only snapshot is that conversation
        // moving forward, so supersede it even below a Boundary.
        if ((diverged && !shared_parent) ||
            (!diverged && entry.exact_only && entry.frontier < end)) {
            passed.push_back(dependent);
        }
    }
    for (const std::uint32_t endpoint : passed) { (void)supersede(ref_of_snapshot(endpoint)); }
}

bool PrefixCacheIndex::supersede(SnapshotRef snapshot, std::span<const TokenId> continuation) {
    // Before `snapshot`, so passed endpoints are evicted first.
    if (!continuation.empty()) { supersede_passed(snapshot, continuation); }
    Snapshot& entry = require(snapshot);
    // A boundary serves the conversations that share it, so it is superseded only while the tree
    // shows no other conversation below it: until then it is just this lineage's snapshot.
    if (entry.superseded || (entry.kind == SnapshotKind::Boundary && shared_below(entry))) {
        return false;
    }
    std::vector<std::uint32_t> dependents;
    collect_retained_dependents(snapshot.index, dependents);
    entry.superseded      = true;
    entry.superseded_tick = ++tick_;
    adjust_retained(entry.anchor, -1);
    // Its retained dependents now value what lies between them and the retained ancestor above.
    revalue_around(snapshot.index, dependents);
    return true;
}

void PrefixCacheIndex::unsupersede(SnapshotRef snapshot) {
    Snapshot& entry = require(snapshot);
    if (!entry.superseded) { return; }
    entry.superseded      = false;
    entry.superseded_tick = 0;
    adjust_retained(entry.anchor, +1);
    std::vector<std::uint32_t> dependents;
    collect_retained_dependents(snapshot.index, dependents);
    revalue_around(snapshot.index, dependents);
}

// ---- pins --------------------------------------------------------------------------------------

void PrefixCacheIndex::acquire_path(std::span<const NodeRef> path) {
    std::uint32_t expected_parent = kNoId;
    for (const NodeRef ref : path) {
        const Node& node = require(ref);
        if (node.parent != expected_parent) { invariant("prefix cache path is not a root path"); }
        expected_parent = ref.index;
    }
    for (const NodeRef ref : path) {
        ++nodes_[ref.index].pins;
        refresh_node(ref.index);
    }
}

void PrefixCacheIndex::release_path(std::span<const NodeRef> path) {
    std::uint32_t expected_parent = kNoId;
    for (const NodeRef ref : path) {
        const Node& node = require(ref);
        if (node.parent != expected_parent) { invariant("prefix cache path is not a root path"); }
        if (node.pins == 0) { invariant("prefix cache path released without a pin"); }
        expected_parent = ref.index;
    }
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        --nodes_[it->index].pins;
        refresh_node(it->index);
    }
}

void PrefixCacheIndex::pin_path_from(std::uint32_t node) {
    for (std::uint32_t current = node; current != kNoId; current = nodes_[current].parent) {
        ++nodes_[current].pins;
        refresh_node(current);
    }
}

void PrefixCacheIndex::unpin_path_from(std::uint32_t node, bool) {
    for (std::uint32_t current = node; current != kNoId; current = nodes_[current].parent) {
        if (nodes_[current].pins == 0) { invariant("prefix cache node unpinned without a pin"); }
        --nodes_[current].pins;
        refresh_node(current);
    }
}

void PrefixCacheIndex::pin_node(NodeRef node) {
    (void)require(node);
    pin_path_from(node.index);
}

void PrefixCacheIndex::unpin_node(NodeRef node) {
    (void)require(node);
    unpin_path_from(node.index, true);
}

void PrefixCacheIndex::pin_snapshot(SnapshotRef snapshot) {
    Snapshot& entry = require(snapshot);
    ++entry.pins;
    // A pinned snapshot pins its anchor path, as a pinned node pins its ancestors: an unbacked
    // eviction removes a whole subtree, which must never hold a snapshot a transfer still reads.
    if (entry.anchor != kNoId) { pin_path_from(entry.anchor); }
    refresh_tail(snapshot.index);
}

void PrefixCacheIndex::unpin_snapshot(SnapshotRef snapshot) {
    Snapshot& entry = require(snapshot);
    if (entry.pins == 0) { invariant("prefix cache snapshot unpinned without a pin"); }
    --entry.pins;
    if (entry.anchor != kNoId) { unpin_path_from(entry.anchor, true); }
    refresh_tail(snapshot.index);
}

} // namespace infernix::runtime::prefix_cache
