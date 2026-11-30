#include "runtime/prefix_cache/prefix_index.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace infernix::runtime::prefix_cache {
namespace {

constexpr std::uint8_t kBacked   = 0;
constexpr std::uint8_t kUnbacked = 1;
constexpr std::uint8_t kNoList   = 0xff;

[[noreturn]] void invariant(const char* message) { throw std::logic_error(message); }

} // namespace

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

// ---- persistence -------------------------------------------------------------------------------

void PrefixCacheIndex::collect_persistable(std::vector<NodeRef>& nodes,
                                           std::vector<SnapshotRef>& snapshots) const {
    nodes.clear();
    snapshots.clear();
    std::vector<bool> keep(nodes_.size(), false);
    for (std::uint32_t index = 0; index < snapshots_.size(); ++index) {
        const Snapshot& snapshot = snapshots_[index];
        // Superseded snapshots are the first to go and rarely resumed from: not worth saving.
        if (!snapshot.occupied || snapshot.host != CopyState::Resident || snapshot.superseded) {
            continue;
        }
        bool backed = true;
        for (std::uint32_t current = snapshot.anchor; current != kNoId && backed;
             current               = nodes_[current].parent) {
            backed = nodes_[current].host == CopyState::Resident;
        }
        if (!backed) { continue; }
        for (std::uint32_t current = snapshot.anchor; current != kNoId && !keep[current];
             current               = nodes_[current].parent) {
            keep[current] = true;
        }
        snapshots.push_back(ref_of_snapshot(index));
    }
    for (std::uint32_t index = 0; index < nodes_.size(); ++index) {
        if (keep[index]) { nodes.push_back(ref_of_node(index)); }
    }
    std::stable_sort(nodes.begin(), nodes.end(), [&](NodeRef left, NodeRef right) {
        return nodes_[left.index].depth < nodes_[right.index].depth;
    });
}

bool PrefixCacheIndex::take_free_slabs(std::uint32_t count, std::vector<std::uint32_t>& out) {
    out.clear();
    if (free_slabs_.size() < count) { return false; }
    for (std::uint32_t taken = 0; taken < count; ++taken) {
        std::pop_heap(free_slabs_.begin(), free_slabs_.end(), std::greater<>{});
        out.push_back(free_slabs_.back());
        free_slabs_.pop_back();
    }
    return true;
}

std::optional<RestoredBlock> PrefixCacheIndex::restore_host_block(NodeRef parent,
                                                                  std::uint64_t lookup_hash,
                                                                  std::span<const TokenId> tokens,
                                                                  std::uint64_t extra) {
    if (!config_.host_blocks || tokens.size() != kBlockTokens) {
        throw std::invalid_argument("prefix cache restore requires a Host tier and a full block");
    }
    const std::uint32_t parent_index = parent.valid() ? parent.index : kNoId;
    if (parent.valid() && require(parent).host != CopyState::Resident) {
        invariant("prefix cache restored block has no Host-resident parent");
    }
    if (find_child(parent, lookup_hash, tokens, extra)) { return std::nullopt; }
    std::vector<std::uint32_t> slab;
    if (free_nodes_.empty() || !take_free_slabs(1, slab)) { return std::nullopt; }
    const std::uint32_t index = emplace_node(parent_index, lookup_hash, tokens, extra);
    Node& node                = nodes_[index];
    node.host_slab            = slab.front();
    node.host                 = CopyState::Resident;
    refresh_node(index);
    return RestoredBlock{ref_of_node(index), slab.front()};
}

std::optional<SnapshotRef> PrefixCacheIndex::restore_host_snapshot(NodeRef anchor,
                                                                   std::uint32_t frontier,
                                                                   std::span<const TokenId> tail,
                                                                   SnapshotKind kind,
                                                                   std::uint32_t hits,
                                                                   bool head_residual,
                                                                   bool exact_only) {
    if (!config_.host_blocks || tail.size() >= kBlockTokens || (exact_only && !head_residual)) {
        throw std::invalid_argument("prefix cache restored snapshot is inconsistent");
    }
    const std::uint32_t anchor_index = anchor.valid() ? anchor.index : kNoId;
    const std::uint32_t base = anchor.valid() ? (require(anchor).depth + 1U) * kBlockTokens : 0U;
    if (frontier == 0 || frontier != base + static_cast<std::uint32_t>(tail.size()) ||
        (anchor.valid() && nodes_[anchor_index].host != CopyState::Resident)) {
        throw std::invalid_argument("prefix cache restored snapshot does not match its anchor");
    }
    std::vector<std::uint32_t>& anchored =
        anchor.valid() ? nodes_[anchor_index].snapshots : root_snapshots_;
    for (const std::uint32_t existing : anchored) {
        const Snapshot& other = snapshots_[existing];
        if (other.tail_len == tail.size() &&
            std::equal(tail.begin(), tail.end(), other.tail.begin())) {
            return std::nullopt;
        }
    }
    std::vector<std::uint32_t> slabs;
    const std::uint32_t count = config_.image_slabs + (tail.empty() ? 0U : 1U);
    if (free_snapshots_.empty() || !take_free_slabs(count, slabs)) {
        for (const std::uint32_t slab : slabs) { free_slab(slab); }
        return std::nullopt;
    }
    const std::uint32_t index =
        emplace_snapshot(anchor_index, frontier, tail, kind, hits, head_residual, exact_only);
    Snapshot& snapshot        = snapshots_[index];
    snapshot.host_slabs       = std::move(slabs);
    snapshot.host             = CopyState::Resident;
    refresh_tail(index);
    return ref_of_snapshot(index);
}

HostRestorePlan plan_host_restore(std::span<const std::int32_t> block_parents,
                                  std::span<const SavedSnapshotShape> snapshots,
                                  std::uint64_t host_slabs, const PrefixIndexConfig& config) {
    const std::size_t block_count = block_parents.size();
    HostRestorePlan plan{.blocks    = std::vector<bool>(block_count, false),
                         .snapshots = std::vector<bool>(snapshots.size(), false)};
    // Blocks on each block's path, itself included.
    std::vector<std::uint32_t> path_blocks(block_count);
    for (std::size_t index = 0; index < block_count; ++index) {
        const std::int32_t parent = block_parents[index];
        if (parent >= static_cast<std::int32_t>(index) || parent < -1) {
            throw std::invalid_argument("saved prefix cache blocks are not parents first");
        }
        path_blocks[index] = parent < 0 ? 1U : path_blocks[static_cast<std::size_t>(parent)] + 1U;
    }
    std::uint64_t total = block_count;
    for (const SavedSnapshotShape& snapshot : snapshots) {
        if (snapshot.anchor >= static_cast<std::int32_t>(block_count) || snapshot.anchor < -1 ||
            snapshot.slabs < config.image_slabs) {
            throw std::invalid_argument("saved prefix cache snapshot is inconsistent");
        }
        total += snapshot.slabs;
    }
    if (total <= host_slabs) {
        plan.blocks.assign(block_count, true);
        plan.snapshots.assign(snapshots.size(), true);
        plan.slabs = total;
        return plan;
    }

    std::vector<double> density(snapshots.size());
    for (std::size_t index = 0; index < snapshots.size(); ++index) {
        const SavedSnapshotShape& snapshot = snapshots[index];
        const std::uint64_t path =
            snapshot.anchor < 0 ? 0U : path_blocks[static_cast<std::size_t>(snapshot.anchor)];
        const double saved = config.cost.prefill_seconds(0, snapshot.frontier) -
                             config.cost.restore_seconds(config.image_bytes);
        const double size =
            static_cast<double>(config.image_bytes) +
            static_cast<double>(snapshot.slabs > config.image_slabs ? config.block_bytes : 0U) +
            static_cast<double>(path) * static_cast<double>(config.block_bytes);
        density[index] =
            (1.0 + static_cast<double>(snapshot.hits)) * std::max(0.0, saved) / std::max(size, 1.0);
    }
    std::vector<std::uint32_t> order(snapshots.size());
    for (std::uint32_t index = 0; index < order.size(); ++index) { order[index] = index; }
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t left, std::uint32_t right) {
        if (density[left] != density[right]) { return density[left] > density[right]; }
        return snapshots[left].frontier > snapshots[right].frontier;
    });

    std::uint64_t left = host_slabs;
    for (const std::uint32_t index : order) {
        const SavedSnapshotShape& snapshot = snapshots[index];
        std::uint64_t need                 = snapshot.slabs;
        for (std::int32_t block = snapshot.anchor;
             block >= 0 && !plan.blocks[static_cast<std::size_t>(block)];
             block = block_parents[static_cast<std::size_t>(block)]) {
            ++need;
        }
        if (need > left) { continue; }
        for (std::int32_t block = snapshot.anchor;
             block >= 0 && !plan.blocks[static_cast<std::size_t>(block)];
             block = block_parents[static_cast<std::size_t>(block)]) {
            plan.blocks[static_cast<std::size_t>(block)] = true;
        }
        plan.snapshots[index] = true;
        left -= need;
    }
    plan.slabs = host_slabs - left;
    return plan;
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
