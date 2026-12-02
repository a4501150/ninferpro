#pragma once

// Zero-overhead model-neutral host helpers shared across offloaded model families:
// - Per-block prefix publication keys (chaining hashes with per-block cumulative Vision extras,
//   falling back to trailing_extra past the prompt).
// - Incremental Device KV pool room reclamation (evict -> drain -> evict).
// - Layer-walk step sizing (shrinking step work beside active decode lanes).

#include "core/paged_kv_cache.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_index.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::common::prefix {

struct BlockKeyLookup {
    std::uint64_t hash  = 0;
    std::uint64_t extra = 0;
};

// Returns block `b`'s lookup hash and extra key, extending `hashes` on demand past the prompt with
// `trailing_extra`. Always resolves `extra` from per-block `extras[b]` when present so blocks
// preceding a media item keep extra=0 even when the prompt carries media later.
[[nodiscard]] inline BlockKeyLookup
resolve_block_key(std::uint32_t b, std::span<const TokenId> tokens,
                  std::vector<std::uint64_t>& hashes,
                  std::span<const std::uint64_t> extras, std::uint64_t trailing_extra) {
    namespace pc              = runtime::prefix_cache;
    const std::uint64_t extra = b < extras.size() ? extras[b] : trailing_extra;
    if (b >= hashes.size()) {
        const std::uint64_t previous = b == 0 ? pc::kRootLookupHash : hashes[b - 1U];
        hashes.push_back(pc::block_lookup_hash(previous, tokens, extra));
    }
    return BlockKeyLookup{.hash = hashes[b], .extra = extra};
}

// Reclaims cached Device KV pages until `pool` has at least `needed` pages available, draining
// pending cache transfers once if in-flight pins block eviction.
template <class Cache>
inline void make_kv_room(DeviceKVPagePool& pool, Cache* cache, std::uint32_t needed) {
    if (cache == nullptr) { return; }
    auto evict = [&] {
        auto& index = cache->index();
        while (pool.available_pages() < needed) {
            if (index.evict_device_blocks(needed - pool.available_pages()) == 0) { return; }
        }
    };
    evict();
    if (pool.available_pages() < needed && cache->transfers_pending()) {
        cache->drain();
        evict();
    }
}

// Number of decoder layers one layer-walk step should enqueue to keep step work near one prefill
// chunk (or `beside_decode_chunk` when another lane is decoding).
[[nodiscard]] inline std::uint32_t walk_layers_per_step(std::uint32_t num_layers,
                                                        std::uint32_t walk_tokens,
                                                        std::uint32_t chunk,
                                                        std::uint32_t beside_decode_chunk,
                                                        bool other_lane_decoding) noexcept {
    if (num_layers == 0 || walk_tokens == 0) { return 1U; }
    const std::uint32_t step_tokens =
        other_lane_decoding && beside_decode_chunk > 0
            ? std::min(beside_decode_chunk, chunk)
            : chunk;
    const std::uint64_t numerator =
        static_cast<std::uint64_t>(num_layers) * static_cast<std::uint64_t>(step_tokens) +
        static_cast<std::uint64_t>(walk_tokens) - 1ULL;
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(num_layers, std::max<std::uint64_t>(1ULL, numerator / walk_tokens)));
}

} // namespace infernix::models::common::prefix
