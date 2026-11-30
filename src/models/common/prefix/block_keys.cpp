#include "models/common/prefix/block_keys.h"

#include "runtime/prefix_cache/block_hash.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace infernix::models::common::prefix {
namespace {

namespace pc = runtime::prefix_cache;
using frontend::TokenSpan;
using frontend::VisionItem;

constexpr std::uint64_t mix64(std::uint64_t state, std::uint64_t value) noexcept {
    state ^= value + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    state *= 0xbf58476d1ce4e5b9ULL;
    return state ^ (state >> 31U);
}

constexpr std::uint64_t kVisionExtraSeed = 0x6e696e666572ULL;

bool same_vision_item(const VisionItem& lhs, const VisionItem& rhs) noexcept {
    const auto same_span = [](const TokenSpan& a, const TokenSpan& b) {
        return a.begin == b.begin && a.count == b.count;
    };
    return lhs.modality == rhs.modality && lhs.grid.temporal == rhs.grid.temporal &&
           lhs.grid.height == rhs.grid.height && lhs.grid.width == rhs.grid.width &&
           lhs.patch_begin == rhs.patch_begin && lhs.patch_count == rhs.patch_count &&
           lhs.content_digest == rhs.content_digest && lhs.timestamps == rhs.timestamps &&
           std::equal(lhs.token_spans.begin(), lhs.token_spans.end(), rhs.token_spans.begin(),
                      rhs.token_spans.end(), same_span);
}

} // namespace

std::vector<VisionTokenRange> vision_ranges(std::span<const VisionItem> vision_items) {
    std::vector<VisionTokenRange> ranges;
    ranges.reserve(vision_items.size());
    for (const VisionItem& item : vision_items) {
        if (item.token_spans.empty()) {
            throw std::logic_error("hybrid prefix cache: Vision item has no token span");
        }
        std::uint64_t key = 0x6e696e6665722d76ULL;
        for (const std::uint8_t byte : item.content_digest) { key = mix64(key, byte); }
        key = mix64(key, static_cast<std::uint64_t>(item.modality));
        key = mix64(key, static_cast<std::uint32_t>(item.grid.temporal));
        key = mix64(key, static_cast<std::uint32_t>(item.grid.height));
        key = mix64(key, static_cast<std::uint32_t>(item.grid.width));
        key = mix64(key, item.patch_count);
        for (const double timestamp : item.timestamps) {
            key = mix64(key, std::bit_cast<std::uint64_t>(timestamp));
        }
        for (const TokenSpan& span : item.token_spans) {
            key = mix64(key, span.begin);
            key = mix64(key, span.count);
        }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        ranges.push_back(VisionTokenRange{
            .begin = static_cast<std::uint32_t>(first.begin),
            .end   = static_cast<std::uint32_t>(last.begin + last.count),
            .key   = key,
        });
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const VisionTokenRange& left, const VisionTokenRange& right) {
                  return left.begin < right.begin;
              });
    return ranges;
}

std::uint64_t accumulate_vision(std::uint64_t cumulative, std::uint64_t key) noexcept {
    return mix64(cumulative == 0 ? kVisionExtraSeed : cumulative, key);
}

std::uint64_t all_vision_key(std::span<const VisionTokenRange> ranges) noexcept {
    std::uint64_t cumulative = 0;
    for (const VisionTokenRange& range : ranges) {
        cumulative = accumulate_vision(cumulative, range.key);
    }
    return cumulative;
}

std::uint64_t all_vision_key(std::span<const VisionItem> vision_items) {
    if (vision_items.empty()) { return 0; }
    return all_vision_key(vision_ranges(vision_items));
}

void prompt_block_keys(std::span<const TokenId> token_ids,
                       std::span<const VisionItem> vision_items,
                       std::vector<std::uint64_t>& hashes, std::vector<std::uint64_t>& extras) {
    const std::size_t blocks = token_ids.size() / pc::kBlockTokens;
    extras.clear();
    if (!vision_items.empty()) {
        const std::vector<VisionTokenRange> ranges = vision_ranges(vision_items);
        extras.resize(blocks);
        std::uint64_t cumulative = 0;
        std::size_t next         = 0;
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::uint64_t end = static_cast<std::uint64_t>(block + 1U) * pc::kBlockTokens;
            while (next < ranges.size() && ranges[next].begin < end) {
                cumulative = accumulate_vision(cumulative, ranges[next].key);
                ++next;
            }
            extras[block] = cumulative;
        }
    }
    hashes = pc::block_lookup_hashes(token_ids, extras);
}

std::uint32_t media_agreed_prefix(std::span<const VisionItem> waiting,
                                  std::span<const VisionItem> sibling,
                                  std::uint32_t shared) noexcept {
    const auto item_begin = [](const VisionItem& item) noexcept -> std::size_t {
        return item.token_spans.empty() ? 0 : item.token_spans.front().begin;
    };
    const std::size_t common = std::min(waiting.size(), sibling.size());
    for (std::size_t item = 0; item < common; ++item) {
        const VisionItem& own   = waiting[item];
        const VisionItem& peer  = sibling[item];
        const std::size_t begin = std::min(item_begin(own), item_begin(peer));
        if (begin >= shared) { return shared; }
        if (!same_vision_item(own, peer)) { return static_cast<std::uint32_t>(begin); }
    }
    if (waiting.size() != sibling.size()) {
        const VisionItem& extra = waiting.size() > common ? waiting[common] : sibling[common];
        const std::size_t begin = item_begin(extra);
        if (begin < shared) { return static_cast<std::uint32_t>(begin); }
    }
    return shared;
}

} // namespace infernix::models::common::prefix
