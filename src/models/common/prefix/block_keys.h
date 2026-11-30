#pragma once

// Hybrid prefix-cache lookup keys of a prepared prompt (docs/maintainer/hybrid-prefix-cache-spec.md
// §5.1): the chained 64-token block hashes and, for prompts with media, the cumulative Vision key
// each block carries. Preparation computes them once; the Program's quotes and admission read them.

#include "models/common/frontend/prompt_types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::common::prefix {

struct VisionTokenRange {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
    std::uint64_t key   = 0;
};

// Every Vision item's covered token range and identity key, ordered by first token. The key binds
// content, modality, grid, patches, timing and token placement: positions after an item depend
// on its grid, so later text blocks carry it too.
[[nodiscard]] std::vector<VisionTokenRange>
vision_ranges(std::span<const frontend::VisionItem> vision_items);

[[nodiscard]] std::uint64_t accumulate_vision(std::uint64_t cumulative, std::uint64_t key) noexcept;
[[nodiscard]] std::uint64_t all_vision_key(std::span<const VisionTokenRange> ranges) noexcept;
[[nodiscard]] std::uint64_t all_vision_key(std::span<const frontend::VisionItem> vision_items);

// The block hashes of every full block of `token_ids`, and one cumulative Vision key per block
// (empty for a text-only prompt).
void prompt_block_keys(std::span<const TokenId> token_ids,
                       std::span<const frontend::VisionItem> vision_items,
                       std::vector<std::uint64_t>& hashes, std::vector<std::uint64_t>& extras);

// How much of `shared` equal leading tokens `waiting` really shares with `sibling`: Vision
// placeholders are equal tokens for every image, so the agreement ends where the first media item
// the two prompts do not carry identically (content, grid, timing, placement) begins.
[[nodiscard]] std::uint32_t media_agreed_prefix(std::span<const frontend::VisionItem> waiting,
                                                std::span<const frontend::VisionItem> sibling,
                                                std::uint32_t shared) noexcept;

} // namespace infernix::models::common::prefix
