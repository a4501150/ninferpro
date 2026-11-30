#pragma once

#include "runtime/contract/resources.h"
#include "runtime/prefix_cache/tap_planner.h"

#include "models/common/frontend/prompt_types.h"
#include "models/qwen_common/frontend/frontend.h"
#include "models/qwen_common/program/ngram_proposer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace infernix::models::common::frontend {
struct ToolCallOutputContract;
}

namespace infernix::models::qwen_common {

inline constexpr std::size_t kPreparedVisionPatchFeatures = 3ULL * 2ULL * 16ULL * 16ULL;
inline constexpr std::uint64_t kRawPatchesPerVisionToken  = 4;
// Aggregate prompt capacity and one-item execution capacity are intentionally distinct. Multiple
// media items are retained by one prepared prompt but pass through the Vision tower sequentially.
inline constexpr std::uint64_t kMaximumPromptVisionTokens = 32'768;
inline constexpr std::uint64_t kMaximumPromptVisionRawPatches =
    kMaximumPromptVisionTokens * kRawPatchesPerVisionToken;
inline constexpr std::uint64_t kMaximumVisionItemTokens = 16'384;
inline constexpr std::uint64_t kMaximumVisionItemRawPatches =
    kMaximumVisionItemTokens * kRawPatchesPerVisionToken;

using common::frontend::PreparedMediaPayload;
using common::frontend::PreparedTapHints;
using common::frontend::PrepareStats;
using common::frontend::PromptIdentity;
using common::frontend::PromptModality;
using common::frontend::RewriteCheckpointKind;
using common::frontend::RewriteCheckpointSpec;
using common::frontend::TokenSpan;
using common::frontend::VisionGrid;
using common::frontend::VisionItem;

// The one-shot ngram index of a prepared prompt. Planning moves the index out before the prompt is
// ever copied, so a copy carries no index instead of sharing a mutable one.
struct PreparedNgramIndexSlot {
    std::unique_ptr<detail::NgramProposer> index;

    PreparedNgramIndexSlot() noexcept                                    = default;
    PreparedNgramIndexSlot(PreparedNgramIndexSlot&&) noexcept            = default;
    PreparedNgramIndexSlot& operator=(PreparedNgramIndexSlot&&) noexcept = default;
    PreparedNgramIndexSlot(const PreparedNgramIndexSlot&) noexcept {}
    PreparedNgramIndexSlot& operator=(const PreparedNgramIndexSlot&) noexcept {
        index.reset();
        return *this;
    }
    ~PreparedNgramIndexSlot() = default;
};

struct PreparedPromptData {
    // Proposal-only sources, never part of target tokens, positions or cache identity.
    std::vector<std::vector<TokenId>> ngram_sources;
    std::vector<TokenId> ngram_boundaries;
    std::vector<NgramSourceView> ngram_archive_sources;
    std::shared_ptr<const NgramSnapshot> ngram_snapshot;
    // The request's live ngram index over token_ids and ngram_sources, present whenever ngram
    // drafting is enabled. Preparation builds it so admission only moves it into the request.
    PreparedNgramIndexSlot ngram_index;
    // Hybrid prefix-cache lookup keys over token_ids (models/common/prefix/block_keys.h): one chained
    // hash per full 64-token block and, with media, one cumulative Vision key per block.
    std::vector<std::uint64_t> block_hashes;
    std::vector<std::uint64_t> block_extras;
    std::vector<TokenId> token_ids;
    std::vector<std::uint8_t> token_types;
    std::vector<std::int32_t> positions;
    std::int32_t rope_delta = 0;
    // One immutable payload per Vision item, in the same order as vision_items.
    std::vector<std::shared_ptr<const PreparedMediaPayload>> media_payloads;
    std::vector<VisionItem> vision_items;
    PromptIdentity identity;
    PreparedTapHints tap_hints;
    std::shared_ptr<const common::frontend::ToolCallOutputContract> tool_call_output;
    bool starts_in_reasoning = false;
    std::string continuation_content;
    PrepareStats prepare;

    [[nodiscard]] std::span<const std::int32_t> position_axis(int axis) const;

    [[nodiscard]] bool has_media() const noexcept { return !vision_items.empty(); }

    // Payload slots remain indexed one-to-one with vision_items for the lifetime of the prompt.
    // Releasing host storage must not destroy that structural identity while a Vision prefill
    // session can still revisit the same item in a later Text chunk.
    void release_all_media_payloads() noexcept {
        for (auto& payload : media_payloads) { payload.reset(); }
    }
};

class PreparedPromptAccess {
public:
    [[nodiscard]] static const PreparedPromptData& view(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace infernix::models::qwen_common
