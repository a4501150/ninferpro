#pragma once

// Shared constrained-generation (TokenConstraint), prompt readout, and grammar-mask helpers
// composed by each model Program (docs/maintainer/constrained-decoding.md).

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/token_constraint.h"
#include "infernix/types.h"
#include "runtime/contract/execution.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::common {

// A TokenConstraint compiled for ops::constrain_logits: its distinct multi-token sets (written into
// a lane's set columns once per request), each output step's descriptor relative to the lane (a set
// index, or the forced-token encoding -2 - token), and each step's observed tokens.
struct ConstraintPlan {
    std::vector<std::vector<TokenId>> sets;
    std::vector<std::int32_t> steps;
    std::vector<std::vector<TokenId>> observe;
    std::uint64_t serial = 0;

    [[nodiscard]] bool empty() const noexcept { return steps.empty(); }
};

[[nodiscard]] ConstraintPlan compile_constraint_plan(const TokenConstraint& constraint,
                                                     std::int32_t token_domain,
                                                     std::uint64_t serial);

// Device buffer views for ops::constrain_logits. A family may either pack all six regions into one
// contiguous device allocation (constraint_packed_views) or pass separate graph-bound buffers.
struct ConstraintDeviceViews {
    std::int32_t* choices     = nullptr; // [kTokenConstraintChoices, lanes * kMaximumConstraintSets]
    std::int32_t* counts      = nullptr; // [lanes * kMaximumConstraintSets]
    std::int32_t* descriptors = nullptr; // [max_columns]
    float* records            = nullptr; // [kTokenConstraintRecord, max_columns]
    std::int32_t* observe     = nullptr; // [kTokenObserveTokens, max_columns]
    float* observed           = nullptr; // [kTokenObserveRecord, max_columns]
    std::size_t lanes         = 0;
    std::size_t max_columns   = 0;
};

[[nodiscard]] std::size_t constraint_packed_bytes(std::int32_t lanes, std::int32_t width) noexcept;
[[nodiscard]] ConstraintDeviceViews constraint_packed_views(void* base, std::int32_t lanes,
                                                            std::int32_t width) noexcept;

struct ConstraintRowRef {
    std::uint32_t lane         = 0;
    std::uint32_t first_step   = 0;
    const ConstraintPlan* plan = nullptr;
};

class ConstraintTable {
public:
    void reset(std::size_t lanes, std::size_t max_columns);

    void bind_lane_sets(const ConstraintDeviceViews& views, std::uint32_t lane,
                        const ConstraintPlan* plan, cudaStream_t stream);

    // Stages descriptors (and observe lists) for `rows.size() * width` columns. When `clear_tail`
    // is true, clears descriptors beyond `columns` up to the prior staged extent (needed when a
    // fixed CUDA Graph always reads the descriptor table). Returns true when at least one row is
    // constrained.
    bool stage_round(const ConstraintDeviceViews& views, std::span<const ConstraintRowRef> rows,
                     std::uint32_t width, cudaStream_t stream, bool clear_tail = false);

    void constrain_logits(const ConstraintDeviceViews& views, Tensor& logits, Tensor* argmax,
                          std::int32_t token_domain, cudaStream_t stream) const;

    [[nodiscard]] static std::vector<ConstrainedDraw>
    read_draws(const ConstraintDeviceViews& views, const ConstraintPlan& plan,
               std::uint32_t first_step, std::size_t first_column, std::span<const TokenId> tokens);

    [[nodiscard]] std::int32_t staged_columns() const noexcept { return staged_columns_; }

private:
    std::vector<std::uint64_t> lane_serials_;
    std::vector<std::int32_t> descriptors_host_;
    std::vector<std::int32_t> observe_host_;
    std::size_t device_columns_  = 0;
    std::int32_t staged_columns_ = 0;
};

// Reads the prompt-frontier log-probabilities and top token from `logits` (one column) before any
// constraint mask is applied.
[[nodiscard]] PromptReadout read_prompt_readout(const Tensor& logits,
                                                std::span<const TokenId> readout_tokens,
                                                std::int32_t token_domain, WorkspaceArena& work,
                                                const DeviceContext& device);

[[nodiscard]] std::size_t grammar_mask_bytes(std::int32_t token_domain, std::int32_t lanes,
                                             std::int32_t width) noexcept;

// Fills one row's grammar bitmask in pinned host memory, uploads it through the pinned copy
// kernel on `stream`, records the dead-end mask in `dead_out`, and returns the device view.
[[nodiscard]] ops::SamplingMask stage_grammar_mask(runtime::TokenMaskProvider* provider,
                                                   std::size_t row,
                                                   std::span<const TokenId> drafts,
                                                   std::int32_t token_domain,
                                                   std::int32_t max_width,
                                                   std::uint32_t* host_base,
                                                   std::uint32_t* device_base,
                                                   std::uint64_t& dead_out, cudaStream_t stream);

void apply_reasoning_ban(runtime::TokenMaskProvider* provider, std::size_t row,
                         ops::SamplingConfig& config) noexcept;

// Consumes one lane's non-finite flag and checks whether a grammar dead-end bit fell within the
// row's `count` licensed positions.
[[nodiscard]] runtime::PendingRowFailure
classify_row_failure(std::int32_t& nonfinite_flag, std::uint64_t dead_mask,
                     std::int32_t count) noexcept;

} // namespace infernix::models::common
