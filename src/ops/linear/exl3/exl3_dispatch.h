#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::ops::detail {

[[nodiscard]] std::size_t exl3_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                               std::int32_t input_rows,
                                                               std::int32_t min_tokens,
                                                               std::int32_t max_tokens);

[[nodiscard]] std::size_t exl3_linear_grouped_workspace_capacity_bytes(
    std::int32_t groups, std::int32_t output_rows_per_group, std::int32_t input_rows_per_group,
    std::int32_t min_tokens, std::int32_t max_tokens);

void exl3_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena* workspace, cudaStream_t stream);

void exl3_dispatch_grouped(const Tensor& x, std::span<const Weight> weights, Tensor& out,
                           LinearPolicy policy, WorkspaceArena* workspace, cudaStream_t stream);

} // namespace infernix::ops::detail
