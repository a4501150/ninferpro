#pragma once

#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/linear/bf16/bf16_launch.h"
#include "ops/linear/common/row_parts.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t,
                                  LinearRoutes routes = LinearRoutes::Exact);
Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                              LinearRoutes routes = LinearRoutes::Exact);

// Whether [n, k] registers an A16ColumnInvariant route.
[[nodiscard]] bool bf16_column_invariant_supported(std::int32_t n, std::int32_t k) noexcept;
void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   LinearRoutes routes, cudaStream_t stream);
bool bf16_general_small_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts,
                             cudaStream_t stream);
bool bf16_dispatch_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts,
                        LinearPolicy policy, LinearRoutes routes, cudaStream_t stream);

} // namespace infernix::ops::detail
