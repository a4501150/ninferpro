#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/linear/common/row_parts.h"
#include "ops/linear/common/shape_set.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

using LinearGroupComposeFn = bool (*)(const Tensor& x, const Weight& first,
                                      const LinearBf16RowParts& first_parts,
                                      LinearRoutes first_routes, const Weight& second,
                                      const LinearBf16RowParts& second_parts,
                                      LinearRoutes second_routes, LinearPolicy policy,
                                      cudaStream_t stream);

// One registered composed-launch pair for ops::linear_group. Owned by each model family's
// shapes/ directory and registered neutrally through src/models/shapes.cpp.
struct LinearGroupCompositionEntry {
    QType first_qtype;
    std::int32_t first_n;
    std::int32_t first_k;
    QType second_qtype;
    std::int32_t second_n;
    std::int32_t second_k;
    std::int32_t max_tokens;
    LinearGroupComposeFn compose;
};

extern const LinearShapeSet<LinearGroupCompositionEntry> linear_group_composition_sets[];
extern const std::size_t linear_group_composition_set_count;

// The registered compositions of ops::linear_group: two independent projections of x in one launch,
// each with the bits of its own A16 route, writing their row ranges to their parts. False (nothing
// launched) where the pair, the width or the policy has no composition.
bool linear_group_composed(const Tensor& x, const Weight& first, const LinearBf16RowParts& first_parts,
                           LinearRoutes first_routes, const Weight& second, const LinearBf16RowParts& second_parts,
                           LinearRoutes second_routes, LinearPolicy policy, cudaStream_t stream);

} // namespace infernix::ops::detail
