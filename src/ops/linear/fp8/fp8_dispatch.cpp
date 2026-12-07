#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/fp8/fp8_shapes.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

// Scans each registered family table in turn; the first matching (n, k) row wins.
const Fp8LinearShape* find_shape(std::int32_t n, std::int32_t k) {
    for (std::size_t s = 0; s < fp8_linear_shape_set_count; ++s) {
        const auto& set = fp8_linear_shape_sets[s];
        if (set.rows == nullptr || set.count == nullptr) continue;
        for (std::size_t i = 0; i < *set.count; ++i) {
            const Fp8LinearShape* shape = set.rows[i];
            if (shape->n == n && shape->k == k) return shape;
        }
    }
    return nullptr;
}

void validate_general_shape(std::int32_t n, std::int32_t k) {
    if (n <= 0 || k <= 0 || (n % 32) != 0 || (k % 64) != 0) {
        throw std::invalid_argument("fp8 linear: unsupported shape");
    }
}

// The single-term A8 route takes precedence where the policy permits it; the pair route only
// replaces an A16 route.
bool uses_pair(const Fp8LinearShape& shape, LinearPolicy policy, LinearRoutes routes,
               std::int32_t tokens) {
    return has_route(routes, LinearRoutes::Fp8A8Pair) && shape.pair != nullptr &&
           tokens >= shape.pair_min_tokens && !(allows_a8(policy) && shape.uses_a8(tokens, tokens));
}

} // namespace

std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t n, std::int32_t k, LinearPolicy policy,
                                                std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("fp8 linear workspace: invalid token interval");
    }
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("fp8 linear: unsupported policy");
    }
    if (const Fp8LinearShape* shape = find_shape(n, k)) {
        const std::size_t single =
            allows_a8(policy) && shape->uses_a8(min_tokens, max_tokens)
                ? fp8_a8_workspace_capacity_bytes(
                      max_tokens, k,
                      shape->partial_capacity_bytes ? shape->partial_capacity_bytes(max_tokens) : 0)
                : 0;
        // The query does not see the route flags, so it also covers the pair route wherever the
        // interval reaches it.
        const std::size_t pair = shape->pair != nullptr && max_tokens >= shape->pair_min_tokens
                                     ? fp8_a8_pair_workspace_capacity_bytes(max_tokens, k)
                                     : 0;
        return std::max(single, pair);
    }
    validate_general_shape(n, k);
    return allows_a8(policy) && fp8_general_uses_a8(n, k, min_tokens, max_tokens)
               ? fp8_a8_workspace_capacity_bytes(
                     max_tokens, k, fp8_general_partial_capacity_bytes(n, k, max_tokens))
               : 0;
}

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream) {
    validate_fp8_weight(weight, "fp8 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("fp8 linear: T must be positive");
    if (!valid_linear_policy(policy)) throw std::invalid_argument("fp8 linear: unsupported policy");
    if (const Fp8LinearShape* shape = find_shape(weight.n, weight.k)) {
        if (uses_pair(*shape, policy, routes, x.ne[1])) {
            if (workspace == nullptr) {
                throw std::invalid_argument("fp8 A8 pair linear requires caller workspace");
            }
            auto scope         = workspace->scope();
            const auto scratch = allocate_fp8_a8_pair_workspace(*workspace, x.ne[1], weight.k);
            shape->pair(x, weight, out, scratch, stream);
            return;
        }
        if (!allows_a8(policy) || !shape->uses_a8(x.ne[1], x.ne[1])) {
            shape->a16(x, weight, out, stream);
            return;
        }
        if (workspace == nullptr) {
            throw std::invalid_argument("fp8 A8 linear requires caller workspace");
        }
        auto scope = workspace->scope();
        const auto scratch = allocate_fp8_a8_workspace(
            *workspace, x.ne[1], weight.k,
            shape->partial_capacity_bytes ? shape->partial_capacity_bytes(x.ne[1]) : 0);
        shape->a8(x, weight, out, scratch, stream);
        return;
    }
    validate_general_shape(weight.n, weight.k);
    if (!allows_a8(policy) || !fp8_general_uses_a8(weight.n, weight.k, x.ne[1], x.ne[1])) {
        fp8_general_launch_a16(x, weight, out, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("fp8 A8 linear requires caller workspace");
    }
    auto scope         = workspace->scope();
    const auto scratch = allocate_fp8_a8_workspace(
        *workspace, x.ne[1], weight.k,
        fp8_general_partial_capacity_bytes(weight.n, weight.k, x.ne[1]));
    fp8_general_launch_a8(x, weight, out, scratch, stream);
}

bool fp8_dispatch_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts,
                       LinearPolicy policy, LinearRoutes routes, WorkspaceArena* workspace,
                       cudaStream_t stream) {
    validate_fp8_weight(weight, "fp8 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("fp8 linear: T must be positive");
    if (!valid_linear_policy(policy)) throw std::invalid_argument("fp8 linear: unsupported policy");
    const Fp8LinearShape* shape = find_shape(weight.n, weight.k);
    if (shape == nullptr) {
        validate_general_shape(weight.n, weight.k);
        return false;
    }
    if (uses_pair(*shape, policy, routes, x.ne[1])) {
        if (shape->pair_rows == nullptr) return false;
        if (workspace == nullptr) {
            throw std::invalid_argument("fp8 A8 pair linear requires caller workspace");
        }
        auto scope         = workspace->scope();
        const auto scratch = allocate_fp8_a8_pair_workspace(*workspace, x.ne[1], weight.k);
        shape->pair_rows(x, weight, parts, scratch, stream);
        return true;
    }
    if (allows_a8(policy) && shape->uses_a8(x.ne[1], x.ne[1])) return false;
    return shape->a16_rows != nullptr && shape->a16_rows(x, weight, parts, stream);
}

} // namespace infernix::ops::detail
