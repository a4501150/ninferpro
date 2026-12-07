#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_shapes.h"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

const Nvfp4LinearShape* find_shape(std::int32_t n, std::int32_t k) {
    for (std::size_t s = 0; s < nvfp4_linear_shape_set_count; ++s) {
        const auto& set = nvfp4_linear_shape_sets[s];
        if (set.rows == nullptr || set.count == nullptr) continue;
        for (std::size_t i = 0; i < *set.count; ++i) {
            const Nvfp4LinearShape* shape = set.rows[i];
            if (shape->n == n && shape->k == k) return shape;
        }
    }
    return nullptr;
}

void validate_general_shape(std::int32_t n, std::int32_t k) {
    if (n <= 0 || k <= 0 || (n % 128) != 0 || (k % 64) != 0) {
        throw std::invalid_argument("nvfp4 linear: unsupported shape");
    }
}

} // namespace

std::size_t nvfp4_linear_workspace_capacity_bytes(std::int32_t n, std::int32_t k,
                                                  LinearPolicy policy, std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("nvfp4 linear workspace: invalid token interval");
    }
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("nvfp4 linear: unsupported policy");
    }
    if (const Nvfp4LinearShape* shape = find_shape(n, k)) {
        return allows_a4(policy) && shape->uses_a4(min_tokens, max_tokens)
                   ? nvfp4_a4_workspace_capacity_bytes(max_tokens, k)
                   : 0;
    }
    validate_general_shape(n, k);
    return allows_a4(policy) && nvfp4_general_uses_a4(n, k, min_tokens, max_tokens)
               ? nvfp4_a4_workspace_capacity_bytes(max_tokens, k)
               : 0;
}

void nvfp4_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                    WorkspaceArena* workspace, cudaStream_t stream) {
    validate_nvfp4_weight(weight, "nvfp4 linear");
    if (x.ne[1] <= 0) throw std::invalid_argument("nvfp4 linear: T must be positive");
    if (!valid_linear_policy(policy)) throw std::invalid_argument("nvfp4 linear: unsupported policy");
    if (const Nvfp4LinearShape* shape = find_shape(weight.n, weight.k)) {
        if (!allows_a4(policy) || !shape->uses_a4(x.ne[1], x.ne[1])) {
            shape->a16(x, weight, out, stream);
            return;
        }
        if (workspace == nullptr) {
            throw std::invalid_argument("nvfp4 A4 linear requires caller workspace");
        }
        auto scope         = workspace->scope();
        const auto scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k);
        shape->a4(x, weight, out, scratch, stream);
        return;
    }
    validate_general_shape(weight.n, weight.k);
    if (!allows_a4(policy) || !nvfp4_general_uses_a4(weight.n, weight.k, x.ne[1], x.ne[1])) {
        nvfp4_general_launch_a16(x, weight, out, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("nvfp4 A4 linear requires caller workspace");
    }
    auto scope         = workspace->scope();
    const auto scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k);
    nvfp4_general_launch_a4(x, weight, out, scratch, stream);
}

} // namespace infernix::ops::detail
