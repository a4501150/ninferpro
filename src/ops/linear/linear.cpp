#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rows.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/group/linear_group.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/exl3/exl3_dispatch.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void validate_linear_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
    case LinearPolicy::AllowA4Residual:
    case LinearPolicy::AllowA8Residual:
        return;
    }
    throw std::invalid_argument("linear: invalid compute policy");
}

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy, LinearRoutes routes,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::Q4_G64_FP16:
        detail::q4_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q5_G64_FP16:
        detail::q5_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q6_G64_FP16:
        detail::q6_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        detail::q8_dispatch(x, w, out, policy, routes, stream);
        return;
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, routes, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
        detail::fp8_dispatch(x, w, out, policy, routes, workspace, stream);
        return;
    case QType::EXL3_MUL1_2_5:
    case QType::EXL3_MUL1_3:
    case QType::EXL3_MUL1_5:
    case QType::EXL3_MUL1_6:
        detail::exl3_dispatch(x, w, out, policy, workspace, stream);
        return;
    default:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    switch (qtype) {
    case QType::Q4_G64_FP16:
        (void)detail::select_q4_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q4_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q5_G64_FP16:
        (void)detail::select_q5_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q5_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q6_G64_FP16:
        (void)detail::select_q6_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q6_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy, LinearRoutes::Exact);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy, LinearRoutes::Exact);
        return 0;
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
        return detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::EXL3_MUL1_2_5:
    case QType::EXL3_MUL1_3:
    case QType::EXL3_MUL1_5:
    case QType::EXL3_MUL1_6:
        return detail::exl3_linear_workspace_capacity_bytes(output_rows, input_rows,
                                                            min_tokens, max_tokens);
    default:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    validate_linear_semantics(x, w, out, policy);
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("linear: unsupported route set");
    }
    dispatch_linear(x, w, out, policy, routes, &workspace, stream);
}

namespace {
// Checks linear_rows' parts and fills `targets` with their row ranges; whether a kernel can store
// them itself (at most kMaxParts parts, each a multiple of eight rows).
bool collect_row_parts(const Tensor& x, const Weight& w, std::span<Tensor* const> parts, LinearPolicy policy,
                       detail::LinearBf16RowParts& targets) {
    if (parts.empty()) { throw std::invalid_argument("linear_rows: no parts"); }
    const std::int32_t T = x.ne[1];
    std::int32_t rows    = 0;
    bool direct          = parts.size() <= static_cast<std::size_t>(detail::LinearBf16RowParts::kMaxParts);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const Tensor& part = *parts[i];
        if (part.dtype != DType::BF16 || !part.is_contiguous() || part.ne[1] != T || part.ne[2] != 1 ||
            part.ne[3] != 1 || part.ne[0] <= 0 || !aligned_to(part.data, 16)) {
            throw std::invalid_argument("linear_rows: parts must be contiguous, 16-byte aligned BF16 [r_i, T]");
        }
        rows += part.ne[0];
        direct = direct && part.ne[0] % 8 == 0;
        if (i < static_cast<std::size_t>(detail::LinearBf16RowParts::kMaxParts)) {
            targets.data[i] = static_cast<__nv_bfloat16*>(part.data);
            targets.end[i]  = rows;
        }
    }
    if (rows != w.n) { throw std::invalid_argument("linear_rows: parts must cover the output rows"); }
    for (std::size_t i = parts.size(); i < static_cast<std::size_t>(detail::LinearBf16RowParts::kMaxParts); ++i) {
        targets.data[i] = targets.data[parts.size() - 1];
        targets.end[i]  = rows;
    }
    if (direct) {
        // The complete output's checks, on a stand-in with its shape (it is never written).
        validate_linear_semantics(x, w, Tensor(parts[0]->data, DType::BF16, {w.n, T}), policy);
    }
    return direct;
}
} // namespace

void linear_rows(const Tensor& x, const Weight& w, std::span<Tensor* const> parts, LinearPolicy policy,
                 WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes) {
    if (!valid_linear_routes(routes)) { throw std::invalid_argument("linear: unsupported route set"); }
    if (parts.size() == 1) {
        linear(x, w, *parts[0], policy, workspace, stream, routes);
        return;
    }
    detail::LinearBf16RowParts targets{};
    if (collect_row_parts(x, w, parts, policy, targets)) {
        if (w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
            detail::fp8_dispatch_rows(x, w, targets, policy, routes, &workspace, stream)) {
            return;
        }
        if (w.qtype == QType::BF16 && detail::bf16_dispatch_rows(x, w, targets, policy, routes, stream)) {
            return;
        }
        if (w.qtype == QType::Q8_G32_FP16 && detail::q8_dispatch_rows(x, w, targets, policy, routes, stream)) {
            return;
        }
    }
    const std::int32_t T = x.ne[1];
    auto scope = workspace.scope();
    Tensor out = workspace.alloc(DType::BF16, {w.n, T});
    linear(x, w, out, policy, workspace, stream, routes);
    split_rows(out, parts, stream);
}

void linear_group(const Tensor& x, const Weight& first, std::span<Tensor* const> first_parts,
                  LinearRoutes first_routes, const Weight& second, std::span<Tensor* const> second_parts,
                  LinearRoutes second_routes, LinearPolicy policy, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    if (!valid_linear_routes(first_routes) || !valid_linear_routes(second_routes)) {
        throw std::invalid_argument("linear: unsupported route set");
    }
    detail::LinearBf16RowParts first_targets{}, second_targets{};
    if (collect_row_parts(x, first, first_parts, policy, first_targets) &&
        collect_row_parts(x, second, second_parts, policy, second_targets) &&
        detail::linear_group_composed(x, first, first_targets, first_routes, second, second_targets, second_routes,
                                      policy, stream)) {
        return;
    }
    linear_rows(x, first, first_parts, policy, workspace, stream, first_routes);
    linear_rows(x, second, second_parts, policy, workspace, stream, second_routes);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    dispatch_linear(x, w, out, LinearPolicy::A16Only, LinearRoutes::Exact, nullptr, stream);
}

std::size_t linear_grouped_workspace_capacity_bytes(QType qtype, std::int32_t groups,
                                                    std::int32_t output_rows_per_group,
                                                    std::int32_t input_rows_per_group,
                                                    LinearPolicy policy, std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (groups <= 0) {
        throw std::invalid_argument("linear_grouped workspace: groups must be positive");
    }
    switch (qtype) {
    case QType::EXL3_MUL1_2_5:
    case QType::EXL3_MUL1_3:
    case QType::EXL3_MUL1_5:
    case QType::EXL3_MUL1_6:
        return detail::exl3_linear_grouped_workspace_capacity_bytes(
            groups, output_rows_per_group, input_rows_per_group, min_tokens, max_tokens);
    default:
        return linear_workspace_capacity_bytes(qtype, output_rows_per_group, input_rows_per_group,
                                               policy, min_tokens, max_tokens);
    }
}

void linear_grouped(const Tensor& x, std::span<const Weight> weights, Tensor& out,
                    LinearPolicy policy, WorkspaceArena& workspace, cudaStream_t stream,
                    LinearRoutes routes) {
    if (weights.empty()) { throw std::invalid_argument("linear_grouped: empty weight span"); }
    if (!valid_linear_routes(routes)) {
        throw std::invalid_argument("linear_grouped: unsupported route set");
    }
    validate_linear_policy(policy);
    const QType qtype = weights[0].qtype;
    if (qtype == QType::EXL3_MUL1_2_5 || qtype == QType::EXL3_MUL1_3 ||
        qtype == QType::EXL3_MUL1_5 || qtype == QType::EXL3_MUL1_6) {
        detail::exl3_dispatch_grouped(x, weights, out, policy, &workspace, stream);
        return;
    }
    const std::int32_t groups = static_cast<std::int32_t>(weights.size());
    const std::int32_t n_g    = weights[0].n;
    const std::int32_t k_g    = weights[0].k;
    const std::int32_t tokens = x.ne[1];
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || !x.is_contiguous() ||
        !out.is_contiguous() || x.ne[2] != 1 || x.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 ||
        x.ne[0] != groups * k_g || out.ne[0] != groups * n_g || out.ne[1] != tokens) {
        throw std::invalid_argument("linear_grouped: tensor shape/dtype mismatch");
    }
    auto scope    = workspace.scope();
    Tensor x_sub  = workspace.alloc(DType::BF16, {k_g, tokens});
    Tensor o_sub  = workspace.alloc(DType::BF16, {n_g, tokens});
    auto* x_bytes = static_cast<const std::byte*>(x.data);
    auto* o_bytes = static_cast<std::byte*>(out.data);
    for (std::int32_t g = 0; g < groups; ++g) {
        const Weight& w = weights[g];
        if (w.qtype != qtype || w.n != n_g || w.k != k_g) {
            throw std::invalid_argument("linear_grouped: inconsistent group weights");
        }
        cudaMemcpy2DAsync(x_sub.data, static_cast<std::size_t>(k_g) * 2,
                          x_bytes + static_cast<std::size_t>(g * k_g) * 2,
                          static_cast<std::size_t>(groups * k_g) * 2,
                          static_cast<std::size_t>(k_g) * 2, tokens, cudaMemcpyDeviceToDevice,
                          stream);
        linear(x_sub, w, o_sub, policy, workspace, stream, routes);
        cudaMemcpy2DAsync(o_bytes + static_cast<std::size_t>(g * n_g) * 2,
                          static_cast<std::size_t>(groups * n_g) * 2, o_sub.data,
                          static_cast<std::size_t>(n_g) * 2, static_cast<std::size_t>(n_g) * 2,
                          tokens, cudaMemcpyDeviceToDevice, stream);
    }
}

} // namespace infernix::ops
