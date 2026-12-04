#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q5/q5_shapes.h"
#include <stdexcept>

namespace infernix::ops::detail {

namespace {
Q5Launch select_q5_generic(std::int32_t t) {
    if (t <= 4) return launch_q5_a16_direct_r2_t4_w2_g8_b4;
    if (t <= 16) return launch_q5_a16_sliced_r16_t16_w4_s2;
    if (t <= 32) return launch_q5_a16_sliced_r32_t32_w4_s2;
    if (t <= 64) return launch_q5_a16_sliced_r32_t64_w2_s1;
    return launch_q5_a16_mma_r64_t128;
}
} // namespace

Q5Launch select_q5_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q5 linear: T must be positive");
    if (n <= 0 || k <= 0) throw std::invalid_argument("q5 linear: unsupported shape");
    for (std::size_t s = 0; s < q5_linear_shape_set_count; ++s) {
        const auto& set = q5_linear_shape_sets[s];
        for (std::size_t i = 0; i < *set.count; ++i) {
            const Q5ShapeEntry& entry = set.rows[i];
            if (entry.n == n && entry.k == k) return entry.select(t);
        }
    }
    return select_q5_generic(t);
}

Q5Launch select_q5_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("q5 linear: unsupported policy");
    return select_q5_a16_launch(n, k, t);
}

void q5_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q5_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace infernix::ops::detail
