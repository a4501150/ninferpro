#include "ops/linear/group/linear_group.h"

#include "ops/common/blocks.cuh"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_operands.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_skinny.cuh"

#include <cstdint>

namespace infernix::ops::detail {
namespace {

// Any two BF16 projections whose own route is the skinny GEMV (T <= 8, 16-byte aligned, K % 8 == 0):
// both run side by side in one composed launch, each keeping its exact bits and writing directly to
// its row parts without a split kernel.
bool bf16_skinny_pair(const Tensor& x, const Weight& first, const LinearBf16RowParts& first_parts,
                      LinearRoutes first_routes, const Weight& second,
                      const LinearBf16RowParts& second_parts, LinearRoutes second_routes,
                      LinearPolicy policy, cudaStream_t stream) {
    if (first.qtype != QType::BF16 || second.qtype != QType::BF16) return false;
    const std::int32_t T = x.ne[1];
    if (select_bf16_launch(first.n, first.k, T, policy, first_routes) != select_bf16_general_launch(T) ||
        select_bf16_launch(second.n, second.k, T, policy, second_routes) != select_bf16_general_launch(T)) {
        return false;
    }
    const Bf16A16Operands p = bf16_a16_operands(x, first);
    const Bf16A16Operands q = bf16_a16_operands(x, second);
    const auto aligned      = [](const void* ptr) { return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0; };
    if (!aligned(p.x) || !aligned(p.weight) || !aligned(q.weight) || p.k % 8 || q.k % 8) return false;
    const auto launch = [&]<int Tokens>() {
        using Skinny = Bf16SkinnyGemvBlock<Tokens, kBf16SkinnyWarps, kBf16SkinnyRowsPerWarp, 0, LinearBf16RowParts>;
        blocks::launch_composed(stream, Skinny{p.x, p.weight, first_parts, p.rows, p.k},
                                Skinny{q.x, q.weight, second_parts, q.rows, q.k});
    };
    switch (T) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    case 7: launch.template operator()<7>(); break;
    default: launch.template operator()<8>(); break;
    }
    return true;
}

} // namespace

bool linear_group_composed(const Tensor& x, const Weight& first, const LinearBf16RowParts& first_parts,
                           LinearRoutes first_routes, const Weight& second,
                           const LinearBf16RowParts& second_parts, LinearRoutes second_routes,
                           LinearPolicy policy, cudaStream_t stream) {
    if (policy != LinearPolicy::A16Only) return false;
    const std::int32_t tokens = x.ne[1];
    for (std::size_t s = 0; s < linear_group_composition_set_count; ++s) {
        const auto& set = linear_group_composition_sets[s];
        if (set.rows == nullptr || set.count == nullptr) continue;
        for (std::size_t i = 0; i < *set.count; ++i) {
            const LinearGroupCompositionEntry& entry = set.rows[i];
            if (entry.first_qtype == first.qtype && entry.first_n == first.n && entry.first_k == first.k &&
                entry.second_qtype == second.qtype && entry.second_n == second.n && entry.second_k == second.k &&
                tokens <= entry.max_tokens && entry.compose != nullptr) {
                return entry.compose(x, first, first_parts, first_routes, second, second_parts, second_routes,
                                     policy, stream);
            }
        }
    }
    if (tokens > 8) return false;
    return bf16_skinny_pair(x, first, first_parts, first_routes, second, second_parts, second_routes, policy, stream);
}

} // namespace infernix::ops::detail
