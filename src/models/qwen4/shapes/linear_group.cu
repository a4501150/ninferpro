// Qwen4 (Qwen3.8-Flash-Next) composed linear_group pairs: each entry composes two independent
// decode-width projections of one input into one PDL kernel launch via blocks::launch_composed.
#include "models/qwen4/shapes/decode_routes.cuh"
#include "models/qwen4/shapes/shapes.h"
#include "ops/common/blocks.cuh"
#include "ops/linear/bf16/bf16_a16_gemv.cuh"
#include "ops/linear/bf16/bf16_a16_simt.cuh"
#include "ops/linear/bf16/bf16_operands.h"
#include "ops/linear/bf16/bf16_skinny.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/fp8/fp8_operands.h"
#include "ops/linear/fp_a16/a16_sliced_k_mma.cuh"

#include <cstdint>
#include <stdexcept>

namespace infernix::models::qwen4 {
namespace {

using namespace ops::detail;

template <class Schedule>
auto fp8_sliced_k_2560(const Tensor& x, const Weight& w, const LinearBf16RowParts& parts) {
    using Instance         = Fp8ScheduleInstance<Schedule, 2560>;
    const Fp8A16Operands p = fp8_a16_operands(x, w);
    validate_fp8_operands<Instance>(p);
    if (p.rows % Instance::kBlockRows || p.k % Instance::kBlockK || p.tokens > Instance::kBlockTokens) {
        throw std::invalid_argument("FP8 sliced-K block requires complete row/K tiles and T <= tile");
    }
    return FpA16SlicedKBlock<Fp8A16Format, Instance, LinearBf16RowParts, LinearIdentityEpilogue, Fp8IdentityRows>{
        p, parts, {}, {}};
}

// GDN input: q/k/v/z [16384, 2560] (row-FP8) beside a/b [96, 2560] (BF16).
// Both sides use 128 threads so the composed launch pays neither dead warps nor extra SMEM.
bool compose_gdn_input(const Tensor& x, const Weight& qkvz, const LinearBf16RowParts& qkvz_parts,
                       ops::LinearRoutes /*first_routes*/, const Weight& ab,
                       const LinearBf16RowParts& ab_parts, ops::LinearRoutes /*second_routes*/,
                       ops::LinearPolicy /*policy*/, cudaStream_t stream) {
    const Bf16A16Operands q = bf16_a16_operands(x, ab);
    if (x.ne[1] == 1) {
        validate_bf16_operands<Bf16N96K2560Gemv>(q);
        ops::blocks::launch_composed(
            stream, fp8_sliced_k_2560<Fp8N16384K2560Decode>(x, qkvz, qkvz_parts),
            Bf16A16GemvBlock<Bf16N96K2560Gemv, LinearBf16RowParts, LinearIdentityEpilogue>{
                q.x, q.weight, ab_parts, {}, q.rows, q.k});
        return true;
    }
    using Simt = Bf16N96K2560Simt4W;
    validate_bf16_operands<Simt>(q);
    if (q.rows % Simt::kBlockRows) return false;
    ops::blocks::launch_composed(
        stream, fp8_sliced_k_2560<Fp8N16384K2560Decode>(x, qkvz, qkvz_parts),
        Bf16A16SimtBlock<Simt, LinearBf16RowParts, LinearIdentityEpilogue>{
            q.x, q.weight, ab_parts, {}, q.rows, q.k, q.tokens});
    return true;
}

// Attention input: q/gate/k/v [13312, 2560] (row-FP8) beside QSA index [640, 2560] (BF16).
// 4-warp skinny GEMV for T <= 8 matches qkvg's 128 threads; for T = 9..16 both sides run as
// separate PDL direct-row-parts launches so the index MMA's 24 KiB SMEM does not halve qkvg occupancy.
bool compose_attention_input(const Tensor& x, const Weight& qkvg, const LinearBf16RowParts& qkvg_parts,
                             ops::LinearRoutes /*first_routes*/, const Weight& index,
                             const LinearBf16RowParts& index_parts, ops::LinearRoutes /*second_routes*/,
                             ops::LinearPolicy /*policy*/, cudaStream_t stream) {
    if (x.ne[1] > 8) return false;
    const Bf16A16Operands q = bf16_a16_operands(x, index);
    const auto aligned      = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    if (!aligned(q.x) || !aligned(q.weight) || q.k % 8) return false;
    const auto launch = [&]<int Tokens>() {
        using Skinny = Bf16SkinnyGemvBlock<Tokens, 4, kBf16SkinnyRowsPerWarp, 0, LinearBf16RowParts>;
        const Skinny skinny{q.x, q.weight, index_parts, q.rows, q.k};
        ops::blocks::launch_composed(stream, fp8_sliced_k_2560<Fp8N13312K2560Decode>(x, qkvg, qkvg_parts),
                                     skinny);
    };
    switch (x.ne[1]) {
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

const ops::detail::LinearGroupCompositionEntry linear_group_compositions[] = {
    {QType::FP8_E4M3FN_ROW_BF16, 16384, 2560, QType::BF16, 96, 2560, 16, compose_gdn_input},
    {QType::FP8_E4M3FN_ROW_BF16, 13312, 2560, QType::BF16, 640, 2560, 8, compose_attention_input},
};
const std::size_t linear_group_compositions_count =
    sizeof(linear_group_compositions) / sizeof(linear_group_compositions[0]);

} // namespace infernix::models::qwen4
