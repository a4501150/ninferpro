// General runtime-shape FP8 linear fallback (kStaticK = 0) for any (N, K) not specialized in a
// family's shapes/ table. Tuned family tables are checked first in fp8_dispatch.cpp.
#include "ops/linear/fp8/fp8_a8_tma_mma.cuh"
#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/linear/fp8/fp8_shapes.h"
#include "ops/linear/fp8/fp8_template_launch.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

using GeneralGemv  = Fp8A16GemvSchedule<4, 4, 16, 4, Fp8CodeCache::Default, 1, 1>;
using GeneralSl16  = Fp8A16SlicedKMmaSchedule<4, 16, 7, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, 1>;
using Tma64x128    = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 1>;
using Tma128x128   = Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>;
using Tma192x128   = Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>;
using Bulk         = Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

} // namespace

void fp8_general_launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t n      = weight.n;
    const std::int32_t k      = weight.k;
    const std::int32_t tokens = x.ne[1];
    const Fp8A16Operands p    = fp8_a16_operands(x, weight);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), n};
    const LinearIdentityEpilogue ep{};

    if (n % 32 != 0 || k % 64 != 0) {
        throw std::invalid_argument("fp8 linear: general route requires N%32=0 and K%64=0");
    }
    if (tokens == 1 && (k % 512) == 0) {
        launch_fp8_a16_gemv<GeneralGemv>(p, y, ep, stream);
        return;
    }
    if (tokens <= 16 && (k % 256) == 0) {
        launch_fp8_a16_sliced_k_mma<GeneralSl16>(p, y, ep, stream);
        return;
    }
    if (tokens <= 24 && (k % 512) == 0) {
        launch_fp8_a16_sliced_k_mma<Fp8SlicedInstance<32, 8, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 32 && (k % 256) == 0) {
        launch_fp8_a16_sliced_k_mma<Fp8SlicedInstance<32, 4, 1>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 32 && (k % 128) == 0) {
        launch_fp8_a16_sliced_k_mma<Fp8SlicedInstance<32, 2, 1>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 64 && (k % 128) == 0) {
        launch_fp8_a16_mma<Fp8A16MmaSchedule<32, 64, 128, 32, 16, 2, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 96 && (n % 64) == 0 && (k % 128) == 0) {
        launch_fp8_a16_mma<Fp8A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>(p, y, ep, stream);
        return;
    }
    if ((n % 64) == 0) {
        launch_fp8_a16_mma<Fp8A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>(p, y, ep, stream);
        return;
    }
    launch_fp8_a16_mma<Fp8A16MmaSchedule<32, 64, 64, 32, 16, 2, 2>>(p, y, ep, stream);
}

bool fp8_general_uses_a8(std::int32_t n, std::int32_t k, std::int32_t /*min_tokens*/,
                         std::int32_t max_tokens) {
    return max_tokens >= 17 && (n % 64) == 0 && (k % 128) == 0 && k >= 384;
}

std::size_t fp8_general_partial_capacity_bytes(std::int32_t n, std::int32_t k,
                                               std::int32_t max_tokens) {
    return (n % 256) == 0 && (k % 128) == 0 && k >= 384 && max_tokens > 256 ? Bulk::kPartialBytes
                                                                            : 0;
}

void fp8_general_launch_a8(const Tensor& x, const Weight& weight, Tensor& out,
                           Fp8A8Workspace scratch, cudaStream_t stream) {
    const std::int32_t n      = weight.n;
    const std::int32_t k      = weight.k;
    const std::int32_t tokens = x.ne[1];
    launch_fp8_a8_quantize(x, weight, scratch, stream);
    const Fp8A8Operands p = fp8_a8_operands(weight, scratch, tokens);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), n};
    const LinearIdentityEpilogue ep{};

    if ((n % 128) != 0) {
        if (tokens <= 32) {
            launch_fp8_a8_mma<Fp8A8T32R64K128>(p, y, ep, stream);
        } else {
            launch_fp8_a8_mma<Fp8A8T64R64K128>(p, y, ep, stream);
        }
        return;
    }
    if (tokens <= 32) {
        launch_fp8_a8_mma<Fp8A8T32R32K128>(p, y, ep, stream);
        return;
    }
    if (tokens <= 64) {
        if ((k % 256) == 0 && k >= 512) {
            launch_fp8_a8_mma<Fp8A8T64R128K256>(p, y, ep, stream);
        } else {
            launch_fp8_a8_mma<Fp8A8T64R128K128>(p, y, ep, stream);
        }
        return;
    }
    if (tokens <= 128) {
        launch_fp8_a8_tma_mma<Tma64x128>(p, y, ep, stream, scratch.partials);
        return;
    }
    if (tokens <= 192) {
        launch_fp8_a8_tma_mma<Tma192x128>(p, y, ep, stream, scratch.partials);
        return;
    }
    if ((n % 256) == 0 && tokens > 256) {
        launch_fp8_a8_tma_mma<Bulk>(p, y, ep, stream, scratch.partials);
        return;
    }
    launch_fp8_a8_tma_mma<Tma128x128>(p, y, ep, stream, scratch.partials);
}

} // namespace infernix::ops::detail
