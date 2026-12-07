// General runtime-shape NVFP4 linear fallback (kStaticK = 0) for any (N, K) not specialized in a
// family's shapes/ table. Tuned family tables are checked first in nvfp4_dispatch.cpp.
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

using GeneralGemvStaged =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;
using GeneralGemvDirect =
    Nvfp4A16GemvSchedule<8, 2, 16, 4, Nvfp4ScaleAccess::Direct, Nvfp4CodeCache::Default, 2>;
using GeneralGemvV8Staged =
    Nvfp4A16GemvSchedule<8, 2, 8, 4, Nvfp4ScaleAccess::StagedRaw, Nvfp4CodeCache::Default, 2>;

using T32R64            = Nvfp4A4MmaSchedule<32, 64, 256, 2, 4, 2, 2>;
using T32R128           = Nvfp4A4MmaSchedule<32, 128, 256, 2, 4, 2, 1>;
using T64R128           = Nvfp4A4MmaSchedule<64, 128, 256, 4, 2, 2, 1>;
using T64R128Wide       = Nvfp4A4MmaSchedule<64, 128, 256, 4, 4, 2, 1>;
using T128R128Pipelined = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 2, 1>;
using T128R128Resident  = Nvfp4A4MmaSchedule<128, 128, 256, 4, 2, 1, 2>;

template <class Schedule>
void launch_a4_mma_general(const Weight& w, Tensor& y, Nvfp4A4Workspace workspace, int tokens,
                           cudaStream_t stream) {
    launch_nvfp4_a4_mma<Schedule>(nvfp4_a4_operands(w, workspace, tokens, Nvfp4ScaleLayout::RowMajor),
                                  LinearBf16Output{static_cast<__nv_bfloat16*>(y.data), w.n},
                                  LinearIdentityEpilogue{}, stream, {},
                                  pdl::Dependency::Programmatic);
}

// Hardware-occupancy A4 tile choice: wide N (>= 24576, >= 192 CTAs at R128) fills SM120 in one
// row wave so R128 and early TMA win; narrow N (< 12288) uses R64 longer for 2x CTA count along N.
Nvfp4A4Route select_general_a4(std::int32_t n, std::int32_t tokens) {
    if (n >= 24576) {
        if (tokens >= 256) return nvfp4_a4_tma_general_route<Nvfp4ScaleLayout::Tiled256>();
        if (tokens <= 32) return {launch_a4_mma_general<T32R128>, Nvfp4ScaleLayout::RowMajor, true};
        if (tokens <= 64)
            return {launch_a4_mma_general<T64R128Wide>, Nvfp4ScaleLayout::RowMajor, true};
        if (tokens <= 128)
            return {launch_a4_mma_general<T128R128Pipelined>, Nvfp4ScaleLayout::RowMajor, true};
        return {launch_a4_mma_general<T128R128Resident>, Nvfp4ScaleLayout::RowMajor, true};
    }
    if (n < 12288) {
        if (tokens >= 1024) return nvfp4_a4_tma_general_route<Nvfp4ScaleLayout::Tiled256>();
        if (tokens <= 64) return {launch_a4_mma_general<T32R64>, Nvfp4ScaleLayout::RowMajor, true};
        if (tokens <= 128) return {launch_a4_mma_general<T32R128>, Nvfp4ScaleLayout::RowMajor, true};
        if (tokens <= 192) return {launch_a4_mma_general<T64R128>, Nvfp4ScaleLayout::RowMajor, true};
        if (tokens <= 384)
            return {launch_a4_mma_general<T128R128Resident>, Nvfp4ScaleLayout::RowMajor, true};
        return {launch_a4_mma_general<T128R128Pipelined>, Nvfp4ScaleLayout::RowMajor, true};
    }
    if (tokens >= 512) return nvfp4_a4_tma_general_route<Nvfp4ScaleLayout::Tiled256>();
    if (tokens <= 32) return {launch_a4_mma_general<T32R64>, Nvfp4ScaleLayout::RowMajor, true};
    if (tokens <= 96) return {launch_a4_mma_general<T32R128>, Nvfp4ScaleLayout::RowMajor, true};
    if (tokens <= 128)
        return {launch_a4_mma_general<T128R128Pipelined>, Nvfp4ScaleLayout::RowMajor, true};
    if (tokens <= 192) return {launch_a4_mma_general<T64R128>, Nvfp4ScaleLayout::RowMajor, true};
    return {launch_a4_mma_general<T128R128Resident>, Nvfp4ScaleLayout::RowMajor, true};
}

} // namespace

void nvfp4_general_launch_a16(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    const std::int32_t n      = weight.n;
    const std::int32_t k      = weight.k;
    const std::int32_t tokens = x.ne[1];
    const Nvfp4A16Operands p  = nvfp4_a16_operands(x, weight);
    const LinearBf16Output y{static_cast<__nv_bfloat16*>(out.data), n};
    const LinearIdentityEpilogue ep{};

    if (tokens == 1 && (n % 16) == 0) {
        if ((k % 512) == 0) {
            if (static_cast<std::size_t>(GeneralGemvStaged::kBlockRows) * (k / 16) <= 48 * 1024) {
                launch_nvfp4_a16_gemv<GeneralGemvStaged>(p, y, ep, stream);
            } else {
                launch_nvfp4_a16_gemv<GeneralGemvDirect>(p, y, ep, stream);
            }
            return;
        }
        if ((k % 256) == 0 &&
            static_cast<std::size_t>(GeneralGemvV8Staged::kBlockRows) * (k / 16) <= 48 * 1024) {
            launch_nvfp4_a16_gemv<GeneralGemvV8Staged>(p, y, ep, stream);
            return;
        }
    }

    if (tokens <= 8 && (k % 512) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<8, 8, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 16 && (k % 512) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<16, 8, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 24 && (k % 512) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<32, 8, 1>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 32 && (k % 512) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<32, 8, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 16 && (k % 256) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<16, 4, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 32 && (k % 256) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<32, 4, 1>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 32 && (k % 128) == 0) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4SlicedInstance<32, 2, 1>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 64) {
        launch_nvfp4_a16_mma<Nvfp4A16MmaSchedule<64, 64, 64, 32, 16, 2, 2>>(p, y, ep, stream);
        return;
    }
    if (tokens <= 96 && (k % 128) == 0) {
        launch_nvfp4_a16_mma<Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>(p, y, ep, stream);
        return;
    }
    launch_nvfp4_a16_mma<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>(p, y, ep, stream);
}

bool nvfp4_general_uses_a4(std::int32_t n, std::int32_t k, std::int32_t /*min_tokens*/,
                           std::int32_t max_tokens) {
    return max_tokens >= 17 && (n % 128) == 0 && (k % 256) == 0 && k >= 512;
}

void nvfp4_general_launch_a4(const Tensor& x, const Weight& weight, Tensor& out,
                             Nvfp4A4Workspace scratch, cudaStream_t stream) {
    const Nvfp4A4Route route = select_general_a4(weight.n, x.ne[1]);
    launch_nvfp4_a4_quantize(x, weight, scratch, route.scales, stream, route.reciprocal_quantize);
    route.launch(weight, out, scratch, x.ne[1], stream);
}

} // namespace infernix::ops::detail
