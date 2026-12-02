// Qwen3.8-Flash-Next shared expert gate and up projection, row-scaled FP8 with BF16 activations (W8A16,
// recipe C). Selected by bench/ops/fp8_flash_next_sweep.cu on the RTX 5090; the GEMV and SIMT routes
// through T = 8 both reduce a column as 16 values per lane in one accumulator chain, so a column has
// the same bits at every width (design §17.4).
#include "ops/linear/fp8/fp8_shapes.h"
#include "ops/linear/fp8/fp8_launch.cuh"
#include "ops/linear/fp8/fp8_a8_pair_tma_mma.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry   = Fp8Geometry<1280, 2560>;
using TmaT64R256 = Fp8A16TmaMmaSchedule<64, 256, 2, 8, 2, 1>;

void launch_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 16)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<16, 8, 2>, pdl::Dependency::Programmatic>(
            x, weight, out, stream);
    if (tokens <= 24)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<32, 8, 2>, pdl::Dependency::Programmatic>(
            x, weight, out, stream);
    if (tokens <= 96)
        return fp8_linear_a16_sliced_k<Geometry, Fp8SlicedInstance<32, 4, 2>, pdl::Dependency::Programmatic>(
            x, weight, out, stream);
    if (tokens <= 256) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT32R64S3>(x, weight, out, stream);
    if (tokens <= 512) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT32R128>(x, weight, out, stream);
    if (tokens <= 768) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT32R64S3>(x, weight, out, stream);
    if (tokens <= 1024) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT64R128>(x, weight, out, stream);
    if (tokens <= 1536) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT32R64S3>(x, weight, out, stream);
    if (tokens <= 2048) return fp8_linear_a16_tma<Geometry, TmaT64R256>(x, weight, out, stream);
    if (tokens <= 3072) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT64R128>(x, weight, out, stream);
    fp8_linear_a16_tma<Geometry, TmaT64R256>(x, weight, out, stream);
}

bool launch_a16_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 16) {
        fp8_linear_a16_sliced_k_rows<Geometry, Fp8SlicedInstance<16, 8, 2>, pdl::Dependency::Programmatic>(
            x, weight, parts, stream);
        return true;
    }
    if (tokens <= 24) {
        fp8_linear_a16_sliced_k_rows<Geometry, Fp8SlicedInstance<32, 8, 2>, pdl::Dependency::Programmatic>(
            x, weight, parts, stream);
        return true;
    }
    if (tokens <= 96) {
        fp8_linear_a16_sliced_k_rows<Geometry, Fp8SlicedInstance<32, 4, 2>, pdl::Dependency::Programmatic>(
            x, weight, parts, stream);
        return true;
    }
    return false;
}

// No single-term A8 route: the checkpoint is weight-only, served with BF16 activations. The
// fp8-a8-pair fast path carries them as two E4M3 terms from T = 1025.
bool uses_a8(std::int32_t, std::int32_t) { return false; }
// The pair route's admission sweep, faster beyond T=1024 and slower below, is in RESEARCH_NOTES.md,
// "Flash-Next FP8 pair-route admission".
constexpr std::int32_t kPairMinTokens = 1025;

// A16ColumnInvariant: the tensor-core tiles at every T. Each accumulates an output as one FP32 chain
// of k16 MMA steps in K order and applies the row scale once, so a column's bits do not depend on the
// tile, the call's width or the column's place in it; at or below 96 columns, where the A16 route
// takes the CUDA-core or sliced-K reductions, the 32-column tile runs with its unused columns masked.
void launch_invariant(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] <= 16) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT16R64>(x, weight, out, stream);
    if (x.ne[1] <= 96) return fp8_linear_a16_tma<Geometry, Fp8A16TmaT32R64S3>(x, weight, out, stream);
    launch_a16(x, weight, out, stream);
}
} // namespace

const Fp8LinearShape kFp8N1280K2560{1280,    2560, launch_a16, nullptr, uses_a8, nullptr,
                                    launch_invariant, launch_fp8_a8_pair<Geometry>, kPairMinTokens,
                                    launch_fp8_a8_pair_rows<Geometry>, launch_a16_rows};
} // namespace infernix::ops::detail
