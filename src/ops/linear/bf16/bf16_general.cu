#include "ops/linear/bf16/bf16_general.cuh"
#include "core/device.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_skinny.cuh"
#include "ops/linear/bf16/bf16_decode_routes.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kSkinnyMaxTokens = 8;

constexpr std::int32_t kSkinnySmallNRows    = 256;
constexpr std::int32_t kSkinnySmallNPreload = 16; // chunks per lane: K <= 4096

template <int Tokens>
void bf16_skinny_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (weight.n <= kSkinnySmallNRows && weight.k <= 8 * 32 * kSkinnySmallNPreload) {
        launch_bf16_skinny_gemv<Tokens, 2, 1, kSkinnySmallNPreload>(x, weight, out, stream);
    } else {
        launch_bf16_skinny_gemv<Tokens, kBf16SkinnyWarps, kBf16SkinnyRowsPerWarp, 0>(x, weight, out, stream);
    }
}

template <int Tokens>
void bf16_skinny_gemv_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts,
                           cudaStream_t stream) {
    if (weight.n <= kSkinnySmallNRows && weight.k <= 8 * 32 * kSkinnySmallNPreload) {
        launch_bf16_skinny_gemv_rows<Tokens, 2, 1, kSkinnySmallNPreload>(x, weight, parts, stream);
    } else {
        launch_bf16_skinny_gemv_rows<Tokens, kBf16SkinnyWarps, kBf16SkinnyRowsPerWarp, 0>(x, weight, parts, stream);
    }
}

void bf16_skinny_dispatch(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 1: return bf16_skinny_gemv<1>(x, weight, out, stream);
    case 2: return bf16_skinny_gemv<2>(x, weight, out, stream);
    case 3: return bf16_skinny_gemv<3>(x, weight, out, stream);
    case 4: return bf16_skinny_gemv<4>(x, weight, out, stream);
    case 5: return bf16_skinny_gemv<5>(x, weight, out, stream);
    case 6: return bf16_skinny_gemv<6>(x, weight, out, stream);
    case 7: return bf16_skinny_gemv<7>(x, weight, out, stream);
    default: return bf16_skinny_gemv<8>(x, weight, out, stream);
    }
}

void bf16_skinny_dispatch_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts,
                               cudaStream_t stream) {
    switch (x.ne[1]) {
    case 1: return bf16_skinny_gemv_rows<1>(x, weight, parts, stream);
    case 2: return bf16_skinny_gemv_rows<2>(x, weight, parts, stream);
    case 3: return bf16_skinny_gemv_rows<3>(x, weight, parts, stream);
    case 4: return bf16_skinny_gemv_rows<4>(x, weight, parts, stream);
    case 5: return bf16_skinny_gemv_rows<5>(x, weight, parts, stream);
    case 6: return bf16_skinny_gemv_rows<6>(x, weight, parts, stream);
    case 7: return bf16_skinny_gemv_rows<7>(x, weight, parts, stream);
    default: return bf16_skinny_gemv_rows<8>(x, weight, parts, stream);
    }
}

// Runtime-shape bf16 GEMM used for every linear projection the specialised bf16 kernels do not
// tile. x is [tokens, k], weight is [n, k] row-major, and out is [tokens, n] token-major, matching
// the contiguous layout the specialised kernels produce.
void bf16_general_gemm(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const std::int32_t N = weight.n;
    const std::int32_t K = weight.k;
    const std::int32_t T = x.ne[1];
    const dim3 grid(static_cast<unsigned>((N + kTileN - 1) / kTileN),
                    static_cast<unsigned>((T + kTileT - 1) / kTileT));
    bf16_general_gemm_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.qdata),
        static_cast<__nv_bfloat16*>(out.data), N, K, T);
    CUDA_CHECK(cudaGetLastError());
}

// Calls up to this many tokens (decode and verification rounds) run the skinny kernel in chunks of
// kSkinnyMaxTokens; the chunks after the first read the weight from L2, which the unchunked general
// GEMM's cost at verification-round widths made necessary (linear-tuning.md holds the measurement).
constexpr std::int32_t kSkinnyChunkedMaxTokens = 64;

// Decode-sized calls stream each weight row once when the rows can be read in 16-byte chunks.
void bf16_general_small(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const bool vector = weight.k % 8 == 0 && reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    if (!vector) {
        bf16_general_gemm(x, weight, out, stream);
        return;
    }
    const std::int32_t T = x.ne[1];
    for (std::int32_t t0 = 0; t0 < T; t0 += kSkinnyMaxTokens) {
        const std::int32_t n = std::min(kSkinnyMaxTokens, T - t0);
        const Tensor xs(static_cast<__nv_bfloat16*>(x.data) + static_cast<std::size_t>(t0) * weight.k, DType::BF16,
                        {weight.k, n});
        Tensor os(static_cast<__nv_bfloat16*>(out.data) + static_cast<std::size_t>(t0) * weight.n, DType::BF16,
                  {weight.n, n});
        bf16_skinny_dispatch(xs, weight, os, stream);
    }
}

} // namespace

[[nodiscard]] Bf16Launch select_bf16_general_launch(std::int32_t tokens) {
    return tokens <= kSkinnyChunkedMaxTokens ? &bf16_general_small : &bf16_general_gemm;
}

bool bf16_general_small_rows(const Tensor& x, const Weight& weight, const LinearBf16RowParts& parts,
                             cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    const bool vector    = T <= kSkinnyChunkedMaxTokens && weight.k % 8 == 0 &&
                        reinterpret_cast<std::uintptr_t>(weight.qdata) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    if (!vector) { return false; }
    for (std::int32_t t0 = 0; t0 < T; t0 += kSkinnyMaxTokens) {
        const std::int32_t n = std::min(kSkinnyMaxTokens, T - t0);
        const Tensor xs(static_cast<__nv_bfloat16*>(x.data) + static_cast<std::size_t>(t0) * weight.k, DType::BF16,
                        {weight.k, n});
        LinearBf16RowParts slice = parts;
        std::int32_t begin       = 0;
        for (int i = 0; i < LinearBf16RowParts::kMaxParts; ++i) {
            const std::int32_t rows = slice.end[i] - begin;
            if (rows > 0) { slice.data[i] += static_cast<std::size_t>(t0) * rows; }
            begin = slice.end[i];
        }
        bf16_skinny_dispatch_rows(xs, weight, slice, stream);
    }
    return true;
}

} // namespace infernix::ops::detail
