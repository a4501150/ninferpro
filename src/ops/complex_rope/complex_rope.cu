#include "infernix/ops/complex_rope.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::ops {

ComplexRopeTable prepare_complex_rope(int rotary_dim, float theta, float factor,
                                      std::int32_t original_max_positions, float beta_fast,
                                      float beta_slow) {
    if (rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > 256) {
        throw std::invalid_argument("complex_rope: invalid rotary dimension");
    }
    if (!(theta > 0.0F) || !std::isfinite(theta)) {
        throw std::invalid_argument("complex_rope: theta must be positive and finite");
    }
    if (original_max_positions > 0 && (!(factor > 0.0F) || !std::isfinite(factor))) {
        throw std::invalid_argument("complex_rope: factor must be positive and finite");
    }
    ComplexRopeTable table;
    table.rotary_dim = rotary_dim;
    table.pairs      = rotary_dim / 2;
    if (table.pairs > 128) {
        throw std::invalid_argument("complex_rope: rotary dimension exceeds table");
    }
    const double dim  = static_cast<double>(rotary_dim);
    const double base = static_cast<double>(theta);
    std::vector<double> freq(static_cast<std::size_t>(table.pairs));
    for (int i = 0; i < table.pairs; ++i) {
        freq[static_cast<std::size_t>(i)] =
            1.0 / std::pow(base, static_cast<double>(2 * i) / dim);
    }
    if (original_max_positions > 0) {
        const auto corrected = [&](double rotations) {
            return dim *
                   std::log(static_cast<double>(original_max_positions) / (rotations * 2.0 * M_PI)) /
                   (2.0 * std::log(base));
        };
        const int low      = std::max(static_cast<int>(std::floor(corrected(beta_fast))), 0);
        const int high     = std::min(static_cast<int>(std::ceil(corrected(beta_slow))), rotary_dim - 1);
        const double denom = std::max(static_cast<double>(high - low), 1.0e-3);
        for (int i = 0; i < table.pairs; ++i) {
            double ramp         = (static_cast<double>(i) - low) / denom;
            ramp                = std::min(std::max(ramp, 0.0), 1.0);
            const double smooth = 1.0 - ramp;
            freq[static_cast<std::size_t>(i)] =
                freq[static_cast<std::size_t>(i)] / factor * (1.0 - smooth) +
                freq[static_cast<std::size_t>(i)] * smooth;
        }
    }
    for (int i = 0; i < table.pairs; ++i) {
        table.inv_freq[i] = static_cast<float>(freq[static_cast<std::size_t>(i)]);
    }
    return table;
}

namespace {

__nv_bfloat16* check_bf16(const Tensor& t, const char* name) {
    if (t.data == nullptr || t.dtype != DType::BF16 || !t.is_contiguous() || t.ne[2] != 1 ||
        t.ne[3] != 1 || t.ne[0] <= 0 || t.ne[1] <= 0) {
        throw std::invalid_argument(std::string("complex_rope: invalid ") + name);
    }
    return static_cast<__nv_bfloat16*>(t.data);
}

// Pass ComplexRopeTable by value (520 B in GPU constant parameter memory — never a raw host
// pointer). Computes sincosf once per (token, pair) and reuses (c, s) across up to kHeadsPerBlock
// heads using 32-bit aligned __nv_bfloat162 loads/stores when head_dim is even.
template <bool AlignedPair>
__global__ __launch_bounds__(128) void complex_rope_kernel(
    __nv_bfloat16* __restrict__ x, const std::int32_t* __restrict__ positions, int heads,
    int head_dim, ComplexRopeTable table, int columns, int heads_per_block, int inverse) {
    const int pair = static_cast<int>(threadIdx.x);
    if (pair >= table.pairs) { return; }
    const int t = static_cast<int>(blockIdx.x);
    if (t >= columns) { return; }

    const int h0 = static_cast<int>(blockIdx.y) * heads_per_block;
    const int h1 = min(h0 + heads_per_block, heads);

    const float p     = static_cast<float>(positions[t]);
    const float angle = p * table.inv_freq[pair];
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    const float c = cosine;
    const float s = inverse ? -sine : sine;

    const std::size_t col_base = static_cast<std::size_t>(t) * heads * head_dim;
    const int tail_off         = (head_dim - table.rotary_dim) + (pair << 1);

    for (int h = h0; h < h1; ++h) {
        const std::size_t i0 = col_base + static_cast<std::size_t>(h) * head_dim + tail_off;
        if constexpr (AlignedPair) {
            auto* pair_ptr   = reinterpret_cast<__nv_bfloat162*>(x + i0);
            const float2 ab  = __bfloat1622float2(*pair_ptr);
            const float r0   = ab.x * c - ab.y * s;
            const float r1   = ab.x * s + ab.y * c;
            *pair_ptr        = __floats2bfloat162_rn(r0, r1);
        } else {
            const float a = __bfloat162float(x[i0]);
            const float b = __bfloat162float(x[i0 + 1]);
            x[i0]         = __float2bfloat16_rn(a * c - b * s);
            x[i0 + 1]     = __float2bfloat16_rn(a * s + b * c);
        }
    }
}

} // namespace

void complex_rope(const Tensor& tensor, const Tensor& positions, int heads, int head_dim,
                  const ComplexRopeTable& table, bool inverse, cudaStream_t stream) {
    auto* data = check_bf16(tensor, "x");
    if (heads <= 0 || head_dim <= 0 || tensor.ne[0] != heads * head_dim) {
        throw std::invalid_argument("complex_rope: x shape differs from heads*head_dim");
    }
    if (table.rotary_dim <= 0 || table.rotary_dim > head_dim ||
        table.pairs != table.rotary_dim / 2) {
        throw std::invalid_argument("complex_rope: table does not fit head dimension");
    }
    if (positions.data == nullptr || positions.dtype != DType::I32 || !positions.is_contiguous() ||
        positions.ne[0] != tensor.ne[1] || positions.ne[1] != 1 || positions.ne[2] != 1 ||
        positions.ne[3] != 1) {
        throw std::invalid_argument("complex_rope: positions must be contiguous I32 [T]");
    }
    const int columns = tensor.ne[1];
    if (columns <= 0) { return; }

    // Choose block size as next warp multiple >= pairs (32 for rotary_dim=64) and partition heads
    // across blockIdx.y so decode (columns=1..8, heads=64) exposes ample CTA parallelism while
    // still amortizing sincosf across 8 heads per CTA.
    const int block           = ((table.pairs + 31) / 32) * 32;
    const int heads_per_block = (heads >= 8) ? 8 : heads;
    const int head_blocks     = (heads + heads_per_block - 1) / heads_per_block;
    const dim3 grid(columns, head_blocks);
    const bool aligned_pair =
        ((head_dim & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(data) & 3u) == 0u);

    if (aligned_pair) {
        complex_rope_kernel<true><<<grid, block, 0, stream>>>(
            data, static_cast<const std::int32_t*>(positions.data), heads, head_dim, table, columns,
            heads_per_block, inverse ? 1 : 0);
    } else {
        complex_rope_kernel<false><<<grid, block, 0, stream>>>(
            data, static_cast<const std::int32_t*>(positions.data), heads, head_dim, table, columns,
            heads_per_block, inverse ? 1 : 0);
    }

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("complex_rope: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
