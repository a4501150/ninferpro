#include "infernix/ops/mhc.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

bool contiguous_bf16(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous() && t.ne[2] == 1 &&
           t.ne[3] == 1 && t.ne[0] > 0 && t.ne[1] > 0;
}

bool contiguous_f32(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous() && t.ne[2] == 1 &&
           t.ne[3] == 1 && t.ne[0] > 0 && t.ne[1] > 0;
}

__host__ __device__ __forceinline__ bool aligned8(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0F / (1.0F + expf(-x)); }

// Vectorized RMS reduction over residual[S*H] + warp-parallel Sinkhorn for S=4 (16 lanes hold
// the 4x4 matrix with 2-shuffle row/col reductions per Sinkhorn iteration).
__global__ __launch_bounds__(256) void mix_projected_kernel(
    const bf16* __restrict__ residual, int streams, int hidden,
    const float* __restrict__ projected, const float* __restrict__ base,
    const float* __restrict__ scale, int columns, int sinkhorn_iters, float eps_norm, float eps,
    float* __restrict__ pre_out, float* __restrict__ post, float* __restrict__ comb) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= columns) {
        pdl::enter();
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rows = (2 + streams) * streams;
    const int width = streams * hidden;

    const bf16* col_ptr = residual + static_cast<std::size_t>(t) * width;
    float sum_sq        = 0.0F;
    if ((width & 7) == 0 && (reinterpret_cast<std::uintptr_t>(col_ptr) & 15u) == 0u) {
        const uint4* p8 = reinterpret_cast<const uint4*>(col_ptr);
        const int w8    = width >> 3;
        for (int i = tid; i < w8; i += 256) {
            const uint4 raw = p8[i];
            const float2 a  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 b  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 c  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 d  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            sum_sq          = fmaf(a.x, a.x, sum_sq);
            sum_sq          = fmaf(a.y, a.y, sum_sq);
            sum_sq          = fmaf(b.x, b.x, sum_sq);
            sum_sq          = fmaf(b.y, b.y, sum_sq);
            sum_sq          = fmaf(c.x, c.x, sum_sq);
            sum_sq          = fmaf(c.y, c.y, sum_sq);
            sum_sq          = fmaf(d.x, d.x, sum_sq);
            sum_sq          = fmaf(d.y, d.y, sum_sq);
        }
    } else if ((width & 3) == 0 && (reinterpret_cast<std::uintptr_t>(col_ptr) & 7u) == 0u) {
        const uint2* p4 = reinterpret_cast<const uint2*>(col_ptr);
        const int w4    = width >> 2;
        for (int i = tid; i < w4; i += 256) {
            const uint2 raw = p4[i];
            const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            sum_sq          = fmaf(lo.x, lo.x, sum_sq);
            sum_sq          = fmaf(lo.y, lo.y, sum_sq);
            sum_sq          = fmaf(hi.x, hi.x, sum_sq);
            sum_sq          = fmaf(hi.y, hi.y, sum_sq);
        }
    } else {
        for (int m = tid; m < width; m += 256) {
            const float v = __bfloat162float(col_ptr[m]);
            sum_sq        = fmaf(v, v, sum_sq);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
    }
    __shared__ float warp_sums[8];
    if (lane == 0) { warp_sums[warp] = sum_sq; }
    __syncthreads();

    // residual is ready before projection_fp32; wait on projected only now so residual RMS overlaps.
    pdl::enter();

    if (warp != 0) { return; }

    float total = (lane < 8) ? warp_sums[lane] : 0.0F;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        total += __shfl_xor_sync(0xFFFFFFFFU, total, off);
    }
    total               = __shfl_sync(0xFFFFFFFFU, total, 0);
    const float inv_rms = rsqrtf(total / static_cast<float>(width) + eps_norm);

    const float* proj_col = projected + static_cast<std::size_t>(t) * rows;

    if (streams == 4) {
        // Lanes 0..3 compute pre/post; lanes 0..15 hold comb[i = lane >> 2][j = lane & 3].
        if (lane < 4) {
            const float f_pre  = proj_col[lane] * inv_rms;
            const float f_post = proj_col[4 + lane] * inv_rms;
            pre_out[static_cast<std::size_t>(t) * 4 + lane] =
                sigmoid_f(f_pre * scale[0] + base[lane]) + eps;
            post[static_cast<std::size_t>(t) * 4 + lane] =
                2.0F * sigmoid_f(f_post * scale[1] + base[4 + lane]);
        }
        const unsigned mask16 = 0x0000FFFFU;
        if (lane < 16) {
            const int i       = lane >> 2;
            const int j       = lane & 3;
            const int idx     = 8 + lane;
            const float logit = proj_col[idx] * inv_rms * scale[2] + base[idx];
            // Row-wise softmax over j in [0..3] (lanes within each group of 4).
            float m = logit;
            m       = fmaxf(m, __shfl_xor_sync(mask16, m, 1));
            m       = fmaxf(m, __shfl_xor_sync(mask16, m, 2));
            float e = expf(logit - m);
            float d = e;
            d += __shfl_xor_sync(mask16, d, 1);
            d += __shfl_xor_sync(mask16, d, 2);
            float c = e / d + eps;

            // Column sum (over i, stride 4 across lanes 0..15).
            float csum = c;
            csum += __shfl_xor_sync(mask16, csum, 4);
            csum += __shfl_xor_sync(mask16, csum, 8);
            c /= (csum + eps);

            for (int it = 1; it < sinkhorn_iters; ++it) {
                float rsum = c;
                rsum += __shfl_xor_sync(mask16, rsum, 1);
                rsum += __shfl_xor_sync(mask16, rsum, 2);
                c /= (rsum + eps);

                float colsum = c;
                colsum += __shfl_xor_sync(mask16, colsum, 4);
                colsum += __shfl_xor_sync(mask16, colsum, 8);
                c /= (colsum + eps);
            }
            // Stored in mhc_update layout: comb[(t*S + j)*S + i] = c[i][j].
            comb[(static_cast<std::size_t>(t) * 4 + j) * 4 + i] = c;
        }
        return;
    }

    // Generic path for streams in {1, 2, 3}: keep small scratch in shared memory (zero local stack).
    __shared__ float f_sh[24];
    __shared__ float c_sh[4][4];
    __shared__ float logit_sh[4];
    if (lane != 0) { return; }
    for (int r = 0; r < rows; ++r) { f_sh[r] = proj_col[r] * inv_rms; }
    for (int s = 0; s < streams; ++s) {
        pre_out[static_cast<std::size_t>(t) * streams + s] =
            sigmoid_f(f_sh[s] * scale[0] + base[s]) + eps;
        post[static_cast<std::size_t>(t) * streams + s] =
            2.0F * sigmoid_f(f_sh[streams + s] * scale[1] + base[streams + s]);
    }
    for (int i = 0; i < streams; ++i) {
        float m = -INFINITY;
        for (int j = 0; j < streams; ++j) {
            logit_sh[j] = f_sh[2 * streams + i * streams + j] * scale[2] +
                          base[2 * streams + i * streams + j];
            m = fmaxf(m, logit_sh[j]);
        }
        float den = 0.0F;
        for (int j = 0; j < streams; ++j) {
            c_sh[i][j] = expf(logit_sh[j] - m);
            den += c_sh[i][j];
        }
        for (int j = 0; j < streams; ++j) { c_sh[i][j] = c_sh[i][j] / den + eps; }
    }
    for (int j = 0; j < streams; ++j) {
        float sum = 0.0F;
        for (int i = 0; i < streams; ++i) { sum += c_sh[i][j]; }
        for (int i = 0; i < streams; ++i) { c_sh[i][j] /= (sum + eps); }
    }
    for (int it = 1; it < sinkhorn_iters; ++it) {
        for (int i = 0; i < streams; ++i) {
            float sum = 0.0F;
            for (int j = 0; j < streams; ++j) { sum += c_sh[i][j]; }
            for (int j = 0; j < streams; ++j) { c_sh[i][j] /= (sum + eps); }
        }
        for (int j = 0; j < streams; ++j) {
            float sum = 0.0F;
            for (int i = 0; i < streams; ++i) { sum += c_sh[i][j]; }
            for (int i = 0; i < streams; ++i) { c_sh[i][j] /= (sum + eps); }
        }
    }
    for (int j = 0; j < streams; ++j) {
        for (int i = 0; i < streams; ++i) {
            comb[(static_cast<std::size_t>(t) * streams + j) * streams + i] = c_sh[i][j];
        }
    }
}

__global__ __launch_bounds__(256) void collapse_vec4_kernel(const bf16* __restrict__ residual,
                                                            const float* __restrict__ pre,
                                                            int streams, int hidden, int columns,
                                                            bf16* __restrict__ x) {
    const int h4    = hidden >> 2;
    const int idx   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = h4 * columns;
    if (idx >= total) { return; }
    const int t = idx / h4;
    const int d4 = idx - t * h4;

    const std::size_t col4 = static_cast<std::size_t>(t) * streams * h4;
    const uint2* res4      = reinterpret_cast<const uint2*>(residual);
    const float* pre_t     = pre + static_cast<std::size_t>(t) * streams;

    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
    for (int s = 0; s < streams; ++s) {
        const float w   = pre_t[s];
        const uint2 raw = res4[col4 + static_cast<std::size_t>(s) * h4 + d4];
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        a0              = fmaf(w, lo.x, a0);
        a1              = fmaf(w, lo.y, a1);
        a2              = fmaf(w, hi.x, a2);
        a3              = fmaf(w, hi.y, a3);
    }
    const __nv_bfloat162 olo = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 ohi = __floats2bfloat162_rn(a2, a3);
    uint2 out4;
    out4.x = *reinterpret_cast<const unsigned*>(&olo);
    out4.y = *reinterpret_cast<const unsigned*>(&ohi);
    reinterpret_cast<uint2*>(x)[static_cast<std::size_t>(t) * h4 + d4] = out4;
}

__global__ __launch_bounds__(256) void collapse_scalar_kernel(const bf16* __restrict__ residual,
                                                              const float* __restrict__ pre,
                                                              int streams, int hidden, int columns,
                                                              bf16* __restrict__ x) {
    const int idx   = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = hidden * columns;
    if (idx >= total) { return; }
    const int d           = idx % hidden;
    const int t           = idx / hidden;
    const std::size_t col = static_cast<std::size_t>(t) * (streams * hidden);
    float acc             = 0.0F;
    for (int s = 0; s < streams; ++s) {
        acc = fmaf(pre[static_cast<std::size_t>(t) * streams + s],
                   __bfloat162float(residual[col + static_cast<std::size_t>(s) * hidden + d]), acc);
    }
    x[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(acc);
}

// Fused mhc_collapse + RMSNorm: 1 CTA (256 threads) per token column, caches the BF16-rounded
// collapsed values in dynamic shared memory (2 * H bytes, e.g. 10 KiB for H=5120) so residual is
// read once and x is never materialized to global memory.
__global__ __launch_bounds__(256) void collapse_rmsnorm_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ pre,
    const bf16* __restrict__ norm_weight, int streams, int hidden, int columns, float eps,
    bf16* __restrict__ x_norm) {
    extern __shared__ bf16 smem_x[];
    pdl::enter();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= columns) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float pre_s[8];
    const float* pre_t = pre + static_cast<std::size_t>(t) * streams;
    if (tid < streams) { pre_s[tid] = pre_t[tid]; }
    __syncthreads();

    const bf16* col_res = residual + static_cast<std::size_t>(t) * streams * hidden;
    bf16* col_out       = x_norm + static_cast<std::size_t>(t) * hidden;

    const bool vec4 = ((hidden & 3) == 0) && aligned8(col_res) && aligned8(norm_weight) &&
                      aligned8(col_out);

    float sum_sq = 0.0F;
    if (vec4) {
        const int h4      = hidden >> 2;
        const uint2* res4 = reinterpret_cast<const uint2*>(col_res);
        uint2* smem4      = reinterpret_cast<uint2*>(smem_x);
        for (int i = tid; i < h4; i += 256) {
            float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
            for (int s = 0; s < streams; ++s) {
                const float w   = pre_s[s];
                const uint2 raw = res4[static_cast<std::size_t>(s) * h4 + i];
                const float2 lo =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 hi =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                a0 = fmaf(w, lo.x, a0);
                a1 = fmaf(w, lo.y, a1);
                a2 = fmaf(w, hi.x, a2);
                a3 = fmaf(w, hi.y, a3);
            }
            const __nv_bfloat162 blo = __floats2bfloat162_rn(a0, a1);
            const __nv_bfloat162 bhi = __floats2bfloat162_rn(a2, a3);
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned*>(&blo);
            packed.y = *reinterpret_cast<const unsigned*>(&bhi);
            smem4[i] = packed;
            const float2 rlo = __bfloat1622float2(blo);
            const float2 rhi = __bfloat1622float2(bhi);
            sum_sq           = fmaf(rlo.x, rlo.x, sum_sq);
            sum_sq           = fmaf(rlo.y, rlo.y, sum_sq);
            sum_sq           = fmaf(rhi.x, rhi.x, sum_sq);
            sum_sq           = fmaf(rhi.y, rhi.y, sum_sq);
        }
    } else {
        for (int d = tid; d < hidden; d += 256) {
            float acc = 0.0F;
            for (int s = 0; s < streams; ++s) {
                acc = fmaf(pre_s[s],
                           __bfloat162float(col_res[static_cast<std::size_t>(s) * hidden + d]),
                           acc);
            }
            const bf16 b  = __float2bfloat16_rn(acc);
            smem_x[d]     = b;
            const float v = __bfloat162float(b);
            sum_sq        = fmaf(v, v, sum_sq);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
    }
    __shared__ float warp_sums[8];
    __shared__ float inv_rms_shared;
    if (lane == 0) { warp_sums[warp] = sum_sq; }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) { total += warp_sums[w]; }
        inv_rms_shared = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv_rms = inv_rms_shared;

    if (vec4) {
        const int h4      = hidden >> 2;
        const uint2* smem4 = reinterpret_cast<const uint2*>(smem_x);
        const uint2* w4    = reinterpret_cast<const uint2*>(norm_weight);
        uint2* out4        = reinterpret_cast<uint2*>(col_out);
        for (int i = tid; i < h4; i += 256) {
            const uint2 xr  = smem4[i];
            const uint2 wr  = w4[i];
            const float2 xl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
            const float2 xh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
            const float2 wl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            const float2 wh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            const __nv_bfloat162 olo =
                __floats2bfloat162_rn(xl.x * inv_rms * wl.x, xl.y * inv_rms * wl.y);
            const __nv_bfloat162 ohi =
                __floats2bfloat162_rn(xh.x * inv_rms * wh.x, xh.y * inv_rms * wh.y);
            uint2 o;
            o.x     = *reinterpret_cast<const unsigned*>(&olo);
            o.y     = *reinterpret_cast<const unsigned*>(&ohi);
            out4[i] = o;
        }
    } else {
        for (int d = tid; d < hidden; d += 256) {
            const float v = __bfloat162float(smem_x[d]);
            const float w = __bfloat162float(norm_weight[d]);
            col_out[d]    = __float2bfloat16_rn(v * inv_rms * w);
        }
    }
    pdl::trigger_dependents();
}

__global__ __launch_bounds__(128) void init_pre_one_hot_kernel(float* __restrict__ pre, int streams,
                                                               int total) {
    const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (idx >= total) { return; }
    pre[idx] = ((idx % streams) == 0) ? 1.0F : 0.0F;
}

} // namespace

void mhc_mix_projected(const Tensor& residual, const Tensor& projected, const Tensor& base,
                       const Tensor& scale, std::int32_t streams, std::int32_t sinkhorn_iters,
                       float eps_norm, float eps, Tensor& pre, Tensor& post, Tensor& comb,
                       cudaStream_t stream) {
    if (!contiguous_bf16(residual) || !contiguous_f32(projected) || !contiguous_f32(pre) ||
        !contiguous_f32(post) || !contiguous_f32(comb)) {
        throw std::invalid_argument("mhc_mix_projected: invalid tensor layout");
    }
    if (streams <= 0 || streams > 4 || sinkhorn_iters < 1 || !(eps_norm > 0.0F) || !(eps > 0.0F)) {
        throw std::invalid_argument("mhc_mix_projected: invalid control parameters");
    }
    const int columns = residual.ne[1];
    if (residual.ne[0] % streams != 0) {
        throw std::invalid_argument("mhc_mix_projected: residual rows are not a stream multiple");
    }
    const int hidden = residual.ne[0] / streams;
    const int rows   = (2 + streams) * streams;
    if (projected.ne[0] != rows || projected.ne[1] != columns || pre.ne[0] != streams ||
        pre.ne[1] != columns || post.ne[0] != streams || post.ne[1] != columns ||
        comb.ne[0] != streams * streams || comb.ne[1] != columns || base.ne[0] != rows ||
        base.ne[1] != 1 || scale.ne[0] != 3 || scale.ne[1] != 1) {
        throw std::invalid_argument("mhc_mix_projected: shape mismatch");
    }
    if (columns <= 8) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>(columns)), dim3(256), 0, stream}, mix_projected_kernel,
            static_cast<const bf16*>(residual.data), streams, hidden,
            static_cast<const float*>(projected.data), static_cast<const float*>(base.data),
            static_cast<const float*>(scale.data), columns, sinkhorn_iters, eps_norm, eps,
            static_cast<float*>(pre.data), static_cast<float*>(post.data),
            static_cast<float*>(comb.data)));
    } else {
        mix_projected_kernel<<<columns, 256, 0, stream>>>(
            static_cast<const bf16*>(residual.data), streams, hidden,
            static_cast<const float*>(projected.data), static_cast<const float*>(base.data),
            static_cast<const float*>(scale.data), columns, sinkhorn_iters, eps_norm, eps,
            static_cast<float*>(pre.data), static_cast<float*>(post.data),
            static_cast<float*>(comb.data));
        const cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("mhc_mix_projected: ") +
                                     cudaGetErrorString(error));
        }
    }
}

void mhc_collapse(const Tensor& residual, const Tensor& pre, std::int32_t streams, Tensor& x,
                  cudaStream_t stream) {
    if (!contiguous_bf16(residual) || !contiguous_f32(pre) || !contiguous_bf16(x)) {
        throw std::invalid_argument("mhc_collapse: invalid tensor layout");
    }
    if (streams <= 0 || streams > 8) {
        throw std::invalid_argument("mhc_collapse: invalid stream count");
    }
    const int hidden  = x.ne[0];
    const int columns = x.ne[1];
    if (residual.ne[0] != streams * hidden || residual.ne[1] != columns || pre.ne[0] != streams ||
        pre.ne[1] != columns || x.ne[1] != columns) {
        throw std::invalid_argument("mhc_collapse: shape mismatch");
    }
    if ((hidden & 3) == 0 && aligned8(residual.data) && aligned8(x.data)) {
        const int total4 = (hidden >> 2) * columns;
        collapse_vec4_kernel<<<(total4 + 255) / 256, 256, 0, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const float*>(pre.data), streams,
            hidden, columns, static_cast<bf16*>(x.data));
    } else {
        const int total = hidden * columns;
        collapse_scalar_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const float*>(pre.data), streams,
            hidden, columns, static_cast<bf16*>(x.data));
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("mhc_collapse: ") + cudaGetErrorString(error));
    }
}

void mhc_collapse_rmsnorm(const Tensor& residual, const Tensor& pre, const Tensor& norm_weight,
                          std::int32_t streams, float eps, Tensor& x_norm, cudaStream_t stream) {
    if (!contiguous_bf16(residual) || !contiguous_f32(pre) || !contiguous_bf16(x_norm) ||
        norm_weight.data == nullptr || norm_weight.dtype != DType::BF16 ||
        !norm_weight.is_contiguous() || norm_weight.ne[1] != 1 || norm_weight.ne[2] != 1 ||
        norm_weight.ne[3] != 1) {
        throw std::invalid_argument("mhc_collapse_rmsnorm: invalid tensor layout");
    }
    if (streams <= 0 || streams > 8 || !(eps > 0.0F) || !std::isfinite(eps)) {
        throw std::invalid_argument("mhc_collapse_rmsnorm: invalid parameters");
    }
    const int hidden  = x_norm.ne[0];
    const int columns = x_norm.ne[1];
    if (residual.ne[0] != streams * hidden || residual.ne[1] != columns || pre.ne[0] != streams ||
        pre.ne[1] != columns || norm_weight.ne[0] != hidden) {
        throw std::invalid_argument("mhc_collapse_rmsnorm: shape mismatch");
    }
    const std::size_t smem_bytes = static_cast<std::size_t>(hidden) * sizeof(bf16);
    if (smem_bytes > 49152) {
        throw std::invalid_argument("mhc_collapse_rmsnorm: hidden exceeds 48 KiB smem limit");
    }
    if (columns <= 8) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>(columns)), dim3(256), smem_bytes, stream},
            collapse_rmsnorm_kernel, static_cast<const bf16*>(residual.data),
            static_cast<const float*>(pre.data), static_cast<const bf16*>(norm_weight.data),
            streams, hidden, columns, eps, static_cast<bf16*>(x_norm.data)));
    } else {
        collapse_rmsnorm_kernel<<<columns, 256, smem_bytes, stream>>>(
            static_cast<const bf16*>(residual.data), static_cast<const float*>(pre.data),
            static_cast<const bf16*>(norm_weight.data), streams, hidden, columns, eps,
            static_cast<bf16*>(x_norm.data));
        const cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string("mhc_collapse_rmsnorm: ") +
                                     cudaGetErrorString(error));
        }
    }
}

void mhc_init_pre_one_hot(Tensor& pre, std::int32_t streams, cudaStream_t stream) {
    if (!contiguous_f32(pre) || streams <= 0 || pre.ne[0] != streams) {
        throw std::invalid_argument("mhc_init_pre_one_hot: invalid pre tensor");
    }
    const int total = streams * pre.ne[1];
    init_pre_one_hot_kernel<<<(total + 127) / 128, 128, 0, stream>>>(
        static_cast<float*>(pre.data), streams, total);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("mhc_init_pre_one_hot: ") +
                                 cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
