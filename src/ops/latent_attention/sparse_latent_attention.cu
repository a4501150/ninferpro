#include "infernix/ops/sparse_latent_attention.h"

#include "ops/common/exact_topk_select.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kPageTokens = 64;

bool contiguous_2d(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[2] == 1 &&
           t.ne[3] == 1 && t.ne[0] > 0 && t.ne[1] > 0;
}

bool contiguous_1d(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.ne[1] == 1 &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.ne[0] > 0;
}

void check_cuda(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

void validate_batch(const LatentBatch& batch, const char* what) {
    if (batch.batch <= 0 || batch.width <= 0) {
        throw std::invalid_argument(std::string(what) + ": batch/width must be positive");
    }
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(batch.block_tables, DType::I32) ||
        !contiguous_1d(batch.table_rows, DType::I32) ||
        !contiguous_1d(batch.positions, DType::I32) || batch.table_rows.ne[0] != batch.batch ||
        batch.positions.ne[0] != cols) {
        throw std::invalid_argument(std::string(what) + ": invalid LatentBatch tensors");
    }
}

void validate_fp4_cache(const PagedFp4CacheView& cache, int data_bytes_per_slot,
                        int scale_bytes_per_slot, const char* what) {
    if (cache.ratio != 1 && cache.ratio != 2) {
        throw std::invalid_argument(std::string(what) + ": ratio must be 1 or 2");
    }
    if (cache.data_pages.data == nullptr || cache.data_pages.dtype != DType::U8 ||
        !cache.data_pages.is_contiguous() || cache.scale_pages.data == nullptr ||
        cache.scale_pages.dtype != DType::U8 || !cache.scale_pages.is_contiguous()) {
        throw std::invalid_argument(std::string(what) + ": invalid PagedFp4CacheView planes");
    }
    const int expected_data_lead  = data_bytes_per_slot / cache.ratio;
    const int expected_scale_lead = scale_bytes_per_slot / cache.ratio;
    if (cache.data_pages.ne[0] != expected_data_lead || cache.data_pages.ne[1] != kPageTokens ||
        cache.data_pages.ne[2] != 1 || cache.data_pages.ne[3] <= 0 ||
        cache.scale_pages.ne[0] != expected_scale_lead || cache.scale_pages.ne[1] != kPageTokens ||
        cache.scale_pages.ne[2] != 1 || cache.scale_pages.ne[3] != cache.data_pages.ne[3]) {
        throw std::invalid_argument(std::string(what) + ": PagedFp4CacheView geometry mismatch");
    }
}

// ---------------------------------------------------------------------------------------------
// Device FP4 / MXFP4 / NVFP4 primitives (SM120a hardware instructions)

__device__ __forceinline__ void mma_mxf4_ue8m0(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(kBid),
                   "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

__device__ __forceinline__ unsigned cvt_e2m1x2_f16x2(std::uint8_t byte) {
    unsigned out;
    const unsigned short in = byte;
    asm("{\n"
        "  .reg .b8 b;\n"
        "  cvt.u8.u16 b, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b;\n"
        "}\n"
        : "=r"(out)
        : "h"(in));
    return out;
}

__device__ __forceinline__ std::uint32_t encode_e2m1_nibble(float x) {
    const std::uint32_t sign = (__float_as_uint(x) >> 28) & 0x8u;
    const float a            = fabsf(x);
    std::uint32_t mag        = 7u;
    if (a <= 0.25F) {
        mag = 0u;
    } else if (a < 0.75F) {
        mag = 1u;
    } else if (a <= 1.25F) {
        mag = 2u;
    } else if (a < 1.75F) {
        mag = 3u;
    } else if (a <= 2.5F) {
        mag = 4u;
    } else if (a < 3.5F) {
        mag = 5u;
    } else if (a <= 5.0F) {
        mag = 6u;
    }
    return sign | mag;
}

__device__ __forceinline__ std::uint8_t encode_e8m0_byte(float amax, float& scale_out) {
    const float floored      = fmaxf(amax, 6.0F * 1.1754943508222875e-38F);
    const float ratio        = floored / 6.0F;
    const std::uint32_t bits = __float_as_uint(ratio);
    int biased_exp           = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) { ++biased_exp; }
    if (biased_exp < 1) { biased_exp = 1; }
    if (biased_exp > 254) { biased_exp = 254; }
    scale_out = __uint_as_float(static_cast<std::uint32_t>(biased_exp) << 23);
    return static_cast<std::uint8_t>(biased_exp);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(std::uint8_t code) {
    const __half_raw raw =
        __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ std::uint8_t encode_e4m3_scale_byte(float amax, float& scale_out) {
    const float floored = fmaxf(amax, 6.0F * 0.001953125F);
    const __nv_fp8_storage_t code =
        __nv_cvt_float_to_fp8(floored / 6.0F, __NV_SATFINITE, __NV_E4M3);
    scale_out = fp8_e4m3_to_f32(static_cast<std::uint8_t>(code));
    if (!(scale_out > 0.0F)) { scale_out = 1.0F; }
    return static_cast<std::uint8_t>(code);
}

__device__ __forceinline__ std::uint32_t sortable_key(float value) {
    if (value == 0.0F) { value = 0.0F; }
    const std::uint32_t u = __float_as_uint(value);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ void apply_tail_rope_pair(float& a, float& b, float pos,
                                                     float inv_freq) {
    float s, c;
    sincosf(pos * inv_freq, &s, &c);
    const float na = a * c - b * s;
    const float nb = a * s + b * c;
    a              = __bfloat162float(__float2bfloat16_rn(na));
    b              = __bfloat162float(__float2bfloat16_rn(nb));
}

// ---------------------------------------------------------------------------------------------
// 1. Batched compressor pooling + fused RMSNorm

__global__ __launch_bounds__(128) void compressor_ratio1_norm_kernel(
    const float* __restrict__ kv_proj, const bf16* __restrict__ norm_w, int depth, int columns,
    float eps, bf16* __restrict__ out) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= columns) { return; }
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* src = kv_proj + static_cast<std::size_t>(c) * depth;
    bf16* dst        = out + static_cast<std::size_t>(c) * depth;

    extern __shared__ bf16 smem_buf[];
    float sum_sq = 0.0F;
    for (int d = tid; d < depth; d += 128) {
        const bf16 b  = __float2bfloat16_rn(src[d]);
        smem_buf[d]   = b;
        const float v = __bfloat162float(b);
        sum_sq        = fmaf(v, v, sum_sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
    }
    __shared__ float warp_sums[4];
    __shared__ float inv_rms_s;
    if (lane == 0) { warp_sums[warp] = sum_sq; }
    __syncthreads();
    if (tid == 0) {
        const float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        inv_rms_s       = rsqrtf(tot / static_cast<float>(depth) + eps);
    }
    __syncthreads();
    const float inv_rms = inv_rms_s;
    for (int d = tid; d < depth; d += 128) {
        dst[d] = __float2bfloat16_rn(__bfloat162float(smem_buf[d]) * inv_rms *
                                     __bfloat162float(norm_w[d]));
    }
}

__global__ __launch_bounds__(128) void compressor_pool_norm_kernel(
    const float* __restrict__ kv_proj, const float* __restrict__ score_proj,
    const float* __restrict__ state_kv, const float* __restrict__ state_score,
    const bf16* __restrict__ norm_w, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows, int depth, int ratio, int width, int columns,
    float eps, bf16* __restrict__ out) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= columns) { return; }
    const int p = positions[c];
    if ((p % ratio) != (ratio - 1)) { return; }

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b    = c / width;
    const int w    = c - b * width;
    const int row  = table_rows[b];
    const int p0   = p - (ratio - 1);

    extern __shared__ bf16 smem_buf[];
    float sum_sq = 0.0F;
    for (int d = tid; d < depth; d += 128) {
        float max_s = -INFINITY;
        for (int s = 0; s < ratio; ++s) {
            const int delta = (ratio - 1) - s;
            float sc;
            if (w >= delta) {
                sc = score_proj[static_cast<std::size_t>(c - delta) * depth + d];
            } else {
                const int slot = (p0 + s) % ratio;
                sc = state_score[(static_cast<std::size_t>(row) * ratio + slot) * depth + d];
            }
            max_s = fmaxf(max_s, sc);
        }
        float den = 0.0F;
        float num = 0.0F;
        for (int s = 0; s < ratio; ++s) {
            const int delta = (ratio - 1) - s;
            float sc, v;
            if (w >= delta) {
                const std::size_t idx = static_cast<std::size_t>(c - delta) * depth + d;
                sc                    = score_proj[idx];
                v                     = kv_proj[idx];
            } else {
                const int slot        = (p0 + s) % ratio;
                const std::size_t idx = (static_cast<std::size_t>(row) * ratio + slot) * depth + d;
                sc                    = state_score[idx];
                v                     = state_kv[idx];
            }
            const float e = expf(sc - max_s);
            den += e;
            num = fmaf(e, v, num);
        }
        const bf16 pooled = __float2bfloat16_rn(num / den);
        smem_buf[d]       = pooled;
        const float pv    = __bfloat162float(pooled);
        sum_sq            = fmaf(pv, pv, sum_sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
    }
    __shared__ float warp_sums[4];
    __shared__ float inv_rms_s;
    if (lane == 0) { warp_sums[warp] = sum_sq; }
    __syncthreads();
    if (tid == 0) {
        const float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        inv_rms_s       = rsqrtf(tot / static_cast<float>(depth) + eps);
    }
    __syncthreads();
    const float inv_rms = inv_rms_s;
    bf16* dst           = out + static_cast<std::size_t>(c) * depth;
    for (int d = tid; d < depth; d += 128) {
        dst[d] = __float2bfloat16_rn(__bfloat162float(smem_buf[d]) * inv_rms *
                                     __bfloat162float(norm_w[d]));
    }
}

__global__ __launch_bounds__(128) void compressor_state_update_kernel(
    const float* __restrict__ kv_proj, const float* __restrict__ score_proj,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
    int depth, int ratio, int width, int batch, float* __restrict__ state_kv,
    float* __restrict__ state_score) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (b >= batch || d >= depth) { return; }
    const int row   = table_rows[b];
    const int start = max(0, width - ratio);
    for (int w = start; w < width; ++w) {
        const int c           = b * width + w;
        const int slot        = positions[c] % ratio;
        const std::size_t src = static_cast<std::size_t>(c) * depth + d;
        const std::size_t dst = (static_cast<std::size_t>(row) * ratio + slot) * depth + d;
        state_kv[dst]         = kv_proj[src];
        state_score[dst]      = score_proj[src];
    }
}

__global__ __launch_bounds__(128) void compressor_state_commit_kernel(
    const float* __restrict__ kv_proj, const float* __restrict__ score_proj,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ counts, int depth, int ratio, int width, int batch,
    float* __restrict__ state_kv, float* __restrict__ state_score) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    if (b >= batch || d >= depth) { return; }
    const int cnt = min(width, counts[b]);
    if (cnt <= 0) { return; }
    const int row   = table_rows[b];
    const int start = max(0, cnt - ratio);
    for (int w = start; w < cnt; ++w) {
        const int c           = b * width + w;
        const int slot        = positions[c] % ratio;
        const std::size_t src = static_cast<std::size_t>(c) * depth + d;
        const std::size_t dst = (static_cast<std::size_t>(row) * ratio + slot) * depth + d;
        state_kv[dst]         = kv_proj[src];
        state_score[dst]      = score_proj[src];
    }
}

// ---------------------------------------------------------------------------------------------
// 2. Fused index_k cast + RMSNorm + tail RoPE + MXFP4 quant + paged append (1 warp per column)

__global__ __launch_bounds__(32) void paged_index_k_append_mxfp4_kernel(
    const float* __restrict__ k_raw, const bf16* __restrict__ key_norm,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables, int pages_per_row, int ratio, int width,
    int columns, float eps, ComplexRopeTable rope, std::uint8_t* __restrict__ data_pages,
    std::uint8_t* __restrict__ scale_pages) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= columns) { return; }
    const int p = positions[c];
    if ((p % ratio) != (ratio - 1)) { return; }

    const int lane = static_cast<int>(threadIdx.x); // 0..31 -> dims 4*lane .. 4*lane+3 (D=128)
    const int d0   = lane << 2;

    const float4 raw = *reinterpret_cast<const float4*>(k_raw + static_cast<std::size_t>(c) * 128 + d0);
    float v0 = __bfloat162float(__float2bfloat16_rn(raw.x));
    float v1 = __bfloat162float(__float2bfloat16_rn(raw.y));
    float v2 = __bfloat162float(__float2bfloat16_rn(raw.z));
    float v3 = __bfloat162float(__float2bfloat16_rn(raw.w));

    float sum_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFU, sum_sq, off);
    }
    const float inv_rms = rsqrtf(sum_sq * (1.0F / 128.0F) + eps);

    const uint2 nwr  = *reinterpret_cast<const uint2*>(key_norm + d0);
    const float2 nwl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr.x));
    const float2 nwh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwr.y));
    v0               = __bfloat162float(__float2bfloat16_rn(v0 * inv_rms * nwl.x));
    v1               = __bfloat162float(__float2bfloat16_rn(v1 * inv_rms * nwl.y));
    v2               = __bfloat162float(__float2bfloat16_rn(v2 * inv_rms * nwh.x));
    v3               = __bfloat162float(__float2bfloat16_rn(v3 * inv_rms * nwh.y));

    const int j       = p / ratio;
    const float p_grp = static_cast<float>(j * ratio);
    const int rot_off = 128 - rope.rotary_dim;
    if (d0 >= rot_off) {
        const int pair0 = (d0 - rot_off) >> 1;
        apply_tail_rope_pair(v0, v1, p_grp, rope.inv_freq[pair0]);
        apply_tail_rope_pair(v2, v3, p_grp, rope.inv_freq[pair0 + 1]);
    }

    // MXFP4 block=32 -> 8 consecutive lanes (lane & 7 in 0..7).
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

    float scale = 1.0F;
    const std::uint8_t e8m0 = encode_e8m0_byte(amax, scale);
    const float inv_s       = 1.0F / scale;
    const std::uint32_t n0  = encode_e2m1_nibble(v0 * inv_s);
    const std::uint32_t n1  = encode_e2m1_nibble(v1 * inv_s);
    const std::uint32_t n2  = encode_e2m1_nibble(v2 * inv_s);
    const std::uint32_t n3  = encode_e2m1_nibble(v3 * inv_s);
    const std::uint16_t p16 = static_cast<std::uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));

    const int b              = c / width;
    const int row            = table_rows[b];
    const int slots_per_page = kPageTokens / ratio;
    const int log_page       = (j * ratio) >> 6;
    const int slot           = j & (slots_per_page - 1);
    const int phys_page      = block_tables[static_cast<std::size_t>(row) * pages_per_row + log_page];
    const std::size_t g_slot = static_cast<std::size_t>(phys_page) * slots_per_page + slot;

    *reinterpret_cast<std::uint16_t*>(data_pages + g_slot * 64 + lane * 2) = p16;
    if ((lane & 7) == 0) { scale_pages[g_slot * 4 + (lane >> 3)] = e8m0; }
}

// ---------------------------------------------------------------------------------------------
// 3. Fused compressed_kv tail RoPE + NVFP4 quant + paged append (4 warps = 128 threads/col)

__global__ __launch_bounds__(128) void paged_compressed_kv_append_nvfp4_kernel(
    const bf16* __restrict__ latent_norm, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int pages_per_row, int ratio, int width, int columns, ComplexRopeTable rope,
    std::uint8_t* __restrict__ data_pages, std::uint8_t* __restrict__ scale_pages) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= columns) { return; }
    const int p = positions[c];
    if ((p % ratio) != (ratio - 1)) { return; }

    const int tid = static_cast<int>(threadIdx.x); // 0..127 -> dims 4*tid .. 4*tid+3 (D=512)
    const int d0  = tid << 2;

    const uint2 raw  = *reinterpret_cast<const uint2*>(latent_norm + static_cast<std::size_t>(c) * 512 + d0);
    const float2 lo  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v0 = lo.x, v1 = lo.y, v2 = hi.x, v3 = hi.y;

    const int j       = p / ratio;
    const float p_grp = static_cast<float>(j * ratio);
    const int rot_off = 512 - rope.rotary_dim;
    if (d0 >= rot_off) {
        const int pair0 = (d0 - rot_off) >> 1;
        apply_tail_rope_pair(v0, v1, p_grp, rope.inv_freq[pair0]);
        apply_tail_rope_pair(v2, v3, p_grp, rope.inv_freq[pair0 + 1]);
    }

    // NVFP4 block=16 -> 4 consecutive lanes within a warp (off = 2, 1).
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

    float scale              = 1.0F;
    const std::uint8_t sbyte = encode_e4m3_scale_byte(amax, scale);
    const float inv_s        = 1.0F / scale;
    const std::uint32_t n0   = encode_e2m1_nibble(v0 * inv_s);
    const std::uint32_t n1   = encode_e2m1_nibble(v1 * inv_s);
    const std::uint32_t n2   = encode_e2m1_nibble(v2 * inv_s);
    const std::uint32_t n3   = encode_e2m1_nibble(v3 * inv_s);
    const std::uint16_t p16 =
        static_cast<std::uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));

    const int b              = c / width;
    const int row            = table_rows[b];
    const int slots_per_page = kPageTokens / ratio;
    const int log_page       = (j * ratio) >> 6;
    const int slot           = j & (slots_per_page - 1);
    const int phys_page      = block_tables[static_cast<std::size_t>(row) * pages_per_row + log_page];
    const std::size_t g_slot = static_cast<std::size_t>(phys_page) * slots_per_page + slot;

    *reinterpret_cast<std::uint16_t*>(data_pages + g_slot * 256 + tid * 2) = p16;
    if ((tid & 3) == 0) { scale_pages[g_slot * 32 + (tid >> 2)] = sbyte; }
}

// ---------------------------------------------------------------------------------------------
// 4. Fused index_q tail RoPE + MXFP4 quant (1 warp per (head, column), D=128)

__global__ __launch_bounds__(32) void index_q_rope_quant_mxfp4_kernel(
    const bf16* __restrict__ q_bf16, const std::int32_t* __restrict__ positions, int heads,
    int columns, ComplexRopeTable rope, std::uint8_t* __restrict__ q_data,
    std::uint8_t* __restrict__ q_scales) {
    const int h = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (h >= heads || c >= columns) { return; }

    const int lane = static_cast<int>(threadIdx.x);
    const int d0   = lane << 2;

    const std::size_t head_idx = static_cast<std::size_t>(c) * heads + h;
    const uint2 raw            = *reinterpret_cast<const uint2*>(q_bf16 + head_idx * 128 + d0);
    const float2 lo            = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi            = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v0 = lo.x, v1 = lo.y, v2 = hi.x, v3 = hi.y;

    const float p     = static_cast<float>(positions[c]);
    const int rot_off = 128 - rope.rotary_dim;
    if (d0 >= rot_off) {
        const int pair0 = (d0 - rot_off) >> 1;
        apply_tail_rope_pair(v0, v1, p, rope.inv_freq[pair0]);
        apply_tail_rope_pair(v2, v3, p, rope.inv_freq[pair0 + 1]);
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
    amax       = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));

    float scale             = 1.0F;
    const std::uint8_t e8m0 = encode_e8m0_byte(amax, scale);
    const float inv_s       = 1.0F / scale;
    const std::uint32_t n0  = encode_e2m1_nibble(v0 * inv_s);
    const std::uint32_t n1  = encode_e2m1_nibble(v1 * inv_s);
    const std::uint32_t n2  = encode_e2m1_nibble(v2 * inv_s);
    const std::uint32_t n3  = encode_e2m1_nibble(v3 * inv_s);
    const std::uint16_t p16 =
        static_cast<std::uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));

    *reinterpret_cast<std::uint16_t*>(q_data + head_idx * 64 + lane * 2) = p16;
    if ((lane & 7) == 0) { q_scales[head_idx * 4 + (lane >> 3)] = e8m0; }
}

// ---------------------------------------------------------------------------------------------
// 5. Hardware SM120a MXFP4 Tensor Core Indexer Scoring (H=32, D=128, 8 keys per MMA step)

__global__ __launch_bounds__(128) void paged_indexer_scores_mxfp4_kernel(
    const std::uint8_t* __restrict__ q_data, const std::uint8_t* __restrict__ q_scales,
    const std::uint8_t* __restrict__ k_data_pages, const std::uint8_t* __restrict__ k_scale_pages,
    const float* __restrict__ weights, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int pages_per_row, int ratio, int width, int columns, int score_width, float weight_scale,
    const std::uint8_t* __restrict__ candidate_mask, float* __restrict__ scores) {
    const int c = static_cast<int>(blockIdx.y);
    if (c >= columns) { return; }

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int g       = lane >> 2; // 0..7
    const int tid     = lane & 3;  // 0..3

    // Each CTA covers 128 keys (4 warps x 4 steps x 8 keys).
    const int cta_k0 = static_cast<int>(blockIdx.x) * 128;
    const int warp_k0 = cta_k0 + warp_id * 32;
    if (warp_k0 >= score_width) { return; }

    const int visible     = (positions[c] + 1) / ratio;
    const int mask_stride = (score_width + 7) >> 3;
    float* score_col      = scores + static_cast<std::size_t>(c) * score_width;
    const std::uint8_t* mask_col =
        candidate_mask != nullptr ? (candidate_mask + static_cast<std::size_t>(c) * mask_stride)
                                  : nullptr;

    // Fast skip when entire 32-key warp slice is beyond visible.
    if (warp_k0 >= visible) {
        if (warp_k0 + lane < score_width) { score_col[warp_k0 + lane] = -FLT_MAX; }
        return;
    }

    // Preload all 32 heads x 128 dims of Q into 16 data + 4 scale registers (zero smem).
    const auto* q_u32    = reinterpret_cast<const unsigned*>(q_data + static_cast<std::size_t>(c) * 32 * 64);
    const auto* q_sc_u32 = reinterpret_cast<const unsigned*>(q_scales + static_cast<std::size_t>(c) * 32 * 4);
    const int sfa_row    = ((lane & 1) << 3) | g;

    const unsigned qa0_0 = q_u32[(0 + g) * 16 + tid];
    const unsigned qa0_1 = q_u32[(8 + g) * 16 + tid];
    const unsigned qa0_2 = q_u32[(0 + g) * 16 + 4 + tid];
    const unsigned qa0_3 = q_u32[(8 + g) * 16 + 4 + tid];
    const unsigned qb0_0 = q_u32[(0 + g) * 16 + 8 + tid];
    const unsigned qb0_1 = q_u32[(8 + g) * 16 + 8 + tid];
    const unsigned qb0_2 = q_u32[(0 + g) * 16 + 12 + tid];
    const unsigned qb0_3 = q_u32[(8 + g) * 16 + 12 + tid];
    const unsigned qs0   = q_sc_u32[0 + sfa_row];
    const unsigned sfa0_0 = qs0 & 0xFFFFu;
    const unsigned sfa0_1 = qs0 >> 16;

    const unsigned qa1_0 = q_u32[(16 + g) * 16 + tid];
    const unsigned qa1_1 = q_u32[(24 + g) * 16 + tid];
    const unsigned qa1_2 = q_u32[(16 + g) * 16 + 4 + tid];
    const unsigned qa1_3 = q_u32[(24 + g) * 16 + 4 + tid];
    const unsigned qb1_0 = q_u32[(16 + g) * 16 + 8 + tid];
    const unsigned qb1_1 = q_u32[(24 + g) * 16 + 8 + tid];
    const unsigned qb1_2 = q_u32[(16 + g) * 16 + 12 + tid];
    const unsigned qb1_3 = q_u32[(24 + g) * 16 + 12 + tid];
    const unsigned qs1   = q_sc_u32[16 + sfa_row];
    const unsigned sfa1_0 = qs1 & 0xFFFFu;
    const unsigned sfa1_1 = qs1 >> 16;

    const float* w_col = weights + static_cast<std::size_t>(c) * 32;
    const float w00    = w_col[0 + g] * weight_scale;
    const float w01    = w_col[8 + g] * weight_scale;
    const float w10    = w_col[16 + g] * weight_scale;
    const float w11    = w_col[24 + g] * weight_scale;

    const int b                  = c / width;
    const int row                = table_rows[b];
    const std::int32_t* row_tbl  = block_tables + static_cast<std::size_t>(row) * pages_per_row;
    const int slots_per_page     = kPageTokens / ratio;
    const auto* k_u32            = reinterpret_cast<const unsigned*>(k_data_pages);
    const auto* k_sc_u32         = reinterpret_cast<const unsigned*>(k_scale_pages);

#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int j0 = warp_k0 + step * 8;
        if (j0 >= score_width) { break; }
        if (j0 >= visible) {
            if (lane < 8 && j0 + lane < score_width) { score_col[j0 + lane] = -FLT_MAX; }
            continue;
        }
        const std::uint8_t mbyte = mask_col != nullptr ? mask_col[j0 >> 3] : 0xFFu;
        if (mbyte == 0u) {
            if (lane < 8 && j0 + lane < score_width) { score_col[j0 + lane] = -FLT_MAX; }
            continue;
        }

        const int log_page       = (j0 * ratio) >> 6;
        const int slot0          = j0 & (slots_per_page - 1);
        const int phys_page      = row_tbl[log_page];
        const std::size_t base_s = static_cast<std::size_t>(phys_page) * slots_per_page + slot0;
        const bool k_valid       = (j0 + g) < visible;

        const unsigned kb0_0 = k_valid ? k_u32[(base_s + g) * 16 + tid] : 0u;
        const unsigned kb0_1 = k_valid ? k_u32[(base_s + g) * 16 + 4 + tid] : 0u;
        const unsigned kb1_0 = k_valid ? k_u32[(base_s + g) * 16 + 8 + tid] : 0u;
        const unsigned kb1_1 = k_valid ? k_u32[(base_s + g) * 16 + 12 + tid] : 0u;
        const unsigned ks    = k_valid ? k_sc_u32[base_s + g] : 0x7f7f7f7fu;
        const unsigned sfb0  = ks & 0xFFFFu;
        const unsigned sfb1  = ks >> 16;

        float d00 = 0.0F, d01 = 0.0F, d02 = 0.0F, d03 = 0.0F;
        float d10 = 0.0F, d11 = 0.0F, d12 = 0.0F, d13 = 0.0F;
        mma_mxf4_ue8m0(d00, d01, d02, d03, qa0_0, qa0_1, qa0_2, qa0_3, kb0_0, kb0_1, sfa0_0, sfb0);
        mma_mxf4_ue8m0(d00, d01, d02, d03, qb0_0, qb0_1, qb0_2, qb0_3, kb1_0, kb1_1, sfa0_1, sfb1);
        mma_mxf4_ue8m0(d10, d11, d12, d13, qa1_0, qa1_1, qa1_2, qa1_3, kb0_0, kb0_1, sfa1_0, sfb0);
        mma_mxf4_ue8m0(d10, d11, d12, d13, qb1_0, qb1_1, qb1_2, qb1_3, kb1_0, kb1_1, sfa1_1, sfb1);

        float sum_e = fmaxf(d00, 0.0F) * w00 + fmaxf(d02, 0.0F) * w01 +
                      fmaxf(d10, 0.0F) * w10 + fmaxf(d12, 0.0F) * w11;
        float sum_o = fmaxf(d01, 0.0F) * w00 + fmaxf(d03, 0.0F) * w01 +
                      fmaxf(d11, 0.0F) * w10 + fmaxf(d13, 0.0F) * w11;

        sum_e += __shfl_xor_sync(0xFFFFFFFFU, sum_e, 4);
        sum_e += __shfl_xor_sync(0xFFFFFFFFU, sum_e, 8);
        sum_e += __shfl_xor_sync(0xFFFFFFFFU, sum_e, 16);
        sum_o += __shfl_xor_sync(0xFFFFFFFFU, sum_o, 4);
        sum_o += __shfl_xor_sync(0xFFFFFFFFU, sum_o, 8);
        sum_o += __shfl_xor_sync(0xFFFFFFFFU, sum_o, 16);

        if (g == 0) {
            const int je = j0 + tid * 2;
            const int jo = je + 1;
            if (je < score_width) {
                const bool ok = (je < visible) && ((mbyte & (1u << (tid * 2))) != 0u);
                score_col[je] = ok ? sum_e : -FLT_MAX;
            }
            if (jo < score_width) {
                const bool ok = (jo < visible) && ((mbyte & (1u << (tid * 2 + 1))) != 0u);
                score_col[jo] = ok ? sum_o : -FLT_MAX;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Candidate-block selection (with visible == 0 bug fixed + fast path when num_blocks <= topk)

__global__ __launch_bounds__(256) void candidate_block_scores_kernel(
    const float* __restrict__ scores, const std::int32_t* __restrict__ positions, int columns,
    int ratio, int score_width, int block_size, int num_blocks,
    float* __restrict__ block_scores) {
    const int b = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= columns || b >= num_blocks) { return; }

    const int begin  = b * block_size;
    const int end    = min(score_width, begin + block_size);
    const float* col = scores + static_cast<std::size_t>(t) * score_width;
    float m          = -FLT_MAX;
    for (int j = begin; j < end; ++j) { m = fmaxf(m, col[j]); }

    const int visible = (positions[t] + 1) / ratio;
    if (visible > 0 && b == (visible - 1) / block_size) { m = INFINITY; }
    block_scores[static_cast<std::size_t>(t) * num_blocks + b] = m;
}

__global__ __launch_bounds__(256) void candidate_blocks_select_kernel(
    float* __restrict__ block_scores, int columns, int score_width, int block_size,
    int num_blocks, int topk_blocks, std::uint8_t* __restrict__ mask) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= columns) { return; }
    const int tid                 = static_cast<int>(threadIdx.x);
    const std::uint32_t empty_key = sortable_key(-FLT_MAX);
    const int mask_stride         = (score_width + 7) >> 3;
    float* col                    = block_scores + static_cast<std::size_t>(t) * num_blocks;
    std::uint8_t* mask_col        = mask + static_cast<std::size_t>(t) * mask_stride;
    const bool byte_aligned       = (block_size & 7) == 0;
    const int bytes_per_block     = block_size >> 3;

    const auto write_aligned_block = [&](int b, bool sel) {
        const std::uint8_t fill = sel ? 0xFFu : 0x00u;
        const int byte0         = b * bytes_per_block;
        const int byte_end      = min(mask_stride, byte0 + bytes_per_block);
        for (int bi = byte0; bi < byte_end; ++bi) {
            std::uint8_t v = fill;
            const int rem  = score_width - (bi << 3);
            if (rem < 8) { v &= static_cast<std::uint8_t>((1u << rem) - 1u); }
            mask_col[bi] = v;
        }
    };

    const auto pack_unaligned = [&]() {
        __syncthreads();
        for (int bi = tid; bi < mask_stride; bi += 256) {
            std::uint8_t bits = 0u;
            const int j0      = bi << 3;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int j = j0 + k;
                if (j < score_width) {
                    const int b = j / block_size;
                    if (b < num_blocks && col[b] != 0.0F) { bits |= static_cast<std::uint8_t>(1u << k); }
                }
            }
            mask_col[bi] = bits;
        }
    };

    if (num_blocks <= topk_blocks) {
        for (int b = tid; b < num_blocks; b += 256) {
            const bool sel = sortable_key(col[b]) > empty_key;
            if (byte_aligned) {
                write_aligned_block(b, sel);
            } else {
                col[b] = sel ? 1.0F : 0.0F;
            }
        }
        if (!byte_aligned) { pack_unaligned(); }
        return;
    }

    __shared__ std::uint32_t hist[256];
    __shared__ std::uint32_t prefix_bits;
    __shared__ int remaining;
    if (tid == 0) {
        prefix_bits = 0;
        remaining   = topk_blocks;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid]       = 0;
        __syncthreads();
        const std::uint32_t pref = prefix_bits;
        for (int b = tid; b < num_blocks; b += 256) {
            const std::uint32_t key = sortable_key(col[b]);
            const bool match        = (pass == 0) || ((key >> (shift + 8)) == (pref >> (shift + 8)));
            if (match) { atomicAdd(&hist[(key >> shift) & 0xFFu], 1u); }
        }
        __syncthreads();
        if (tid == 0) {
            int cum   = 0;
            int digit = 0;
            int rank  = remaining;
            for (int d = 255; d >= 0; --d) {
                const int h = static_cast<int>(hist[d]);
                if (cum + h >= rank) {
                    digit     = d;
                    remaining = rank - cum;
                    break;
                }
                cum += h;
            }
            prefix_bits =
                (pref & ~(0xFFu << shift)) | (static_cast<std::uint32_t>(digit) << shift);
        }
        __syncthreads();
    }

    const std::uint32_t threshold = prefix_bits;
    const int need_equal          = remaining;

    __shared__ int equal_seen;
    __shared__ int warp_totals[8];
    if (tid == 0) { equal_seen = 0; }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int base = 0; base < num_blocks; base += 256) {
        const int b             = base + tid;
        const bool valid        = b < num_blocks;
        const std::uint32_t key = valid ? sortable_key(col[b]) : 0u;
        const bool is_equal     = valid && key == threshold;
        const unsigned eq_mask  = __ballot_sync(0xFFFFFFFFU, is_equal);
        if (lane == 0) { warp_totals[warp] = __popc(eq_mask); }
        __syncthreads();
        int warp_prefix = 0, chunk_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { warp_prefix += warp_totals[w]; }
            chunk_total += warp_totals[w];
        }
        const int rank = equal_seen + warp_prefix + __popc(eq_mask & ((1U << lane) - 1U));
        if (valid) {
            const bool sel = (key > empty_key) &&
                             (key > threshold || (is_equal && threshold > empty_key && rank < need_equal));
            if (byte_aligned) {
                write_aligned_block(b, sel);
            } else {
                col[b] = sel ? 1.0F : 0.0F;
            }
        }
        __syncthreads();
        if (tid == 0) { equal_seen += chunk_total; }
        __syncthreads();
    }
    if (!byte_aligned) { pack_unaligned(); }
}

// ---------------------------------------------------------------------------------------------
// 7. SM120a Tensor Core MQA Sparse Latent Attention (16 heads/CTA, 4 warps x 128 dims, D=512,
//    native NVFP4 compressed KV + BF16 sliding window + two-term BF16 PV + FlashDecoding Split-KV)

int resolve_attention_splits(int columns, int requested_splits) {
    if (requested_splits > 0) { return std::min(requested_splits, 16); }
    if (columns <= 8) { return 8; }
    if (columns <= 16) { return 4; }
    return 1;
}

std::size_t align256(std::size_t n) { return (n + 255) / 256 * 256; }

__global__ __launch_bounds__(128) void paged_sparse_attention_tc_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ window_kv,
    const bf16* __restrict__ window_ring, const std::uint8_t* __restrict__ comp_data_pages,
    const std::uint8_t* __restrict__ comp_scale_pages, const std::int32_t* __restrict__ topk_indices,
    const std::int32_t* __restrict__ topk_counts, const float* __restrict__ attn_sink,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables, int pages_per_row, int heads, int window,
    int comp_ratio, int topk_stride, int width, int columns, int splits, float scale,
    float* __restrict__ partial_o, float* __restrict__ partial_ml, bf16* __restrict__ out) {
    constexpr int kD       = 512;
    constexpr int kKStride = 520; // 512 + 8 -> 16B aligned & 0 bank conflicts on QK^T and ldmatrix_x2_t

    __shared__ bf16 smem_k[16][kKStride];
    __shared__ float smem_scores[4][16][16];
    __shared__ bf16 smem_p_hi[16][16];
    __shared__ bf16 smem_p_lo[16][16];
    __shared__ float smem_m[16];
    __shared__ float smem_l[16];
    __shared__ float smem_alpha[16];

    const int h0    = static_cast<int>(blockIdx.x) * 16;
    const int c     = static_cast<int>(blockIdx.y);
    const int s_idx = static_cast<int>(blockIdx.z);
    if (c >= columns) { return; }

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2; // 0..7
    const int ltid    = lane & 3;  // 0..3

    const int b         = c / width;
    const int row       = table_rows[b];
    const int p         = positions[c];
    const int p_chunk0  = positions[b * width];
    const int win_first = max(0, p - window + 1);
    const int win_count = p - win_first + 1;
    const int win_tiles = (win_count + 15) >> 4;

    int comp_count = 0;
    bool comp_dense = false;
    if (comp_data_pages != nullptr && topk_counts != nullptr) {
        const int cnt = topk_counts[c];
        if (cnt < 0) {
            comp_dense = true;
            comp_count = (p + 1) / comp_ratio;
        } else {
            comp_count = cnt;
        }
    }
    const int comp_tiles  = (comp_count + 15) >> 4;
    const int total_tiles = win_tiles + comp_tiles;

    const int t_start = (total_tiles * s_idx) / splits;
    const int t_end   = (total_tiles * (s_idx + 1)) / splits;

    if (t_start >= t_end) {
        if (splits > 1 && tid < 16) {
            const std::size_t ml_idx =
                ((static_cast<std::size_t>(c) * heads + h0 + tid) * splits + s_idx) * 2;
            partial_ml[ml_idx]     = -INFINITY;
            partial_ml[ml_idx + 1] = 0.0F;
        }
        return;
    }

    if (tid < 16) {
        smem_m[tid] = -INFINITY;
        smem_l[tid] = 0.0F;
    }

    // Load Q for this warp's 16 heads x 128 dims into registers (pinned for entire key loop).
    const bf16* q_col = q + static_cast<std::size_t>(c) * heads * kD;
    const int d_base  = warp_id * 128;
    unsigned q_reg[8][4];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int k0 = d_base + kt * 16;
        q_reg[kt][0] = *reinterpret_cast<const unsigned*>(&q_col[(h0 + g) * kD + k0 + 2 * ltid]);
        q_reg[kt][1] = *reinterpret_cast<const unsigned*>(&q_col[(h0 + g + 8) * kD + k0 + 2 * ltid]);
        q_reg[kt][2] = *reinterpret_cast<const unsigned*>(&q_col[(h0 + g) * kD + k0 + 2 * ltid + 8]);
        q_reg[kt][3] =
            *reinterpret_cast<const unsigned*>(&q_col[(h0 + g + 8) * kD + k0 + 2 * ltid + 8]);
    }

    float o_acc[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0F;
        o_acc[dn][1] = 0.0F;
        o_acc[dn][2] = 0.0F;
        o_acc[dn][3] = 0.0F;
    }

    const bf16* ring_row         = window_ring + static_cast<std::size_t>(row) * window * kD;
    const bf16* win_seq          = window_kv + static_cast<std::size_t>(b * width) * kD;
    const std::int32_t* row_tbl  = block_tables + static_cast<std::size_t>(row) * pages_per_row;
    const std::int32_t* topk_col = (topk_indices != nullptr)
                                       ? (topk_indices + static_cast<std::size_t>(c) * topk_stride)
                                       : nullptr;
    const int slots_per_page     = kPageTokens / max(comp_ratio, 1);

    const int load_key   = tid >> 3; // 0..15
    const int load_chunk = tid & 7;  // 0..7
    const int hw_id      = tid >> 4; // 0..7 (half-warp id for softmax)
    const int hw_lane    = tid & 15; // 0..15 (key slot inside tile for softmax)

    for (int tile = t_start; tile < t_end; ++tile) {
        int tile_len         = 0;
        unsigned valid_mask  = 0xFFFFu;

        if (tile < win_tiles) {
            // Window KV tile (BF16).
            const int k_base = tile * 16;
            tile_len         = min(16, win_count - k_base);
            valid_mask       = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);
            if (load_key < tile_len) {
                const int qpos = win_first + k_base + load_key;
                const bf16* src = (qpos >= p_chunk0)
                                      ? (win_seq + static_cast<std::size_t>(qpos - p_chunk0) * kD)
                                      : (ring_row + static_cast<std::size_t>(qpos % window) * kD);
                const auto* src4 = reinterpret_cast<const uint4*>(src);
                auto* dst4       = reinterpret_cast<uint4*>(&smem_k[load_key][0]);
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int idx = load_chunk + u * 8;
                    dst4[idx]     = src4[idx];
                }
            } else {
                auto* dst4       = reinterpret_cast<uint4*>(&smem_k[load_key][0]);
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int u = 0; u < 8; ++u) { dst4[load_chunk + u * 8] = zero; }
            }
        } else {
            // Compressed KV tile (native NVFP4: 256 B data + 32 B E4M3 scales per slot).
            const int c_tile = tile - win_tiles;
            const int k_base = c_tile * 16;
            tile_len         = min(16, comp_count - k_base);

            int j = -1;
            if (load_key < tile_len) {
                j = comp_dense ? (k_base + load_key) : topk_col[k_base + load_key];
            }
            if (j >= 0) {
                const int log_page       = (j * comp_ratio) >> 6;
                const int slot           = j & (slots_per_page - 1);
                const int phys_page      = row_tbl[log_page];
                const std::size_t g_slot = static_cast<std::size_t>(phys_page) * slots_per_page + slot;
                const std::uint8_t* dp   = comp_data_pages + g_slot * 256;
                const std::uint8_t* sp   = comp_scale_pages + g_slot * 32;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int blk        = load_chunk + u * 8; // 0..31 (16 dims each)
                    const float sc       = fp8_e4m3_to_f32(sp[blk]);
                    const uint2 packed   = *reinterpret_cast<const uint2*>(dp + blk * 8);
                    __nv_bfloat162 out_p[8];
                    const unsigned w0 = packed.x;
                    const unsigned w1 = packed.y;
#pragma unroll
                    for (int b_i = 0; b_i < 4; ++b_i) {
                        const unsigned h2_0 = cvt_e2m1x2_f16x2(static_cast<std::uint8_t>(w0 >> (b_i * 8)));
                        const float2 f0     = __half22float2(*reinterpret_cast<const __half2*>(&h2_0));
                        out_p[b_i]          = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);

                        const unsigned h2_1 = cvt_e2m1x2_f16x2(static_cast<std::uint8_t>(w1 >> (b_i * 8)));
                        const float2 f1     = __half22float2(*reinterpret_cast<const __half2*>(&h2_1));
                        out_p[4 + b_i]      = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
                    }
                    auto* dst4 = reinterpret_cast<uint4*>(&smem_k[load_key][blk * 16]);
                    dst4[0]    = *reinterpret_cast<const uint4*>(&out_p[0]);
                    dst4[1]    = *reinterpret_cast<const uint4*>(&out_p[4]);
                }
            } else {
                auto* dst4       = reinterpret_cast<uint4*>(&smem_k[load_key][0]);
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int u = 0; u < 8; ++u) { dst4[load_chunk + u * 8] = zero; }
            }

            // Build exact 16-bit valid mask for the tile (handling any -1 slots safely).
            valid_mask = 0u;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < tile_len) {
                    const int jk = comp_dense ? (k_base + k) : topk_col[k_base + k];
                    if (jk >= 0) { valid_mask |= (1u << k); }
                }
            }
        }
        __syncthreads();

        if (valid_mask == 0u) { continue; }

        // Q x K^T on BF16 Tensor Cores (each warp covers its 128 dims = 8 K-tiles).
        float s_lo[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float s_hi[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k0 = d_base + kt * 16;
            const unsigned b0_lo = *reinterpret_cast<const unsigned*>(&smem_k[g][k0 + 2 * ltid]);
            const unsigned b1_lo =
                *reinterpret_cast<const unsigned*>(&smem_k[g][k0 + 2 * ltid + 8]);
            mma_bf16(s_lo[0], s_lo[1], s_lo[2], s_lo[3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2],
                     q_reg[kt][3], b0_lo, b1_lo);

            const unsigned b0_hi =
                *reinterpret_cast<const unsigned*>(&smem_k[g + 8][k0 + 2 * ltid]);
            const unsigned b1_hi =
                *reinterpret_cast<const unsigned*>(&smem_k[g + 8][k0 + 2 * ltid + 8]);
            mma_bf16(s_hi[0], s_hi[1], s_hi[2], s_hi[3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2],
                     q_reg[kt][3], b0_hi, b1_hi);
        }

        const int col0                       = ltid * 2;
        smem_scores[warp_id][g][col0]        = s_lo[0];
        smem_scores[warp_id][g][col0 + 1]    = s_lo[1];
        smem_scores[warp_id][g + 8][col0]    = s_lo[2];
        smem_scores[warp_id][g + 8][col0 + 1] = s_lo[3];
        smem_scores[warp_id][g][8 + col0]        = s_hi[0];
        smem_scores[warp_id][g][8 + col0 + 1]    = s_hi[1];
        smem_scores[warp_id][g + 8][8 + col0]    = s_hi[2];
        smem_scores[warp_id][g + 8][8 + col0 + 1] = s_hi[3];
        __syncthreads();

        // Online FP32 softmax across the 16 heads x 16 keys (8 half-warps x 2 heads each).
        const bool k_ok = ((valid_mask >> hw_lane) & 1u) != 0u;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = hw_id + hh * 8;
            float sc    = -INFINITY;
            if (k_ok) {
                sc = (smem_scores[0][h][hw_lane] + smem_scores[1][h][hw_lane] +
                      smem_scores[2][h][hw_lane] + smem_scores[3][h][hw_lane]) *
                     scale;
            }
            float tile_m = sc;
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 8));
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 4));
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 2));
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 1));

            const float m_old = smem_m[h];
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old == -INFINITY) ? 0.0F : expf(m_old - m_new);
            const float p_val = k_ok ? expf(sc - m_new) : 0.0F;

            float tile_l = p_val;
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 8);
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 4);
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 2);
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 1);

            if (hw_lane == 0) {
                smem_m[h]     = m_new;
                smem_l[h]     = smem_l[h] * alpha + tile_l;
                smem_alpha[h] = alpha;
            }
            const bf16 p_hi    = __float2bfloat16_rn(p_val);
            const bf16 p_lo    = __float2bfloat16_rn(p_val - __bfloat162float(p_hi));
            smem_p_hi[h][hw_lane] = p_hi;
            smem_p_lo[h][hw_lane] = p_lo;
        }
        __syncthreads();

        // Rescale O accumulators by alpha and run two-term BF16 P x V on Tensor Cores.
        const float a_r0 = smem_alpha[g];
        const float a_r1 = smem_alpha[g + 8];
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o_acc[dn][0] *= a_r0;
            o_acc[dn][1] *= a_r0;
            o_acc[dn][2] *= a_r1;
            o_acc[dn][3] *= a_r1;
        }

        const unsigned pa_hi0 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g][2 * ltid]);
        const unsigned pa_hi1 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g + 8][2 * ltid]);
        const unsigned pa_hi2 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g][2 * ltid + 8]);
        const unsigned pa_hi3 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g + 8][2 * ltid + 8]);

        const unsigned pa_lo0 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g][2 * ltid]);
        const unsigned pa_lo1 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g + 8][2 * ltid]);
        const unsigned pa_lo2 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g][2 * ltid + 8]);
        const unsigned pa_lo3 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g + 8][2 * ltid + 8]);

        const int v_row = lane & 15;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int d0 = d_base + dn * 8;
            unsigned vb0, vb1;
            ldmatrix_x2_t(vb0, vb1, smem_addr(&smem_k[v_row][d0]));
            mma_bf16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3], pa_hi0, pa_hi1, pa_hi2,
                     pa_hi3, vb0, vb1);
            mma_bf16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3], pa_lo0, pa_lo1, pa_lo2,
                     pa_lo3, vb0, vb1);
        }
        __syncthreads();
    }

    // Epilogue: single-split writes BF16 directly with attn_sink; multi-split writes FP32 partials.
    if (splits == 1) {
        const float l0    = smem_l[g] + expf(attn_sink[h0 + g] - smem_m[g]);
        const float l1    = smem_l[g + 8] + expf(attn_sink[h0 + g + 8] - smem_m[g + 8]);
        const float inv0  = l0 > 0.0F ? (1.0F / l0) : 0.0F;
        const float inv1  = l1 > 0.0F ? (1.0F / l1) : 0.0F;
        bf16* out_col     = out + static_cast<std::size_t>(c) * heads * kD;
        bf16* out_r0      = out_col + static_cast<std::size_t>(h0 + g) * kD + d_base;
        bf16* out_r1      = out_col + static_cast<std::size_t>(h0 + g + 8) * kD + d_base;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int off = dn * 8 + ltid * 2;
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + off) =
                __floats2bfloat162_rn(o_acc[dn][0] * inv0, o_acc[dn][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + off) =
                __floats2bfloat162_rn(o_acc[dn][2] * inv1, o_acc[dn][3] * inv1);
        }
    } else {
        if (tid < 16) {
            const std::size_t ml_idx =
                ((static_cast<std::size_t>(c) * heads + h0 + tid) * splits + s_idx) * 2;
            partial_ml[ml_idx]     = smem_m[tid];
            partial_ml[ml_idx + 1] = smem_l[tid];
        }
        float* po_r0 = partial_o +
                       ((static_cast<std::size_t>(c) * heads + h0 + g) * splits + s_idx) * kD +
                       d_base;
        float* po_r1 = partial_o +
                       ((static_cast<std::size_t>(c) * heads + h0 + g + 8) * splits + s_idx) * kD +
                       d_base;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int off = dn * 8 + ltid * 2;
            *reinterpret_cast<float2*>(po_r0 + off) = make_float2(o_acc[dn][0], o_acc[dn][1]);
            *reinterpret_cast<float2*>(po_r1 + off) = make_float2(o_acc[dn][2], o_acc[dn][3]);
        }
    }
}

// Deterministic split-KV merge kernel (1 warp per (head, column), D=512 = 16 dims/lane).
__global__ __launch_bounds__(128) void paged_sparse_attention_merge_kernel(
    const float* __restrict__ partial_o, const float* __restrict__ partial_ml,
    const float* __restrict__ attn_sink, int heads, int columns, int splits,
    bf16* __restrict__ out) {
    constexpr int kD        = 512;
    const int warp_global   = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= heads * columns) { return; }

    const int c = warp_global / heads;
    const int h = warp_global - c * heads;

    const float* ml_base =
        partial_ml + (static_cast<std::size_t>(c) * heads + h) * splits * 2;
    float m_glob = -INFINITY;
    for (int s = 0; s < splits; ++s) { m_glob = fmaxf(m_glob, ml_base[s * 2]); }

    float l_glob   = 0.0F;
    float w_s[16];
    for (int s = 0; s < splits; ++s) {
        const float ms = ml_base[s * 2];
        const float ls = ml_base[s * 2 + 1];
        const float ws = (ms == -INFINITY || ls == 0.0F) ? 0.0F : expf(ms - m_glob);
        w_s[s]         = ws;
        l_glob += ls * ws;
    }
    l_glob += expf(attn_sink[h] - m_glob);
    const float inv_l = l_glob > 0.0F ? (1.0F / l_glob) : 0.0F;

    const float* po_base =
        partial_o + (static_cast<std::size_t>(c) * heads + h) * splits * kD;
    bf16* out_row = out + (static_cast<std::size_t>(c) * heads + h) * kD;

    // 32 lanes x 16 dims (4 float4s per lane).
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        const int d = chunk * 128 + lane * 4;
        float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
        for (int s = 0; s < splits; ++s) {
            const float ws = w_s[s];
            if (ws == 0.0F) { continue; }
            const float4 v =
                *reinterpret_cast<const float4*>(po_base + static_cast<std::size_t>(s) * kD + d);
            a0 = fmaf(ws, v.x, a0);
            a1 = fmaf(ws, v.y, a1);
            a2 = fmaf(ws, v.z, a2);
            a3 = fmaf(ws, v.w, a3);
        }
        const __nv_bfloat162 lo = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
        uint2 packed;
        packed.x                                       = *reinterpret_cast<const unsigned*>(&lo);
        packed.y                                       = *reinterpret_cast<const unsigned*>(&hi);
        *reinterpret_cast<uint2*>(out_row + d)         = packed;
    }
}

// ---------------------------------------------------------------------------------------------
// 8. Batched sliding window ring write

__global__ __launch_bounds__(128) void window_ring_write_batched_kernel(
    const bf16* __restrict__ window_kv, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows, int head_dim, int window, int width, int batch,
    bf16* __restrict__ ring) {
    const int b    = static_cast<int>(blockIdx.x);
    const int w_lo = max(0, width - window);
    const int w    = w_lo + static_cast<int>(blockIdx.y);
    const int d8   = static_cast<int>(threadIdx.x); // 8 BF16s = 1 uint4 per thread (64 threads for D=512)
    if (b >= batch || w >= width) { return; }

    const int c    = b * width + w;
    const int row  = table_rows[b];
    const int slot = positions[c] % window;

    const int d_vec4 = head_dim >> 3;
    const auto* src4 =
        reinterpret_cast<const uint4*>(window_kv + static_cast<std::size_t>(c) * head_dim);
    auto* dst4 = reinterpret_cast<uint4*>(
        ring + (static_cast<std::size_t>(row) * window + slot) * head_dim);
    for (int i = d8; i < d_vec4; i += 128) { dst4[i] = src4[i]; }
}

__global__ __launch_bounds__(128) void window_ring_write_committed_kernel(
    const bf16* __restrict__ window_kv, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ counts,
    int head_dim, int window, int width, int batch, bf16* __restrict__ ring) {
    const int b = static_cast<int>(blockIdx.x);
    if (b >= batch) { return; }
    const int cnt = min(width, counts[b]);
    if (cnt <= 0) { return; }
    const int w_lo = max(0, cnt - window);
    const int w    = w_lo + static_cast<int>(blockIdx.y);
    if (w >= cnt) { return; }
    const int d8 = static_cast<int>(threadIdx.x);

    const int c    = b * width + w;
    const int row  = table_rows[b];
    const int slot = positions[c] % window;

    const int d_vec4 = head_dim >> 3;
    const auto* src4 =
        reinterpret_cast<const uint4*>(window_kv + static_cast<std::size_t>(c) * head_dim);
    auto* dst4 = reinterpret_cast<uint4*>(
        ring + (static_cast<std::size_t>(row) * window + slot) * head_dim);
    for (int i = d8; i < d_vec4; i += 128) { dst4[i] = src4[i]; }
}

// ---------------------------------------------------------------------------------------------
// 9. Non-causal sliding-window + block Tensor Core MQA attention

__global__ __launch_bounds__(128) void window_block_attention_tc_kernel(
    const bf16* __restrict__ q, const bf16* __restrict__ block_kv,
    const bf16* __restrict__ window_ring, const float* __restrict__ attn_sink,
    const std::int32_t* __restrict__ frontiers, const std::int32_t* __restrict__ table_rows,
    int heads, int window, int block_size, int columns, int splits, float scale,
    float* __restrict__ partial_o, float* __restrict__ partial_ml, bf16* __restrict__ out) {
    constexpr int kD       = 512;
    constexpr int kKStride = 520;

    __shared__ bf16 smem_k[16][kKStride];
    __shared__ float smem_scores[4][16][16];
    __shared__ bf16 smem_p_hi[16][16];
    __shared__ bf16 smem_p_lo[16][16];
    __shared__ float smem_m[16];
    __shared__ float smem_l[16];
    __shared__ float smem_alpha[16];

    const int h0    = static_cast<int>(blockIdx.x) * 16;
    const int c     = static_cast<int>(blockIdx.y);
    const int s_idx = static_cast<int>(blockIdx.z);
    if (c >= columns) { return; }

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int ltid    = lane & 3;

    const int b           = c / block_size;
    const int row         = table_rows[b];
    const int ctx_count   = min(window, max(0, frontiers[b]));
    const int total_keys  = ctx_count + block_size;
    const int total_tiles = (total_keys + 15) >> 4;

    const int t_start = (total_tiles * s_idx) / splits;
    const int t_end   = (total_tiles * (s_idx + 1)) / splits;

    if (t_start >= t_end) {
        if (splits > 1 && tid < 16) {
            const std::size_t ml_idx =
                ((static_cast<std::size_t>(c) * heads + h0 + tid) * splits + s_idx) * 2;
            partial_ml[ml_idx]     = -INFINITY;
            partial_ml[ml_idx + 1] = 0.0F;
        }
        return;
    }

    if (tid < 16) {
        smem_m[tid] = -INFINITY;
        smem_l[tid] = 0.0F;
    }

    const bf16* q_col = q + static_cast<std::size_t>(c) * heads * kD;
    const int d_base  = warp_id * 128;
    unsigned q_reg[8][4];
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int k0 = d_base + kt * 16;
        q_reg[kt][0] = *reinterpret_cast<const unsigned*>(&q_col[(h0 + g) * kD + k0 + 2 * ltid]);
        q_reg[kt][1] = *reinterpret_cast<const unsigned*>(&q_col[(h0 + g + 8) * kD + k0 + 2 * ltid]);
        q_reg[kt][2] = *reinterpret_cast<const unsigned*>(&q_col[(h0 + g) * kD + k0 + 2 * ltid + 8]);
        q_reg[kt][3] =
            *reinterpret_cast<const unsigned*>(&q_col[(h0 + g + 8) * kD + k0 + 2 * ltid + 8]);
    }

    float o_acc[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0F;
        o_acc[dn][1] = 0.0F;
        o_acc[dn][2] = 0.0F;
        o_acc[dn][3] = 0.0F;
    }

    const bf16* ring_row = window_ring + static_cast<std::size_t>(row) * window * kD;
    const bf16* blk_seq  = block_kv + static_cast<std::size_t>(b * block_size) * kD;

    const int load_key   = tid >> 3;
    const int load_chunk = tid & 7;
    const int hw_id      = tid >> 4;
    const int hw_lane    = tid & 15;

    for (int tile = t_start; tile < t_end; ++tile) {
        const int k_base          = tile * 16;
        const int tile_len        = min(16, total_keys - k_base);
        const unsigned valid_mask = (tile_len == 16) ? 0xFFFFu : ((1u << tile_len) - 1u);

        if (load_key < tile_len) {
            const int k_idx = k_base + load_key;
            const bf16* src = (k_idx < ctx_count)
                                  ? (ring_row + static_cast<std::size_t>(k_idx) * kD)
                                  : (blk_seq + static_cast<std::size_t>(k_idx - ctx_count) * kD);
            const auto* src4 = reinterpret_cast<const uint4*>(src);
            auto* dst4       = reinterpret_cast<uint4*>(&smem_k[load_key][0]);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int idx = load_chunk + u * 8;
                dst4[idx]     = src4[idx];
            }
        } else {
            auto* dst4       = reinterpret_cast<uint4*>(&smem_k[load_key][0]);
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int u = 0; u < 8; ++u) { dst4[load_chunk + u * 8] = zero; }
        }
        __syncthreads();

        float s_lo[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        float s_hi[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k0 = d_base + kt * 16;
            const unsigned b0_lo = *reinterpret_cast<const unsigned*>(&smem_k[g][k0 + 2 * ltid]);
            const unsigned b1_lo =
                *reinterpret_cast<const unsigned*>(&smem_k[g][k0 + 2 * ltid + 8]);
            mma_bf16(s_lo[0], s_lo[1], s_lo[2], s_lo[3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2],
                     q_reg[kt][3], b0_lo, b1_lo);

            const unsigned b0_hi =
                *reinterpret_cast<const unsigned*>(&smem_k[g + 8][k0 + 2 * ltid]);
            const unsigned b1_hi =
                *reinterpret_cast<const unsigned*>(&smem_k[g + 8][k0 + 2 * ltid + 8]);
            mma_bf16(s_hi[0], s_hi[1], s_hi[2], s_hi[3], q_reg[kt][0], q_reg[kt][1], q_reg[kt][2],
                     q_reg[kt][3], b0_hi, b1_hi);
        }

        const int col0                            = ltid * 2;
        smem_scores[warp_id][g][col0]             = s_lo[0];
        smem_scores[warp_id][g][col0 + 1]         = s_lo[1];
        smem_scores[warp_id][g + 8][col0]         = s_lo[2];
        smem_scores[warp_id][g + 8][col0 + 1]     = s_lo[3];
        smem_scores[warp_id][g][8 + col0]         = s_hi[0];
        smem_scores[warp_id][g][8 + col0 + 1]     = s_hi[1];
        smem_scores[warp_id][g + 8][8 + col0]     = s_hi[2];
        smem_scores[warp_id][g + 8][8 + col0 + 1] = s_hi[3];
        __syncthreads();

        const bool k_ok = ((valid_mask >> hw_lane) & 1u) != 0u;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = hw_id + hh * 8;
            float sc    = -INFINITY;
            if (k_ok) {
                sc = (smem_scores[0][h][hw_lane] + smem_scores[1][h][hw_lane] +
                      smem_scores[2][h][hw_lane] + smem_scores[3][h][hw_lane]) *
                     scale;
            }
            float tile_m = sc;
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 8));
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 4));
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 2));
            tile_m       = fmaxf(tile_m, __shfl_xor_sync(0xFFFFFFFFU, tile_m, 1));

            const float m_old = smem_m[h];
            const float m_new = fmaxf(m_old, tile_m);
            const float alpha = (m_old == -INFINITY) ? 0.0F : expf(m_old - m_new);
            const float p_val = k_ok ? expf(sc - m_new) : 0.0F;

            float tile_l = p_val;
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 8);
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 4);
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 2);
            tile_l += __shfl_xor_sync(0xFFFFFFFFU, tile_l, 1);

            if (hw_lane == 0) {
                smem_m[h]     = m_new;
                smem_l[h]     = smem_l[h] * alpha + tile_l;
                smem_alpha[h] = alpha;
            }
            const bf16 p_hi       = __float2bfloat16_rn(p_val);
            const bf16 p_lo       = __float2bfloat16_rn(p_val - __bfloat162float(p_hi));
            smem_p_hi[h][hw_lane] = p_hi;
            smem_p_lo[h][hw_lane] = p_lo;
        }
        __syncthreads();

        const float a_r0 = smem_alpha[g];
        const float a_r1 = smem_alpha[g + 8];
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o_acc[dn][0] *= a_r0;
            o_acc[dn][1] *= a_r0;
            o_acc[dn][2] *= a_r1;
            o_acc[dn][3] *= a_r1;
        }

        const unsigned pa_hi0 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g][2 * ltid]);
        const unsigned pa_hi1 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g + 8][2 * ltid]);
        const unsigned pa_hi2 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g][2 * ltid + 8]);
        const unsigned pa_hi3 = *reinterpret_cast<const unsigned*>(&smem_p_hi[g + 8][2 * ltid + 8]);

        const unsigned pa_lo0 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g][2 * ltid]);
        const unsigned pa_lo1 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g + 8][2 * ltid]);
        const unsigned pa_lo2 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g][2 * ltid + 8]);
        const unsigned pa_lo3 = *reinterpret_cast<const unsigned*>(&smem_p_lo[g + 8][2 * ltid + 8]);

        const int v_row = lane & 15;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int d0 = d_base + dn * 8;
            unsigned vb0, vb1;
            ldmatrix_x2_t(vb0, vb1, smem_addr(&smem_k[v_row][d0]));
            mma_bf16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3], pa_hi0, pa_hi1, pa_hi2,
                     pa_hi3, vb0, vb1);
            mma_bf16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3], pa_lo0, pa_lo1, pa_lo2,
                     pa_lo3, vb0, vb1);
        }
        __syncthreads();
    }

    if (splits == 1) {
        const float l0   = smem_l[g] + expf(attn_sink[h0 + g] - smem_m[g]);
        const float l1   = smem_l[g + 8] + expf(attn_sink[h0 + g + 8] - smem_m[g + 8]);
        const float inv0 = l0 > 0.0F ? (1.0F / l0) : 0.0F;
        const float inv1 = l1 > 0.0F ? (1.0F / l1) : 0.0F;
        bf16* out_col    = out + static_cast<std::size_t>(c) * heads * kD;
        bf16* out_r0     = out_col + static_cast<std::size_t>(h0 + g) * kD + d_base;
        bf16* out_r1     = out_col + static_cast<std::size_t>(h0 + g + 8) * kD + d_base;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int off = dn * 8 + ltid * 2;
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + off) =
                __floats2bfloat162_rn(o_acc[dn][0] * inv0, o_acc[dn][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + off) =
                __floats2bfloat162_rn(o_acc[dn][2] * inv1, o_acc[dn][3] * inv1);
        }
    } else {
        if (tid < 16) {
            const std::size_t ml_idx =
                ((static_cast<std::size_t>(c) * heads + h0 + tid) * splits + s_idx) * 2;
            partial_ml[ml_idx]     = smem_m[tid];
            partial_ml[ml_idx + 1] = smem_l[tid];
        }
        float* po_r0 = partial_o +
                       ((static_cast<std::size_t>(c) * heads + h0 + g) * splits + s_idx) * kD +
                       d_base;
        float* po_r1 = partial_o +
                       ((static_cast<std::size_t>(c) * heads + h0 + g + 8) * splits + s_idx) * kD +
                       d_base;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int off = dn * 8 + ltid * 2;
            *reinterpret_cast<float2*>(po_r0 + off) = make_float2(o_acc[dn][0], o_acc[dn][1]);
            *reinterpret_cast<float2*>(po_r1 + off) = make_float2(o_acc[dn][2], o_acc[dn][3]);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Public API

void compressor_pool_norm_batched(const Tensor& kv_proj, const Tensor* score_proj,
                                  const Tensor& norm_weight, float eps, std::int32_t ratio,
                                  const LatentBatch& batch, Tensor* state_kv, Tensor* state_score,
                                  Tensor& latent_norm, cudaStream_t stream, bool update_state) {
    validate_batch(batch, "compressor_pool_norm_batched");
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(kv_proj, DType::FP32) || !contiguous_1d(norm_weight, DType::BF16) ||
        !contiguous_2d(latent_norm, DType::BF16) || ratio <= 0 || !(eps > 0.0F)) {
        throw std::invalid_argument("compressor_pool_norm_batched: invalid tensors or ratio");
    }
    const int depth = kv_proj.ne[0];
    if (kv_proj.ne[1] != cols || norm_weight.ne[0] != depth || latent_norm.ne[0] != depth ||
        latent_norm.ne[1] != cols) {
        throw std::invalid_argument("compressor_pool_norm_batched: shape mismatch");
    }
    const std::size_t smem = static_cast<std::size_t>(depth) * sizeof(bf16);
    if (ratio == 1) {
        compressor_ratio1_norm_kernel<<<cols, 128, smem, stream>>>(
            static_cast<const float*>(kv_proj.data), static_cast<const bf16*>(norm_weight.data),
            depth, cols, eps, static_cast<bf16*>(latent_norm.data));
        check_cuda("compressor_pool_norm_batched(ratio=1)");
        return;
    }
    if (score_proj == nullptr || !contiguous_2d(*score_proj, DType::FP32) ||
        score_proj->ne[0] != depth || score_proj->ne[1] != cols || state_kv == nullptr ||
        state_score == nullptr || state_kv->data == nullptr || state_kv->dtype != DType::FP32 ||
        !state_kv->is_contiguous() || state_score->data == nullptr ||
        state_score->dtype != DType::FP32 || !state_score->is_contiguous() ||
        state_kv->ne[0] != depth || state_kv->ne[1] != ratio || state_score->ne[0] != depth ||
        state_score->ne[1] != ratio) {
        throw std::invalid_argument("compressor_pool_norm_batched: invalid score/state tensors");
    }
    compressor_pool_norm_kernel<<<cols, 128, smem, stream>>>(
        static_cast<const float*>(kv_proj.data), static_cast<const float*>(score_proj->data),
        static_cast<const float*>(state_kv->data), static_cast<const float*>(state_score->data),
        static_cast<const bf16*>(norm_weight.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        static_cast<const std::int32_t*>(batch.table_rows.data), depth, ratio, batch.width, cols,
        eps, static_cast<bf16*>(latent_norm.data));
    if (update_state) {
        compressor_state_update_kernel<<<dim3(batch.batch, (depth + 127) / 128), 128, 0, stream>>>(
            static_cast<const float*>(kv_proj.data), static_cast<const float*>(score_proj->data),
            static_cast<const std::int32_t*>(batch.positions.data),
            static_cast<const std::int32_t*>(batch.table_rows.data), depth, ratio, batch.width,
            batch.batch, static_cast<float*>(state_kv->data),
            static_cast<float*>(state_score->data));
    }
    check_cuda("compressor_pool_norm_batched");
}

void compressor_state_commit(const Tensor& kv_proj, const Tensor& score_proj,
                             const Tensor& positions, const Tensor& table_rows,
                             const Tensor& counts, std::int32_t batch, std::int32_t width,
                             std::int32_t ratio, Tensor& state_kv, Tensor& state_score,
                             cudaStream_t stream) {
    if (batch <= 0 || width <= 0 || ratio <= 1) {
        throw std::invalid_argument("compressor_state_commit: invalid batch/width/ratio");
    }
    const int cols = batch * width;
    if (!contiguous_2d(kv_proj, DType::FP32) || !contiguous_2d(score_proj, DType::FP32) ||
        !contiguous_1d(positions, DType::I32) || !contiguous_1d(table_rows, DType::I32) ||
        !contiguous_1d(counts, DType::I32) || state_kv.data == nullptr ||
        state_kv.dtype != DType::FP32 || !state_kv.is_contiguous() ||
        state_score.data == nullptr || state_score.dtype != DType::FP32 ||
        !state_score.is_contiguous()) {
        throw std::invalid_argument("compressor_state_commit: invalid tensors");
    }
    const int depth = kv_proj.ne[0];
    if (kv_proj.ne[1] != cols || score_proj.ne[0] != depth || score_proj.ne[1] != cols ||
        positions.ne[0] != cols || table_rows.ne[0] != batch || counts.ne[0] != batch ||
        state_kv.ne[0] != depth || state_kv.ne[1] != ratio || state_score.ne[0] != depth ||
        state_score.ne[1] != ratio) {
        throw std::invalid_argument("compressor_state_commit: shape mismatch");
    }
    compressor_state_commit_kernel<<<dim3(batch, (depth + 127) / 128), 128, 0, stream>>>(
        static_cast<const float*>(kv_proj.data), static_cast<const float*>(score_proj.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(table_rows.data),
        static_cast<const std::int32_t*>(counts.data), depth, ratio, width, batch,
        static_cast<float*>(state_kv.data), static_cast<float*>(state_score.data));
    check_cuda("compressor_state_commit");
}

void paged_index_k_append_mxfp4(const Tensor& k_raw, const Tensor& key_norm, float eps,
                                const ComplexRopeTable& rope_table, const LatentBatch& batch,
                                PagedFp4CacheView& cache, cudaStream_t stream) {
    validate_batch(batch, "paged_index_k_append_mxfp4");
    validate_fp4_cache(cache, 64, 4, "paged_index_k_append_mxfp4");
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(k_raw, DType::FP32) || !contiguous_1d(key_norm, DType::BF16) ||
        k_raw.ne[0] != 128 || k_raw.ne[1] != cols || key_norm.ne[0] != 128 || !(eps > 0.0F) ||
        rope_table.rotary_dim <= 0 || rope_table.rotary_dim > 128 || (rope_table.rotary_dim & 3) != 0) {
        throw std::invalid_argument("paged_index_k_append_mxfp4: invalid inputs");
    }
    paged_index_k_append_mxfp4_kernel<<<cols, 32, 0, stream>>>(
        static_cast<const float*>(k_raw.data), static_cast<const bf16*>(key_norm.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.block_tables.data), batch.block_tables.ne[0],
        cache.ratio, batch.width, cols, eps, rope_table,
        static_cast<std::uint8_t*>(cache.data_pages.data),
        static_cast<std::uint8_t*>(cache.scale_pages.data));
    check_cuda("paged_index_k_append_mxfp4");
}

void paged_compressed_kv_append_nvfp4(const Tensor& latent_norm, const ComplexRopeTable& rope_table,
                                      const LatentBatch& batch, PagedFp4CacheView& cache,
                                      cudaStream_t stream) {
    validate_batch(batch, "paged_compressed_kv_append_nvfp4");
    validate_fp4_cache(cache, 256, 32, "paged_compressed_kv_append_nvfp4");
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(latent_norm, DType::BF16) || latent_norm.ne[0] != 512 ||
        latent_norm.ne[1] != cols || rope_table.rotary_dim <= 0 || rope_table.rotary_dim > 512 ||
        (rope_table.rotary_dim & 3) != 0) {
        throw std::invalid_argument("paged_compressed_kv_append_nvfp4: invalid inputs");
    }
    paged_compressed_kv_append_nvfp4_kernel<<<cols, 128, 0, stream>>>(
        static_cast<const bf16*>(latent_norm.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.block_tables.data), batch.block_tables.ne[0],
        cache.ratio, batch.width, cols, rope_table,
        static_cast<std::uint8_t*>(cache.data_pages.data),
        static_cast<std::uint8_t*>(cache.scale_pages.data));
    check_cuda("paged_compressed_kv_append_nvfp4");
}

void index_q_rope_quant_mxfp4(const Tensor& q_bf16, const Tensor& positions, int heads,
                              int head_dim, const ComplexRopeTable& rope_table, Tensor& q_data,
                              Tensor& q_scales, cudaStream_t stream) {
    if (!contiguous_2d(q_bf16, DType::BF16) || !contiguous_1d(positions, DType::I32) ||
        !contiguous_2d(q_data, DType::U8) || !contiguous_2d(q_scales, DType::U8) || heads <= 0 ||
        head_dim != 128 || q_bf16.ne[0] != heads * 128 || positions.ne[0] != q_bf16.ne[1] ||
        q_data.ne[0] != heads * 64 || q_data.ne[1] != q_bf16.ne[1] ||
        q_scales.ne[0] != heads * 4 || q_scales.ne[1] != q_bf16.ne[1] ||
        rope_table.rotary_dim <= 0 || rope_table.rotary_dim > 128 || (rope_table.rotary_dim & 3) != 0) {
        throw std::invalid_argument("index_q_rope_quant_mxfp4: invalid inputs");
    }
    const int cols = q_bf16.ne[1];
    index_q_rope_quant_mxfp4_kernel<<<dim3(heads, cols), 32, 0, stream>>>(
        static_cast<const bf16*>(q_bf16.data), static_cast<const std::int32_t*>(positions.data),
        heads, cols, rope_table, static_cast<std::uint8_t*>(q_data.data),
        static_cast<std::uint8_t*>(q_scales.data));
    check_cuda("index_q_rope_quant_mxfp4");
}

void paged_indexer_scores_mxfp4(const Tensor& q_data, const Tensor& q_scales,
                                const PagedFp4CacheView& k_cache, const Tensor& weights,
                                const LatentBatch& batch, std::int32_t score_width,
                                float weight_scale, const Tensor* candidate_mask, Tensor& scores,
                                cudaStream_t stream) {
    validate_batch(batch, "paged_indexer_scores_mxfp4");
    validate_fp4_cache(k_cache, 64, 4, "paged_indexer_scores_mxfp4");
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(q_data, DType::U8) || !contiguous_2d(q_scales, DType::U8) ||
        !contiguous_2d(weights, DType::FP32) || !contiguous_2d(scores, DType::FP32) ||
        q_data.ne[0] != 32 * 64 || q_data.ne[1] != cols || q_scales.ne[0] != 32 * 4 ||
        q_scales.ne[1] != cols || weights.ne[0] != 32 || weights.ne[1] != cols ||
        score_width <= 0 || scores.ne[0] != score_width || scores.ne[1] != cols) {
        throw std::invalid_argument("paged_indexer_scores_mxfp4: shape mismatch");
    }
    const int mask_stride = (score_width + 7) / 8;
    if (candidate_mask != nullptr &&
        (!contiguous_2d(*candidate_mask, DType::U8) || candidate_mask->ne[0] != mask_stride ||
         candidate_mask->ne[1] != cols)) {
        throw std::invalid_argument("paged_indexer_scores_mxfp4: invalid candidate_mask");
    }
    const int key_blocks = (score_width + 127) / 128;
    paged_indexer_scores_mxfp4_kernel<<<dim3(key_blocks, cols), 128, 0, stream>>>(
        static_cast<const std::uint8_t*>(q_data.data),
        static_cast<const std::uint8_t*>(q_scales.data),
        static_cast<const std::uint8_t*>(k_cache.data_pages.data),
        static_cast<const std::uint8_t*>(k_cache.scale_pages.data),
        static_cast<const float*>(weights.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.block_tables.data), batch.block_tables.ne[0],
        k_cache.ratio, batch.width, cols, score_width, weight_scale,
        candidate_mask != nullptr ? static_cast<const std::uint8_t*>(candidate_mask->data) : nullptr,
        static_cast<float*>(scores.data));
    check_cuda("paged_indexer_scores_mxfp4");
}

void paged_indexer_candidate_blocks(const Tensor& scores, const Tensor& positions,
                                    std::int32_t ratio, std::int32_t score_width,
                                    std::int32_t block_size, std::int32_t topk_blocks,
                                    Tensor& block_scores, Tensor& mask, cudaStream_t stream) {
    if (!contiguous_2d(scores, DType::FP32) || !contiguous_1d(positions, DType::I32) ||
        !contiguous_2d(block_scores, DType::FP32) || !contiguous_2d(mask, DType::U8)) {
        throw std::invalid_argument("paged_indexer_candidate_blocks: invalid tensors");
    }
    const int cols        = positions.ne[0];
    const int num_blocks  = (score_width + block_size - 1) / block_size;
    const int mask_stride = (score_width + 7) / 8;
    if (ratio <= 0 || score_width <= 0 || block_size <= 0 || topk_blocks <= 0 ||
        scores.ne[0] != score_width || scores.ne[1] != cols || block_scores.ne[0] != num_blocks ||
        block_scores.ne[1] != cols || mask.ne[0] != mask_stride || mask.ne[1] != cols) {
        throw std::invalid_argument("paged_indexer_candidate_blocks: shape mismatch");
    }
    candidate_block_scores_kernel<<<dim3((num_blocks + 255) / 256, cols), 256, 0, stream>>>(
        static_cast<const float*>(scores.data), static_cast<const std::int32_t*>(positions.data),
        cols, ratio, score_width, block_size, num_blocks, static_cast<float*>(block_scores.data));
    candidate_blocks_select_kernel<<<cols, 256, 0, stream>>>(
        static_cast<float*>(block_scores.data), cols, score_width, block_size, num_blocks,
        topk_blocks, static_cast<std::uint8_t*>(mask.data));
    check_cuda("paged_indexer_candidate_blocks");
}

std::size_t paged_indexer_select_workspace_bytes(std::int32_t columns,
                                                 std::int32_t max_compress_len) {
    if (columns <= 0 || max_compress_len <= 0) {
        throw std::invalid_argument("paged_indexer_select_workspace_bytes: invalid extents");
    }
    return detail::topk_select_state_bytes(columns, max_compress_len);
}

void paged_indexer_select(const Tensor& scores, const Tensor& positions, std::int32_t ratio,
                          std::int32_t score_width, std::int32_t top_k,
                          std::int32_t max_compress_len, void* workspace,
                          std::size_t workspace_bytes, Tensor& selected, Tensor& counts,
                          cudaStream_t stream) {
    if (!contiguous_2d(scores, DType::FP32) || !contiguous_1d(positions, DType::I32) ||
        !contiguous_2d(selected, DType::I32) || !contiguous_1d(counts, DType::I32)) {
        throw std::invalid_argument("paged_indexer_select: invalid tensors");
    }
    const int cols = positions.ne[0];
    if (ratio <= 0 || score_width <= 0 || (score_width & 3) != 0 || top_k <= 0 ||
        max_compress_len <= 0 || score_width < max_compress_len + 1 || scores.ne[0] != score_width ||
        scores.ne[1] != cols || selected.ne[0] != top_k || selected.ne[1] != cols ||
        counts.ne[0] != cols) {
        throw std::invalid_argument("paged_indexer_select: shape mismatch");
    }
    const std::size_t need = detail::topk_select_state_bytes(cols, max_compress_len);
    if (workspace == nullptr || workspace_bytes < need) {
        throw std::invalid_argument("paged_indexer_select: insufficient workspace");
    }
    detail::exact_topk_select(static_cast<const std::int32_t*>(positions.data), ratio, top_k, 0,
                              cols, static_cast<const float*>(scores.data), score_width,
                              static_cast<std::uint32_t*>(workspace),
                              static_cast<std::int32_t*>(selected.data),
                              static_cast<std::int32_t*>(counts.data), max_compress_len, false,
                              stream);
    check_cuda("paged_indexer_select");
}

std::size_t paged_sparse_latent_attention_workspace_bytes(std::int32_t heads, std::int32_t head_dim,
                                                          std::int32_t columns,
                                                          std::int32_t splits) {
    if (heads <= 0 || (heads & 15) != 0 || head_dim != 512 || columns <= 0 || splits < 0) {
        throw std::invalid_argument("paged_sparse_latent_attention_workspace_bytes: invalid shape");
    }
    const int s = resolve_attention_splits(columns, splits);
    if (s <= 1) { return 0; }
    const std::size_t o_bytes =
        align256(static_cast<std::size_t>(columns) * heads * s * head_dim * sizeof(float));
    const std::size_t ml_bytes =
        align256(static_cast<std::size_t>(columns) * heads * s * 2 * sizeof(float));
    return o_bytes + ml_bytes;
}

void paged_sparse_latent_attention(const Tensor& q, const Tensor& window_kv,
                                   const WindowRingView& window_ring,
                                   const PagedFp4CacheView* compressed_kv,
                                   const Tensor* topk_indices, const Tensor* topk_counts,
                                   const Tensor& attn_sink, const LatentBatch& batch,
                                   std::int32_t window, float scale, std::int32_t splits,
                                   void* workspace, std::size_t workspace_bytes, Tensor& out,
                                   cudaStream_t stream) {
    validate_batch(batch, "paged_sparse_latent_attention");
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(q, DType::BF16) || !contiguous_2d(window_kv, DType::BF16) ||
        !contiguous_1d(attn_sink, DType::FP32) || !contiguous_2d(out, DType::BF16) ||
        window_ring.ring.data == nullptr || window_ring.ring.dtype != DType::BF16 ||
        !window_ring.ring.is_contiguous() || window_ring.ring.ne[3] != 1) {
        throw std::invalid_argument("paged_sparse_latent_attention: invalid tensor layout");
    }
    const int head_dim = window_kv.ne[0];
    if (head_dim != 512 || window <= 0 || q.ne[1] != cols || window_kv.ne[1] != cols ||
        out.ne[0] != q.ne[0] || out.ne[1] != cols || (q.ne[0] % head_dim) != 0 ||
        window_ring.ring.ne[0] != head_dim || window_ring.ring.ne[1] != window) {
        throw std::invalid_argument("paged_sparse_latent_attention: shape mismatch");
    }
    const int heads = q.ne[0] / head_dim;
    if ((heads & 15) != 0 || attn_sink.ne[0] != heads) {
        throw std::invalid_argument("paged_sparse_latent_attention: heads must be a multiple of 16");
    }
    int comp_ratio  = 1;
    int topk_stride = 0;
    if (compressed_kv != nullptr) {
        validate_fp4_cache(*compressed_kv, 256, 32, "paged_sparse_latent_attention");
        comp_ratio = compressed_kv->ratio;
        if (topk_counts == nullptr || !contiguous_1d(*topk_counts, DType::I32) ||
            topk_counts->ne[0] != cols) {
            throw std::invalid_argument("paged_sparse_latent_attention: invalid topk_counts");
        }
        if (topk_indices != nullptr) {
            if (!contiguous_2d(*topk_indices, DType::I32) || topk_indices->ne[1] != cols) {
                throw std::invalid_argument("paged_sparse_latent_attention: invalid topk_indices");
            }
            topk_stride = topk_indices->ne[0];
        }
    }

    const int s = resolve_attention_splits(cols, splits);
    float* partial_o  = nullptr;
    float* partial_ml = nullptr;
    if (s > 1) {
        const std::size_t o_bytes =
            align256(static_cast<std::size_t>(cols) * heads * s * head_dim * sizeof(float));
        const std::size_t need =
            o_bytes + align256(static_cast<std::size_t>(cols) * heads * s * 2 * sizeof(float));
        if (workspace == nullptr || workspace_bytes < need) {
            throw std::invalid_argument("paged_sparse_latent_attention: insufficient workspace");
        }
        auto* ws_bytes = static_cast<std::uint8_t*>(workspace);
        partial_o      = reinterpret_cast<float*>(ws_bytes);
        partial_ml     = reinterpret_cast<float*>(ws_bytes + o_bytes);
    }

    const dim3 grid(heads / 16, cols, s);
    paged_sparse_attention_tc_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const bf16*>(q.data), static_cast<const bf16*>(window_kv.data),
        static_cast<const bf16*>(window_ring.ring.data),
        compressed_kv != nullptr ? static_cast<const std::uint8_t*>(compressed_kv->data_pages.data)
                                 : nullptr,
        compressed_kv != nullptr ? static_cast<const std::uint8_t*>(compressed_kv->scale_pages.data)
                                 : nullptr,
        topk_indices != nullptr ? static_cast<const std::int32_t*>(topk_indices->data) : nullptr,
        topk_counts != nullptr ? static_cast<const std::int32_t*>(topk_counts->data) : nullptr,
        static_cast<const float*>(attn_sink.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        static_cast<const std::int32_t*>(batch.table_rows.data),
        static_cast<const std::int32_t*>(batch.block_tables.data), batch.block_tables.ne[0], heads,
        window, comp_ratio, topk_stride, batch.width, cols, s, scale, partial_o, partial_ml,
        static_cast<bf16*>(out.data));

    if (s > 1) {
        const int total_warps = heads * cols;
        paged_sparse_attention_merge_kernel<<<(total_warps + 3) / 4, 128, 0, stream>>>(
            partial_o, partial_ml, static_cast<const float*>(attn_sink.data), heads, cols, s,
            static_cast<bf16*>(out.data));
    }
    check_cuda("paged_sparse_latent_attention");
}

void window_ring_write_batched(const Tensor& window_kv, const LatentBatch& batch,
                               WindowRingView& window_ring, cudaStream_t stream) {
    validate_batch(batch, "window_ring_write_batched");
    const int cols = batch.batch * batch.width;
    if (!contiguous_2d(window_kv, DType::BF16) || window_ring.ring.data == nullptr ||
        window_ring.ring.dtype != DType::BF16 || !window_ring.ring.is_contiguous() ||
        window_ring.ring.ne[3] != 1) {
        throw std::invalid_argument("window_ring_write_batched: invalid tensors");
    }
    const int head_dim = window_kv.ne[0];
    const int window   = window_ring.ring.ne[1];
    if ((head_dim & 7) != 0 || window_kv.ne[1] != cols || window_ring.ring.ne[0] != head_dim ||
        window <= 0) {
        throw std::invalid_argument("window_ring_write_batched: shape mismatch");
    }
    const int write_cols = std::min(batch.width, window);
    window_ring_write_batched_kernel<<<dim3(batch.batch, write_cols), 128, 0, stream>>>(
        static_cast<const bf16*>(window_kv.data),
        static_cast<const std::int32_t*>(batch.positions.data),
        static_cast<const std::int32_t*>(batch.table_rows.data), head_dim, window, batch.width,
        batch.batch, static_cast<bf16*>(window_ring.ring.data));
    check_cuda("window_ring_write_batched");
}

void window_ring_write_committed(const Tensor& window_kv, const Tensor& positions,
                                 const Tensor& table_rows, const Tensor& counts,
                                 std::int32_t batch, std::int32_t width,
                                 WindowRingView& window_ring, cudaStream_t stream) {
    if (batch <= 0 || width <= 0) {
        throw std::invalid_argument("window_ring_write_committed: batch/width must be positive");
    }
    const int cols = batch * width;
    if (!contiguous_2d(window_kv, DType::BF16) || !contiguous_1d(positions, DType::I32) ||
        !contiguous_1d(table_rows, DType::I32) || !contiguous_1d(counts, DType::I32) ||
        window_ring.ring.data == nullptr || window_ring.ring.dtype != DType::BF16 ||
        !window_ring.ring.is_contiguous() || window_ring.ring.ne[3] != 1) {
        throw std::invalid_argument("window_ring_write_committed: invalid tensors");
    }
    const int head_dim = window_kv.ne[0];
    const int window   = window_ring.ring.ne[1];
    if ((head_dim & 7) != 0 || window_kv.ne[1] != cols || positions.ne[0] != cols ||
        table_rows.ne[0] != batch || counts.ne[0] != batch || window_ring.ring.ne[0] != head_dim ||
        window <= 0) {
        throw std::invalid_argument("window_ring_write_committed: shape mismatch");
    }
    const int write_cols = std::min(width, window);
    window_ring_write_committed_kernel<<<dim3(batch, write_cols), 128, 0, stream>>>(
        static_cast<const bf16*>(window_kv.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(table_rows.data),
        static_cast<const std::int32_t*>(counts.data), head_dim, window, width, batch,
        static_cast<bf16*>(window_ring.ring.data));
    check_cuda("window_ring_write_committed");
}

std::size_t window_block_latent_attention_workspace_bytes(std::int32_t heads, std::int32_t head_dim,
                                                          std::int32_t columns,
                                                          std::int32_t splits) {
    if (heads <= 0 || (heads & 15) != 0 || head_dim != 512 || columns <= 0 || splits < 0) {
        throw std::invalid_argument("window_block_latent_attention_workspace_bytes: invalid shape");
    }
    const int s = splits > 0 ? std::min(splits, 16) : (columns <= 10 ? 4 : 1);
    if (s <= 1) { return 0; }
    const std::size_t o_bytes =
        align256(static_cast<std::size_t>(columns) * heads * s * head_dim * sizeof(float));
    const std::size_t ml_bytes =
        align256(static_cast<std::size_t>(columns) * heads * s * 2 * sizeof(float));
    return o_bytes + ml_bytes;
}

void window_block_latent_attention(const Tensor& q, const Tensor& block_kv,
                                   const WindowRingView& window_ring, const Tensor& attn_sink,
                                   const Tensor& frontiers, const Tensor& table_rows,
                                   std::int32_t batch, std::int32_t block_size,
                                   std::int32_t window, float scale, std::int32_t splits,
                                   void* workspace, std::size_t workspace_bytes, Tensor& out,
                                   cudaStream_t stream) {
    if (batch <= 0 || block_size <= 0 || window <= 0 || splits < 0) {
        throw std::invalid_argument("window_block_latent_attention: invalid geometry");
    }
    const int cols = batch * block_size;
    if (!contiguous_2d(q, DType::BF16) || !contiguous_2d(block_kv, DType::BF16) ||
        !contiguous_1d(attn_sink, DType::FP32) || !contiguous_1d(frontiers, DType::I32) ||
        !contiguous_1d(table_rows, DType::I32) || !contiguous_2d(out, DType::BF16) ||
        window_ring.ring.data == nullptr || window_ring.ring.dtype != DType::BF16 ||
        !window_ring.ring.is_contiguous() || window_ring.ring.ne[3] != 1) {
        throw std::invalid_argument("window_block_latent_attention: invalid tensors");
    }
    const int head_dim = block_kv.ne[0];
    if (head_dim != 512 || q.ne[1] != cols || block_kv.ne[1] != cols || out.ne[0] != q.ne[0] ||
        out.ne[1] != cols || (q.ne[0] % head_dim) != 0 || frontiers.ne[0] != batch ||
        table_rows.ne[0] != batch || window_ring.ring.ne[0] != head_dim ||
        window_ring.ring.ne[1] != window) {
        throw std::invalid_argument("window_block_latent_attention: shape mismatch");
    }
    const int heads = q.ne[0] / head_dim;
    if ((heads & 15) != 0 || attn_sink.ne[0] != heads) {
        throw std::invalid_argument("window_block_latent_attention: heads must be a multiple of 16");
    }

    const int s       = splits > 0 ? std::min(splits, 16) : (cols <= 10 ? 4 : 1);
    float* partial_o  = nullptr;
    float* partial_ml = nullptr;
    if (s > 1) {
        const std::size_t o_bytes =
            align256(static_cast<std::size_t>(cols) * heads * s * head_dim * sizeof(float));
        const std::size_t need =
            o_bytes + align256(static_cast<std::size_t>(cols) * heads * s * 2 * sizeof(float));
        if (workspace == nullptr || workspace_bytes < need) {
            throw std::invalid_argument("window_block_latent_attention: insufficient workspace");
        }
        auto* ws_bytes = static_cast<std::uint8_t*>(workspace);
        partial_o      = reinterpret_cast<float*>(ws_bytes);
        partial_ml     = reinterpret_cast<float*>(ws_bytes + o_bytes);
    }

    const dim3 grid(heads / 16, cols, s);
    window_block_attention_tc_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const bf16*>(q.data), static_cast<const bf16*>(block_kv.data),
        static_cast<const bf16*>(window_ring.ring.data), static_cast<const float*>(attn_sink.data),
        static_cast<const std::int32_t*>(frontiers.data),
        static_cast<const std::int32_t*>(table_rows.data), heads, window, block_size, cols, s,
        scale, partial_o, partial_ml, static_cast<bf16*>(out.data));
    if (s > 1) {
        const int total_warps = heads * cols;
        paged_sparse_attention_merge_kernel<<<(total_warps + 3) / 4, 128, 0, stream>>>(
            partial_o, partial_ml, static_cast<const float*>(attn_sink.data), heads, cols, s,
            static_cast<bf16*>(out.data));
    }
    check_cuda("window_block_latent_attention");
}

} // namespace infernix::ops
