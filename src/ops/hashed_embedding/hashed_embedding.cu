#include "infernix/ops/hashed_embedding.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

__host__ __device__ __forceinline__ bool aligned_to(const void* p, std::uintptr_t a) {
    return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

__device__ __forceinline__ float fp8_e4m3_to_f32(std::uint8_t byte) {
    const __half_raw raw = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte), __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float e8m0_to_f32(std::uint8_t byte) {
    if (byte == 255u) { return NAN; }
    if (byte == 0u) { return ldexpf(1.0F, -127); }
    return __uint_as_float(static_cast<std::uint32_t>(byte) << 23);
}

// One warp (32 lanes) decodes one MXFP8 block (block_size <= 32, typically 32) from raw row bytes
// [head_dim FP8 bytes | (head_dim / block_size) E8M0 scale bytes] directly into BF16.
__global__ __launch_bounds__(256) void dequant_mxfp8_rows_kernel(
    const std::uint8_t* __restrict__ raw, int head_dim, int block_size, int num_rows,
    bf16* __restrict__ out) {
    const int scales_per_row = head_dim / block_size;
    const int row_bytes      = head_dim + scales_per_row;
    const int total_blocks   = num_rows * scales_per_row;

    const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    if (warp_global >= total_blocks) { return; }

    const int row = warp_global / scales_per_row;
    const int blk = warp_global - row * scales_per_row;

    const std::uint8_t* row_ptr = raw + static_cast<std::size_t>(row) * row_bytes;
    const float scale           = e8m0_to_f32(row_ptr[head_dim + blk]);
    bf16* dst                   = out + static_cast<std::size_t>(row) * head_dim + blk * block_size;
    const std::uint8_t* src     = row_ptr + blk * block_size;

    for (int i = lane; i < block_size; i += 32) {
        dst[i] = __float2bfloat16_rn(fp8_e4m3_to_f32(src[i]) * scale);
    }
}

// Single-pass vectorized Engram gate: computes h2, k2, and raw_dot in ONE read of residual/kv,
// caches residual in dynamic shared memory (2*H bytes) so global residual is read once, and
// applies the gated update with vectorized uint2/float4 loads and stores.
__global__ __launch_bounds__(256) void engram_gate_kernel(
    const bf16* __restrict__ residual, const float* __restrict__ kv,
    const bf16* __restrict__ q_weight, const bf16* __restrict__ k_weight, int streams, int hidden,
    int columns, float eps, float clamp_value, bf16* __restrict__ out) {
    extern __shared__ bf16 smem_h[];
    const int t = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (t >= columns || s >= streams) { return; }

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const std::size_t residual_col = static_cast<std::size_t>(t) * (streams * hidden);
    const std::size_t kv_col       = static_cast<std::size_t>(t) * ((streams + 1) * hidden);
    const float* key_col           = kv + kv_col + static_cast<std::size_t>(s) * hidden;
    const float* value_col         = kv + kv_col + static_cast<std::size_t>(streams) * hidden;
    const bf16* hrow               = residual + residual_col + static_cast<std::size_t>(s) * hidden;
    bf16* orow                     = out + residual_col + static_cast<std::size_t>(s) * hidden;
    const bf16* qw                 = q_weight + static_cast<std::size_t>(s) * hidden;
    const bf16* kw                 = k_weight + static_cast<std::size_t>(s) * hidden;

    const bool vec4 = ((hidden & 3) == 0) && aligned_to(hrow, 8) && aligned_to(orow, 8) &&
                      aligned_to(qw, 8) && aligned_to(kw, 8) && aligned_to(key_col, 16) &&
                      aligned_to(value_col, 16);

    float h2 = 0.0F, k2 = 0.0F, raw_dot = 0.0F;
    if (vec4) {
        const int h4       = hidden >> 2;
        const uint2* h4p   = reinterpret_cast<const uint2*>(hrow);
        const uint2* qw4p  = reinterpret_cast<const uint2*>(qw);
        const uint2* kw4p  = reinterpret_cast<const uint2*>(kw);
        const float4* k4p  = reinterpret_cast<const float4*>(key_col);
        uint2* smem4       = reinterpret_cast<uint2*>(smem_h);
        for (int i = tid; i < h4; i += 256) {
            const uint2 hr   = h4p[i];
            smem4[i]         = hr;
            const uint2 qwr  = qw4p[i];
            const uint2 kwr  = kw4p[i];
            const float4 kv4 = k4p[i];
            const float2 hl  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr.x));
            const float2 hh  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr.y));
            const float2 qwl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qwr.x));
            const float2 qwh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qwr.y));
            const float2 kwl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kwr.x));
            const float2 kwh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kwr.y));

            h2      = fmaf(hl.x, hl.x, h2);
            h2      = fmaf(hl.y, hl.y, h2);
            h2      = fmaf(hh.x, hh.x, h2);
            h2      = fmaf(hh.y, hh.y, h2);
            k2      = fmaf(kv4.x, kv4.x, k2);
            k2      = fmaf(kv4.y, kv4.y, k2);
            k2      = fmaf(kv4.z, kv4.z, k2);
            k2      = fmaf(kv4.w, kv4.w, k2);
            raw_dot = fmaf(hl.x * (qwl.x * kwl.x), kv4.x, raw_dot);
            raw_dot = fmaf(hl.y * (qwl.y * kwl.y), kv4.y, raw_dot);
            raw_dot = fmaf(hh.x * (qwh.x * kwh.x), kv4.z, raw_dot);
            raw_dot = fmaf(hh.y * (qwh.y * kwh.y), kv4.w, raw_dot);
        }
    } else {
        for (int d = tid; d < hidden; d += 256) {
            const bf16 hb = hrow[d];
            smem_h[d]     = hb;
            const float h = __bfloat162float(hb);
            const float k = key_col[d];
            const float w = __bfloat162float(qw[d]) * __bfloat162float(kw[d]);
            h2            = fmaf(h, h, h2);
            k2            = fmaf(k, k, k2);
            raw_dot       = fmaf(h * w, k, raw_dot);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h2 += __shfl_xor_sync(0xFFFFFFFFU, h2, off);
        k2 += __shfl_xor_sync(0xFFFFFFFFU, k2, off);
        raw_dot += __shfl_xor_sync(0xFFFFFFFFU, raw_dot, off);
    }

    __shared__ float warp_h2[8];
    __shared__ float warp_k2[8];
    __shared__ float warp_dot[8];
    __shared__ float gate_shared;
    if (lane == 0) {
        warp_h2[warp]  = h2;
        warp_k2[warp]  = k2;
        warp_dot[warp] = raw_dot;
    }
    __syncthreads();

    if (tid == 0) {
        float total_h = 0.0F, total_k = 0.0F, total_dot = 0.0F;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_h += warp_h2[w];
            total_k += warp_k2[w];
            total_dot += warp_dot[w];
        }
        const float inv_h      = 1.0F / static_cast<float>(hidden);
        const float rstd       = rsqrtf(total_h * inv_h + eps) * rsqrtf(total_k * inv_h + eps);
        const float scaled     = total_dot * rstd * rsqrtf(static_cast<float>(hidden));
        const float mag        = sqrtf(fmaxf(fabsf(scaled), clamp_value));
        const float signed_mag = copysignf(mag, scaled);
        gate_shared            = 1.0F / (1.0F + expf(-signed_mag));
    }
    __syncthreads();

    const float gate = gate_shared;
    if (vec4) {
        const int h4       = hidden >> 2;
        const uint2* smem4 = reinterpret_cast<const uint2*>(smem_h);
        const float4* v4p  = reinterpret_cast<const float4*>(value_col);
        uint2* o4p         = reinterpret_cast<uint2*>(orow);
        for (int i = tid; i < h4; i += 256) {
            const uint2 hr   = smem4[i];
            const float4 vv  = v4p[i];
            const float2 hl  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr.x));
            const float2 hh  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hr.y));
            const __nv_bfloat162 lo =
                __floats2bfloat162_rn(fmaf(gate, vv.x, hl.x), fmaf(gate, vv.y, hl.y));
            const __nv_bfloat162 hi =
                __floats2bfloat162_rn(fmaf(gate, vv.z, hh.x), fmaf(gate, vv.w, hh.y));
            uint2 packed;
            packed.x = *reinterpret_cast<const unsigned*>(&lo);
            packed.y = *reinterpret_cast<const unsigned*>(&hi);
            o4p[i]   = packed;
        }
    } else {
        for (int d = tid; d < hidden; d += 256) {
            orow[d] = __float2bfloat16_rn(fmaf(gate, value_col[d], __bfloat162float(smem_h[d])));
        }
    }
}

} // namespace

void hashed_embedding_dequant_mxfp8(const Tensor& raw_rows, int head_dim, int block_size,
                                    Tensor& out_bf16, cudaStream_t stream) {
    if (raw_rows.data == nullptr || raw_rows.dtype != DType::U8 || !raw_rows.is_contiguous() ||
        raw_rows.ne[2] != 1 || raw_rows.ne[3] != 1 || out_bf16.data == nullptr ||
        out_bf16.dtype != DType::BF16 || !out_bf16.is_contiguous() || out_bf16.ne[2] != 1 ||
        out_bf16.ne[3] != 1) {
        throw std::invalid_argument("hashed_embedding_dequant_mxfp8: invalid tensors");
    }
    if (head_dim <= 0 || block_size <= 0 || (head_dim % block_size) != 0) {
        throw std::invalid_argument("hashed_embedding_dequant_mxfp8: invalid head_dim/block_size");
    }
    const int scales_per_row = head_dim / block_size;
    const int row_bytes      = head_dim + scales_per_row;
    const int cols           = raw_rows.ne[1];
    if (cols <= 0 || out_bf16.ne[1] != cols || (raw_rows.ne[0] % row_bytes) != 0) {
        throw std::invalid_argument("hashed_embedding_dequant_mxfp8: shape mismatch");
    }
    const int n_hash_cols = raw_rows.ne[0] / row_bytes;
    if (out_bf16.ne[0] != n_hash_cols * head_dim) {
        throw std::invalid_argument("hashed_embedding_dequant_mxfp8: output rows mismatch");
    }
    const int total_rows   = n_hash_cols * cols;
    const int total_blocks = total_rows * scales_per_row;
    dequant_mxfp8_rows_kernel<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(raw_rows.data), head_dim, block_size, total_rows,
        static_cast<bf16*>(out_bf16.data));
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hashed_embedding_dequant_mxfp8: ") +
                                 cudaGetErrorString(error));
    }
}

void hashed_embedding_gate(const Tensor& residual, const Tensor& kv, const Tensor& q_weight,
                           const Tensor& k_weight, float eps, float clamp_value, Tensor& out,
                           cudaStream_t stream) {
    if (residual.data == nullptr || residual.dtype != DType::BF16 || !residual.is_contiguous() ||
        residual.ne[2] != 1 || residual.ne[3] != 1 || out.data == nullptr ||
        out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[2] != 1 || out.ne[3] != 1 ||
        kv.data == nullptr || kv.dtype != DType::FP32 || !kv.is_contiguous() || kv.ne[2] != 1 ||
        kv.ne[3] != 1 || q_weight.data == nullptr || q_weight.dtype != DType::BF16 ||
        !q_weight.is_contiguous() || q_weight.ne[2] != 1 || q_weight.ne[3] != 1 ||
        k_weight.data == nullptr || k_weight.dtype != DType::BF16 || !k_weight.is_contiguous() ||
        k_weight.ne[2] != 1 || k_weight.ne[3] != 1) {
        throw std::invalid_argument("hashed_embedding_gate: invalid tensors");
    }
    const int columns = residual.ne[1];
    if (columns <= 0 || q_weight.ne[1] <= 0 || residual.ne[0] % q_weight.ne[1] != 0) {
        throw std::invalid_argument("hashed_embedding_gate: shape mismatch");
    }
    const int hidden  = q_weight.ne[0];
    const int streams = q_weight.ne[1];
    if (residual.ne[0] != streams * hidden || out.ne[0] != residual.ne[0] ||
        out.ne[1] != columns || kv.ne[0] != (streams + 1) * hidden || kv.ne[1] != columns ||
        k_weight.ne[0] != hidden || k_weight.ne[1] != streams) {
        throw std::invalid_argument("hashed_embedding_gate: shape mismatch");
    }
    if (!(eps > 0.0F) || !(clamp_value >= 0.0F)) {
        throw std::invalid_argument("hashed_embedding_gate: invalid eps/clamp");
    }
    const std::size_t smem_bytes = static_cast<std::size_t>(hidden) * sizeof(bf16);
    if (smem_bytes > 49152) {
        throw std::invalid_argument("hashed_embedding_gate: hidden exceeds 48 KiB smem limit");
    }
    engram_gate_kernel<<<dim3(columns, streams), 256, smem_bytes, stream>>>(
        static_cast<const bf16*>(residual.data), static_cast<const float*>(kv.data),
        static_cast<const bf16*>(q_weight.data), static_cast<const bf16*>(k_weight.data), streams,
        hidden, columns, eps, clamp_value, static_cast<bf16*>(out.data));
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("hashed_embedding_gate: ") +
                                 cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
