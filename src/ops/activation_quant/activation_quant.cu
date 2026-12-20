#include "infernix/ops/activation_quant.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

__device__ __forceinline__ int ceil_log2_pow2(float x) {
    const std::uint32_t bits     = __float_as_uint(x);
    const int exponent           = static_cast<int>((bits >> 23) & 0xFFu);
    const std::uint32_t mantissa = bits & 0x7FFFFFu;
    return exponent - 127 + (mantissa != 0 ? 1 : 0);
}

__device__ __forceinline__ float pow2_from_exponent(int exponent) {
    return __uint_as_float(static_cast<std::uint32_t>((exponent + 127) << 23));
}

__device__ __forceinline__ float e4m3_roundtrip(float x) {
    const __nv_fp8_storage_t code = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    __half_raw raw                = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float e2m1_value(float x) {
    const float a = fabsf(x);
    float v       = 6.0F;
    if (a <= 0.25F) {
        v = 0.0F;
    } else if (a < 0.75F) {
        v = 0.5F;
    } else if (a <= 1.25F) {
        v = 1.0F;
    } else if (a < 1.75F) {
        v = 1.5F;
    } else if (a <= 2.5F) {
        v = 2.0F;
    } else if (a < 3.5F) {
        v = 3.0F;
    } else if (a <= 5.0F) {
        v = 4.0F;
    }
    return copysignf(v, x);
}

template <int Codec, int ScaleFmt>
__device__ __forceinline__ float compute_scale(float amax) {
    float scale;
    if constexpr (Codec == 0) {
        const float floored = fmaxf(amax, 1.0e-4F);
        if constexpr (ScaleFmt == 0) {
            scale = pow2_from_exponent(ceil_log2_pow2(floored * (1.0F / 448.0F)));
        } else {
            scale = floored * (1.0F / 448.0F);
        }
    } else if constexpr (ScaleFmt == 1) {
        const float floored = fmaxf(amax, 6.0F * 0.001953125F);
        scale               = e4m3_roundtrip(floored / 6.0F);
    } else {
        const float floored = fmaxf(amax, 6.0F * 1.1754943508222875e-38F);
        scale               = pow2_from_exponent(ceil_log2_pow2(floored / 6.0F));
    }
    return scale > 0.0F ? scale : 1.0F;
}

template <int Codec>
__device__ __forceinline__ __nv_bfloat16 quantize_one(float val, float scale) {
    const float v = val / scale;
    float q;
    if constexpr (Codec == 0) {
        q = e4m3_roundtrip(fminf(fmaxf(v, -448.0F), 448.0F));
    } else {
        q = e2m1_value(fminf(fmaxf(v, -6.0F), 6.0F));
    }
    return __float2bfloat16_rn(q * scale);
}

// Register-only warp/subwarp kernel for block_size in {16, 32, 64}: zero shared memory,
// zero __syncthreads(), 100% coalesced accesses across all rows*columns.
template <int BlockSize, int Codec, int ScaleFmt>
__global__ __launch_bounds__(256) void quant_fast_kernel(__nv_bfloat16* __restrict__ x,
                                                         std::size_t total_elems) {
    constexpr int kElemsPerThread = (BlockSize == 64) ? 2 : 1;
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t idx = tid * kElemsPerThread;
    if (idx >= total_elems) { return; }

    if constexpr (BlockSize == 16) {
        const float v = __bfloat162float(x[idx]);
        float amax    = fabsf(v);
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 8));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
        const float scale = compute_scale<Codec, ScaleFmt>(amax);
        x[idx]            = quantize_one<Codec>(v, scale);
    } else if constexpr (BlockSize == 32) {
        const float v = __bfloat162float(x[idx]);
        float amax    = fabsf(v);
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 16));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 8));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
        amax          = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
        const float scale = compute_scale<Codec, ScaleFmt>(amax);
        x[idx]            = quantize_one<Codec>(v, scale);
    } else {
        // BlockSize == 64: 32 lanes x 2 elements per lane.
        const float v0 = __bfloat162float(x[idx]);
        const float v1 = __bfloat162float(x[idx + 1]);
        float amax     = fmaxf(fabsf(v0), fabsf(v1));
        amax           = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 16));
        amax           = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 8));
        amax           = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
        amax           = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
        amax           = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
        const float scale = compute_scale<Codec, ScaleFmt>(amax);
        x[idx]            = quantize_one<Codec>(v0, scale);
        x[idx + 1]        = quantize_one<Codec>(v1, scale);
    }
}

// Generic fallback for non-{16,32,64} block sizes <= 64.
template <int Codec, int ScaleFmt>
__global__ __launch_bounds__(64) void quant_generic_kernel(__nv_bfloat16* __restrict__ x,
                                                           int block_size,
                                                           std::size_t total_blocks) {
    const std::size_t b = static_cast<std::size_t>(blockIdx.x);
    if (b >= total_blocks) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float vals[64];
    float local_max = 0.0F;
    if (tid < block_size) {
        const float v = __bfloat162float(x[b * block_size + tid]);
        vals[tid]     = v;
        local_max     = fabsf(v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    __shared__ float warp_max[2];
    if ((tid & 31) == 0) { warp_max[tid >> 5] = local_max; }
    __syncthreads();
    const float amax  = fmaxf(warp_max[0], warp_max[1]);
    const float scale = compute_scale<Codec, ScaleFmt>(amax);
    if (tid < block_size) { x[b * block_size + tid] = quantize_one<Codec>(vals[tid], scale); }
}

template <int Codec, int ScaleFmt>
void launch_typed(__nv_bfloat16* ptr, int block_size, std::size_t total_elems,
                  cudaStream_t stream) {
    if (block_size == 16) {
        const std::size_t grid = (total_elems + 255) / 256;
        quant_fast_kernel<16, Codec, ScaleFmt><<<grid, 256, 0, stream>>>(ptr, total_elems);
    } else if (block_size == 32) {
        const std::size_t grid = (total_elems + 255) / 256;
        quant_fast_kernel<32, Codec, ScaleFmt><<<grid, 256, 0, stream>>>(ptr, total_elems);
    } else if (block_size == 64) {
        const std::size_t threads_needed = total_elems / 2;
        const std::size_t grid           = (threads_needed + 255) / 256;
        quant_fast_kernel<64, Codec, ScaleFmt><<<grid, 256, 0, stream>>>(ptr, total_elems);
    } else {
        const std::size_t blocks = total_elems / static_cast<std::size_t>(block_size);
        quant_generic_kernel<Codec, ScaleFmt><<<blocks, 64, 0, stream>>>(ptr, block_size, blocks);
    }
}

} // namespace

void activation_quant_inplace(const Tensor& x, int block_size, SimQuantCodec codec,
                              SimScaleFormat scale_format, cudaStream_t stream) {
    if (x.data == nullptr || x.dtype != DType::BF16 || !x.is_contiguous() || x.ne[2] != 1 ||
        x.ne[3] != 1 || x.ne[0] <= 0 || x.ne[1] <= 0) {
        throw std::invalid_argument("activation_quant: x must be contiguous BF16 [D,T]");
    }
    if (block_size <= 0 || block_size > 64 || x.ne[0] % block_size != 0) {
        throw std::invalid_argument("activation_quant: block size must divide D and be <= 64");
    }
    if (codec != SimQuantCodec::Fp8E4m3 && codec != SimQuantCodec::Fp4E2m1) {
        throw std::invalid_argument("activation_quant: unsupported codec");
    }
    if (scale_format != SimScaleFormat::E8M0 && scale_format != SimScaleFormat::E4M3) {
        throw std::invalid_argument("activation_quant: unsupported scale format");
    }
    auto* ptr                    = static_cast<__nv_bfloat16*>(x.data);
    const std::size_t total_elem = static_cast<std::size_t>(x.ne[0]) * x.ne[1];
    if (codec == SimQuantCodec::Fp8E4m3 && scale_format == SimScaleFormat::E8M0) {
        launch_typed<0, 0>(ptr, block_size, total_elem, stream);
    } else if (codec == SimQuantCodec::Fp8E4m3 && scale_format == SimScaleFormat::E4M3) {
        launch_typed<0, 1>(ptr, block_size, total_elem, stream);
    } else if (codec == SimQuantCodec::Fp4E2m1 && scale_format == SimScaleFormat::E8M0) {
        launch_typed<1, 0>(ptr, block_size, total_elem, stream);
    } else {
        launch_typed<1, 1>(ptr, block_size, total_elem, stream);
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("activation_quant: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
