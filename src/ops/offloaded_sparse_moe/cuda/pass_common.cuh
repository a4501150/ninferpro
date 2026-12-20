#pragma once

// Shared pass helpers used by moe_layer.cu and the four per-format CUDA backend TUs
// (nvfp4_expert.cu, ggml_expert.cu, fp8_expert.cu, exl3_expert.cu).

#include "core/device.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops::offloaded_moe::backend {

using bf16 = __nv_bfloat16;

inline constexpr int kThreads              = 256;
inline constexpr int kWarps                = kThreads / 32;
inline constexpr int kA16RowsMaxColumns    = 128;
inline constexpr int kA16PerJobWaitColumns = 8;
inline constexpr int kGgmlBf16AllJobsMinColumns = 64;

enum class PassPhase : int { All = 0, Resident = 1, Staged = 2 };

struct PassArgs {
    const bf16* x                          = nullptr;
    MoeDispatch dispatch{};
    MoeExpertSource source{};
    int top_k                              = 0;
    const std::uint8_t* const* job_records = nullptr;
    const std::int32_t* flags              = nullptr;
    int base                               = 0;
    int jobs                               = 0;
    wide::ExpertsWorkspace layout{};
    int columns_out                        = 0;
    bf16* outputs                          = nullptr;
    cudaStream_t stream                    = nullptr;
    PassPhase phase                        = PassPhase::All;
};

inline void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

__host__ __device__ __forceinline__ std::uint64_t frame_pitch(const MoeExpertSource& source) {
    return source.frame_stride != 0 ? source.frame_stride : source.record_stride;
}

__device__ __forceinline__ const std::uint8_t* pass_record(PassPhase phase,
                                                           const MoeExpertSource& source,
                                                           int expert,
                                                           const std::uint8_t* const* job_records,
                                                           int job) {
    if (phase == PassPhase::All) { return job_records[job]; }
    const bool resident = source.frames[expert] >= 0;
    if (resident != (phase == PassPhase::Resident)) { return nullptr; }
    return resident ? source.frame_base +
                          static_cast<std::uint64_t>(source.frames[expert]) * frame_pitch(source)
                    : job_records[job];
}

__device__ __forceinline__ void stage_async(const std::uint8_t* src, std::uint8_t* dst, int bytes) {
    for (int i = static_cast<int>(threadIdx.x) * 16; i < bytes;
         i += static_cast<int>(blockDim.x) * 16) {
        const auto s = static_cast<unsigned>(__cvta_generic_to_shared(dst + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src + i)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void stage_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

__device__ __forceinline__ void report_error(const MoeExpertSource& source, std::uint32_t code) {
    if (source.error == nullptr) { return; }
    const int layer = source.fetch.request != nullptr ? source.fetch.layer : source.cpu.layer;
    *reinterpret_cast<volatile std::uint32_t*>(source.error) =
        (static_cast<std::uint32_t>(layer) << 16U) | (code & 0xFFFFU);
}

// Dispatches over the three NVFP4/GGML record geometries (kGeometries[0..2]).
template <class F>
decltype(auto) with_nvfp4_geometry(const Geometry& geometry, F&& f) {
    static_assert(kGeometries[0].hidden == kDefaultGeometry.hidden);
    if (geometry.hidden == kGeometries[0].hidden &&
        geometry.intermediate == kGeometries[0].intermediate) {
        return f(Nvfp4Geometry<kGeometries[0].hidden, kGeometries[0].intermediate>{});
    }
    if (geometry.hidden == kGeometries[1].hidden &&
        geometry.intermediate == kGeometries[1].intermediate) {
        return f(Nvfp4Geometry<kGeometries[1].hidden, kGeometries[1].intermediate>{});
    }
    if (geometry.hidden == kGeometries[2].hidden &&
        geometry.intermediate == kGeometries[2].intermediate) {
        return f(Nvfp4Geometry<kGeometries[2].hidden, kGeometries[2].intermediate>{});
    }
    throw std::invalid_argument("offloaded_sparse_moe: unsupported NVFP4/GGML record geometry");
}

} // namespace infernix::ops::offloaded_moe::backend
