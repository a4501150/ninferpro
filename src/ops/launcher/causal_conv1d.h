#pragma once

// infernix::ops::detail - private launch prototypes for causal_conv1d.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// Registered split partitions, named by their row profile. The wrapper resolves one of these from
// the destination row counts and refuses anything else.
enum class CausalConvSplitGeometry {
    Rows2048x2048x4096,
    Rows2048x2048x6144,
    Rows8192x8192x8192,
};

inline constexpr std::int32_t kCausalConvParallelMaxTokens = 32;

void causal_conv1d_prefill_launch(const Tensor& x, const Tensor& weight,
                                  const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                  cudaStream_t stream);
void causal_conv1d_prefill_split_launch(const Tensor& x, const Tensor& weight,
                                        const Tensor& conv_state_in, Tensor& conv_state_out,
                                        Tensor& out0, Tensor& out1, Tensor& out2,
                                        CausalConvSplitGeometry geometry, cudaStream_t stream);
void causal_conv1d_smallt_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream);
void causal_conv1d_smallt_split_launch(const Tensor& x, const Tensor& weight,
                                       const Tensor& conv_state_in, Tensor& conv_state_out,
                                       Tensor& out0, Tensor& out1, Tensor& out2,
                                       CausalConvSplitGeometry geometry, cudaStream_t stream);
void causal_conv1d_decode_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream);
void causal_conv1d_snapshot_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                   const Tensor& valid_columns, const Tensor& initial_state_slots,
                                   const Tensor& snapshot_base_slots, Tensor& out,
                                   cudaStream_t stream);
void causal_conv1d_snapshot_split_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                         const Tensor& valid_columns,
                                         const Tensor& initial_state_slots,
                                         const Tensor& snapshot_base_slots, Tensor& out0,
                                         Tensor& out1, Tensor& out2,
                                         CausalConvSplitGeometry geometry, cudaStream_t stream);
void causal_conv1d_from_states_launch(const Tensor& x, const Tensor& weight,
                                      const Tensor& conv_states, const Tensor& initial_state_slots,
                                      Tensor& out, cudaStream_t stream);
void causal_conv1d_from_states_split_launch(const Tensor& x, const Tensor& weight,
                                            const Tensor& conv_states,
                                            const Tensor& initial_state_slots, Tensor& out0,
                                            Tensor& out1, Tensor& out2,
                                            CausalConvSplitGeometry geometry, cudaStream_t stream);

// The commit's rows, passed by value (B <= 8).
struct CausalConvCommitRows {
    std::int32_t source[8];
    std::int32_t destination[8];
    std::int32_t columns[8];

    __host__ __device__ std::int32_t source_slot(int b) const { return source[b]; }
    __host__ __device__ std::int32_t destination_slot(int b) const { return destination[b]; }
    __host__ __device__ std::int32_t count(int b) const { return columns[b]; }
};

// Device-indexed in-place commit rows (B <= 8), for CUDA Graph capture.
struct CausalConvDeviceCommitRows {
    const std::int32_t* slots;
    const std::int32_t* columns;

    __host__ __device__ std::int32_t source_slot(int b) const { return slots[b]; }
    __host__ __device__ std::int32_t destination_slot(int b) const { return slots[b]; }
    __host__ __device__ std::int32_t count(int b) const { return columns[b]; }
};

void causal_conv1d_commit_window_launch(const Tensor& x, Tensor& conv_states,
                                        const CausalConvCommitRows& rows, int batch,
                                        cudaStream_t stream);
void causal_conv1d_commit_window_launch(const Tensor& x, Tensor& conv_states, const Tensor& slots,
                                        const Tensor& columns, cudaStream_t stream);

} // namespace infernix::ops::detail
