#pragma once
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/q8/q8_operands.h"
#include "ops/linear/q8/q8_schedule.cuh"

namespace infernix::ops::detail {

struct Q8GemvIdentityRows {
    static constexpr bool kPaired = false;
};

struct Q8GemvPairedRows {
    static constexpr bool kPaired = true;

    __device__ __forceinline__ int paired_row(int row, int rows) const { return row + rows / 2; }
};

template <class Schedule, bool FullRows, class Output, class Epilogue,
          class RowPolicy = Q8GemvIdentityRows>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q8_a16_gemv_kernel(
    Q8LinearOperands operands, Output output, Epilogue epilogue) {
    constexpr int R = Schedule::kBlockRows, W = Schedule::kWarpsPerRow;
    const int k        = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.k;
    const int padded_k = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.padded_k;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int local_row = warp / W, split = warp % W;
    const int row = blockIdx.x * R + local_row;

    if constexpr (RowPolicy::kPaired) {
        const RowPolicy row_policy{};
        const int out_rows = operands.rows / 2;
        float gate_acc     = 0.0f;
        float up_acc       = 0.0f;
        if (FullRows || row < out_rows) {
            const int up_row       = row_policy.paired_row(row, operands.rows);
            const auto* gate_codes = operands.codes + static_cast<std::int64_t>(row) * padded_k;
            const auto* up_codes   = operands.codes + static_cast<std::int64_t>(up_row) * padded_k;
            const auto* gate_scales =
                operands.scales + static_cast<std::int64_t>(row) * (padded_k / 32) * 2;
            const auto* up_scales =
                operands.scales + static_cast<std::int64_t>(up_row) * (padded_k / 32) * 2;
#pragma unroll Schedule::kUnroll
            for (int phase = split; phase < (k + 255) / 256; phase += W) {
                unsigned gate_bits = 0;
                unsigned up_bits   = 0;
                if (lane < 8 && (Schedule::kStaticK > 0 || phase * 256 + lane * 32 < k)) {
                    gate_bits = load_ldg<std::uint16_t>(gate_scales + (phase * 8 + lane) * 2);
                    up_bits   = load_ldg<std::uint16_t>(up_scales + (phase * 8 + lane) * 2);
                }
                gate_bits              = __shfl_sync(0xffffffffu, gate_bits, lane >> 2);
                up_bits                = __shfl_sync(0xffffffffu, up_bits, lane >> 2);
                const float gate_scale = __half2float(__ushort_as_half(gate_bits));
                const float up_scale   = __half2float(__ushort_as_half(up_bits));
                const int kk           = phase * 256 + lane * 8;
                if (Schedule::kStaticK > 0 || kk < k) {
                    const uint2 g_packed = load_ldg<uint2>(gate_codes + kk);
                    const uint2 u_packed = load_ldg<uint2>(up_codes + kk);
                    const uint4 values   = load_ldg<uint4>(operands.x + kk);
                    const float2 xv[]{
                        bf16x2_bits_to_float2(values.x), bf16x2_bits_to_float2(values.y),
                        bf16x2_bits_to_float2(values.z), bf16x2_bits_to_float2(values.w)};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const unsigned gw = i < 4 ? g_packed.x : g_packed.y;
                        const unsigned uw = i < 4 ? u_packed.x : u_packed.y;
                        const float act   = (i & 1) ? xv[i / 2].y : xv[i / 2].x;
                        const float g_val =
                            static_cast<float>(static_cast<std::int8_t>(gw >> ((i & 3) * 8))) *
                            gate_scale;
                        const float u_val =
                            static_cast<float>(static_cast<std::int8_t>(uw >> ((i & 3) * 8))) *
                            up_scale;
                        gate_acc = fmaf(g_val, act, gate_acc);
                        up_acc   = fmaf(u_val, act, up_acc);
                    }
                }
            }
        }
        gate_acc = warp_reduce_sum(gate_acc);
        up_acc   = warp_reduce_sum(up_acc);
        if constexpr (W > 1) {
            __shared__ float partial_gate[R][W];
            __shared__ float partial_up[R][W];
            if (lane == 0) {
                partial_gate[local_row][split] = gate_acc;
                partial_up[local_row][split]   = up_acc;
            }
            __syncthreads();
            if (lane == 0 && split == 0 && (FullRows || row < out_rows)) {
                float g = partial_gate[local_row][0];
                float u = partial_up[local_row][0];
#pragma unroll
                for (int i = 1; i < W; ++i) {
                    g += partial_gate[local_row][i];
                    u += partial_up[local_row][i];
                }
                output.store(row, 0, epilogue.apply_pair(row, 0, g, u));
            }
        } else if (lane == 0 && (FullRows || row < out_rows)) {
            output.store(row, 0, epilogue.apply_pair(row, 0, gate_acc, up_acc));
        }
    } else {
        float acc = 0.0f;
        if (FullRows || row < operands.rows) {
            const auto* code_row = operands.codes + static_cast<std::int64_t>(row) * padded_k;
            const auto* scale_row =
                operands.scales + static_cast<std::int64_t>(row) * (padded_k / 32) * 2;
#pragma unroll Schedule::kUnroll
            for (int phase = split; phase < (k + 255) / 256; phase += W) {
                unsigned bits = 0;
                if (lane < 8 && (Schedule::kStaticK > 0 || phase * 256 + lane * 32 < k))
                    bits = load_ldg<std::uint16_t>(scale_row + (phase * 8 + lane) * 2);
                bits              = __shfl_sync(0xffffffffu, bits, lane >> 2);
                const float scale = __half2float(__ushort_as_half(bits));
                const int kk      = phase * 256 + lane * 8;
                if (Schedule::kStaticK > 0 || kk < k) {
                    const uint2 codes  = load_ldg<uint2>(code_row + kk);
                    const uint4 values = load_ldg<uint4>(operands.x + kk);
                    const float2 xv[]{
                        bf16x2_bits_to_float2(values.x), bf16x2_bits_to_float2(values.y),
                        bf16x2_bits_to_float2(values.z), bf16x2_bits_to_float2(values.w)};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const unsigned word = i < 4 ? codes.x : codes.y;
                        const float weight =
                            static_cast<float>(static_cast<std::int8_t>(word >> ((i & 3) * 8))) *
                            scale;
                        acc = fmaf(weight, (i & 1) ? xv[i / 2].y : xv[i / 2].x, acc);
                    }
                }
            }
        }
        acc = warp_reduce_sum(acc);
        if constexpr (W > 1) {
            __shared__ float partial[R][W];
            if (lane == 0) partial[local_row][split] = acc;
            __syncthreads();
            if (lane == 0 && split == 0 && (FullRows || row < operands.rows)) {
                float values[1]{partial[local_row][0]};
#pragma unroll
                for (int i = 1; i < W; ++i) values[0] += partial[local_row][i];
                linear_finish_row(linear_output_tile<R>(output, blockIdx.x * R), epilogue, row, 0,
                                  values, 1);
            }
        } else if (lane == 0 && (FullRows || row < operands.rows)) {
            const float values[1]{acc};
            linear_finish_row(linear_output_tile<R>(output, blockIdx.x * R), epilogue, row, 0,
                              values, 1);
        }
    }
}
} // namespace infernix::ops::detail
