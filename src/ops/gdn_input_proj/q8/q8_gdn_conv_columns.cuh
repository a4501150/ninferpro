#pragma once

#include "ops/common/math.cuh"
#include "ops/gdn_input_proj/gdn_conv_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail {

// Output map of the single-parent [query,key,value,z] GDN projection with the width-four causal
// convolution and SiLU in its epilogue, for a call whose contraction columns are B independent
// sequences of one position each (gdn_input_proj_conv_snapshot at W = 1). Contraction column b is
// sequence b. Rows [0,C) are convolution channels: each consumes the FP32 projected value p
// as its current tap, with the three history taps read from the BF16 window in
// initial_state_slots[b], writes BF16 SiLU(conv) to query, key or value column b, and publishes
// the window (history1, history2, bf16(p)) to snapshot_base_slots[b]. Rows [C,C+ZRows) are z,
// stored as bf16(p). The convolution's FMA order is the snapshot kernels' (oldest tap first, from
// zero), so the convolution differs from the composed projection + snapshot route only in that
// the current tap is p rather than bf16(p); the published window and z are those routes' bits.
template <int QueryRows = kGdnQueryRows, int KeyRows = kGdnKeyRows,
          int ValueRows = kGdnValueRows, int ZRows = kGdnZRows>
struct GdnConvSnapshotColumnsOutput {
    static constexpr std::int32_t kQueryRows = QueryRows;
    static constexpr std::int32_t kKeyRows   = KeyRows;
    static constexpr std::int32_t kValueRows = ValueRows;
    static constexpr std::int32_t kZRows     = ZRows;
    static constexpr std::int32_t kChannels  = QueryRows + KeyRows + ValueRows;

    const __nv_bfloat16* conv_weight;        // [C,4]: tap j of channel c at j*C+c, oldest first
    __nv_bfloat16* conv_states;              // [C,3,Slots]: history oldest first
    const std::int32_t* initial_state_slots; // [B]
    const std::int32_t* snapshot_base_slots; // [B]
    __nv_bfloat16* query;                    // [QueryRows,B]
    __nv_bfloat16* key;                      // [KeyRows,B]
    __nv_bfloat16* value;                    // [ValueRows,B]
    __nv_bfloat16* z;                        // [ZRows,B]

    // One fully reduced row over contraction columns [column_begin, column_begin + active). Every
    // history the row needs is loaded before the row publishes any window, so a sequence's
    // snapshot slot may be its own initial slot (the decode configuration). Distinct sequences
    // name distinct slots, and distinct rows touch distinct channels, so no other thread reads a
    // location this one writes.
    template <int Columns>
    __device__ __forceinline__ void store_row(int row, int column_begin,
                                              const float (&projected)[Columns],
                                              int active) const {
        if (row >= kChannels) {
#pragma unroll
            for (int column = 0; column < Columns; ++column) {
                if (column < active) {
                    z[static_cast<std::int64_t>(column_begin + column) * kZRows + row -
                      kChannels] = __float2bfloat16_rn(projected[column]);
                }
            }
            return;
        }

        constexpr std::int64_t kCh        = kChannels;
        constexpr std::int64_t kSlotWidth = 3 * kCh;
        const float w0 = __bfloat162float(conv_weight[row]);
        const float w1 = __bfloat162float(conv_weight[kCh + row]);
        const float w2 = __bfloat162float(conv_weight[2 * kCh + row]);
        const float w3 = __bfloat162float(conv_weight[3 * kCh + row]);

        __nv_bfloat16 history[Columns][3];
        std::int32_t snapshot_slot[Columns];
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            if (column < active) {
                const int sequence = column_begin + column;
                const __nv_bfloat16* initial =
                    conv_states + static_cast<std::int64_t>(initial_state_slots[sequence]) * kSlotWidth;
                history[column][0]    = initial[row];
                history[column][1]    = initial[kCh + row];
                history[column][2]    = initial[2 * kCh + row];
                snapshot_slot[column] = snapshot_base_slots[sequence];
            }
        }

        __nv_bfloat16* destination;
        std::int32_t destination_rows;
        std::int32_t local_row;
        if (row < kQueryRows) {
            destination      = query;
            destination_rows = kQueryRows;
            local_row        = row;
        } else if (row < kQueryRows + kKeyRows) {
            destination      = key;
            destination_rows = kKeyRows;
            local_row        = row - kQueryRows;
        } else {
            destination      = value;
            destination_rows = kValueRows;
            local_row        = row - kQueryRows - kKeyRows;
        }

#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            if (column < active) {
                const int sequence = column_begin + column;
                const float p      = projected[column];
                float conv         = fmaf(w0, __bfloat162float(history[column][0]), 0.0F);
                conv               = fmaf(w1, __bfloat162float(history[column][1]), conv);
                conv               = fmaf(w2, __bfloat162float(history[column][2]), conv);
                conv               = fmaf(w3, p, conv);
                destination[static_cast<std::int64_t>(sequence) * destination_rows + local_row] =
                    __float2bfloat16_rn(silu(conv));

                __nv_bfloat16* snapshot =
                    conv_states + static_cast<std::int64_t>(snapshot_slot[column]) * kSlotWidth;
                snapshot[row]           = history[column][1];
                snapshot[kCh + row]     = history[column][2];
                snapshot[2 * kCh + row] = __float2bfloat16_rn(p);
            }
        }
    }

    __device__ __forceinline__ void store(int row, int column, float projected) const {
        const float values[1]{projected};
        store_row(row, column, values, 1);
    }
};

// Hands each fully reduced row to its output map's row store (every Q8 decode contraction finishes
// a row in one thread), so the convolution issues all of a row's history loads before its first
// store instead of one dependent round trip per column.
struct GdnConvSnapshotRowEpilogue {
    __device__ __forceinline__ float apply(int, int, float value) const { return value; }

    template <class Output, int Columns>
    __device__ __forceinline__ void apply_row(const Output& output, int row, int column_begin,
                                              const float (&projected)[Columns], int active) const {
        output.store_row(row, column_begin, projected, active);
    }
};

} // namespace infernix::ops::detail
