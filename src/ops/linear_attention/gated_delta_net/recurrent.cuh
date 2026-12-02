#pragma once

#include "ops/common/bf16_vector.cuh"
#include "core/pdl.cuh"
#include "ops/linear_attention/gated_delta_net/common.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/kernel/gdn_gate_values.cuh"
#include "infernix/ops/speculative_tree.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::detail::gated_delta_net {

inline constexpr int kDvPerWarp = 4;
inline constexpr int kNumWarps  = 4;
inline constexpr int kBlockDv   = kNumWarps * kDvPerWarp;
inline constexpr int kQkPerLane = kStateDim / kWarpSize;

static_assert(kStateDim % kWarpSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateDim % kBlockDv == 0);

__device__ __forceinline__ void load_qk_lane(float (&reg)[kQkPerLane], const float* base,
                                             std::uint32_t dqk_base) {
    store_vec(reg, load_vec<float4>(base + dqk_base));
}

__device__ __forceinline__ void store_qk_lane(const float (&reg)[kQkPerLane], float* base,
                                              std::uint32_t dqk_base) {
    store_vec(base + dqk_base, load_vec<float4>(reg));
}

__device__ __forceinline__ void load_state_lane(float (&reg)[kQkPerLane], const float* base,
                                                std::uint32_t dqk_base) {
    const float4 v = __ldcs(reinterpret_cast<const float4*>(base + dqk_base));
    reg[0]         = v.x;
    reg[1]         = v.y;
    reg[2]         = v.z;
    reg[3]         = v.w;
}

__device__ __forceinline__ void store_state_lane(const float (&reg)[kQkPerLane], float* base,
                                                 std::uint32_t dqk_base) {
    __stcs(reinterpret_cast<float4*>(base + dqk_base), make_float4(reg[0], reg[1], reg[2], reg[3]));
}

inline constexpr float kQkL2NormEps = 1.0e-6f;

struct RawQkLane {
    Bf16x4Pack bits;
    float value[kQkPerLane];
};

struct RawValueLane {
    __nv_bfloat16 bits;
    float value;
};

struct RawGatePair {
    uint2 bits;
    float g;
    float beta;
};

__device__ __forceinline__ RawQkLane raw_qk_lane(Bf16x4Pack bits) {
    RawQkLane out;
    out.bits        = bits;
    const float2 lo = bf16x2_to_float2(out.bits.pair[0]);
    const float2 hi = bf16x2_to_float2(out.bits.pair[1]);
    out.value[0]    = lo.x;
    out.value[1]    = lo.y;
    out.value[2]    = hi.x;
    out.value[3]    = hi.y;
    return out;
}

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
    return raw_qk_lane(load_vec<Bf16x4Pack>(base + dqk_base));
}

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_lane(float (&value)[kQkPerLane], int lane) {
    if constexpr (Normalize) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kQkPerLane; ++i) { sum += value[i] * value[i]; }
        sum       = warp_reduce_sum(sum);
        float inv = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
        inv       = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
        for (int i = 0; i < kQkPerLane; ++i) { value[i] *= inv; }
    }
}

__device__ __forceinline__ RawValueLane load_value_lane(const __nv_bfloat16* base, int lane,
                                                        std::uint32_t dv_base) {
    RawValueLane out{__float2bfloat16(0.0f), 0.0f};
    if (lane < kDvPerWarp) {
        out.bits  = base[dv_base + lane];
        out.value = __bfloat162float(out.bits);
    }
    return out;
}

__device__ __forceinline__ RawGatePair load_source_gate(const float* g, const float* beta,
                                                        std::int64_t offset) {
    const float g_value    = g[offset];
    const float beta_value = beta[offset];
    return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
}

__device__ __forceinline__ RawGatePair load_record_gate(const uint2* gate, std::int64_t offset) {
    const uint2 bits = load_vec<uint2>(gate + offset);
    return {bits, __uint_as_float(bits.x), __uint_as_float(bits.y)};
}



// Each row's lane partial of <state row, x>: the lane's kQkPerLane products added in order to 0.
template <int Rows = kDvPerWarp>
__device__ __forceinline__ void row_partials(float (&partial)[Rows], const float (&state)[Rows][kQkPerLane],
                                             const float (&x)[kQkPerLane]) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { partial[r] += state[r][c] * x[c]; }
    }
}

// The lane-index shift of warp_reduce_scatter_rows: lane l ends with row l >> shift.
template <int Rows>
inline constexpr int kRowLaneShift = Rows == 1 ? 5 : Rows == 2 ? 4 : Rows == 4 ? 3 : Rows == 8 ? 2 : -1;

// warp_sum of every row as a reduce-scatter: at each xor level a lane keeps half of its rows and
// sends the other half to its partner, so Rows rows take Rows - 1 + 5 - log2(Rows) shuffles instead
// of 5 Rows. Every addition is warp_sum's (own partial + the partner's partial of the same row, in the
// butterfly's pairing), so each row's sum carries warp_sum's bits. Returns row (lane >> shift)'s sum.
template <int Rows>
__device__ __forceinline__ float warp_reduce_scatter_rows(const float (&partial)[Rows], int lane) {
    static_assert(kRowLaneShift<Rows> >= 0, "1, 2, 4 or 8 rows");
    float buffer[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { buffer[r] = partial[r]; }
    int offset = kWarpSize / 2;
#pragma unroll
    for (int count = Rows; count > 1; count /= 2, offset >>= 1) {
        const int half   = count / 2;
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int j = 0; j < half; ++j) {
            const float own  = upper ? buffer[half + j] : buffer[j];
            const float send = upper ? buffer[j] : buffer[half + j];
            buffer[j]        = own + __shfl_xor_sync(kFullWarpMask, send, offset, kWarpSize);
        }
    }
#pragma unroll
    for (; offset > 0; offset >>= 1) { buffer[0] += __shfl_xor_sync(kFullWarpMask, buffer[0], offset, kWarpSize); }
    return buffer[0];
}

// warp_sum of every row, every lane receiving every row's sum.
template <int Rows>
__device__ __forceinline__ void warp_sum_rows(float (&partial)[Rows]) {
    const int lane  = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const float sum = warp_reduce_scatter_rows(partial, lane);
#pragma unroll
    for (int r = 0; r < Rows; ++r) { partial[r] = __shfl_sync(kFullWarpMask, sum, r << kRowLaneShift<Rows>, kWarpSize); }
}

// The state update from the rows' reduced predictions <state row, key> and their values.
template <int Rows = kDvPerWarp>
__device__ __forceinline__ void update_state_rows(float (&state)[Rows][kQkPerLane], const float (&prediction)[Rows],
                                                  const float (&key)[kQkPerLane], const float (&value)[Rows],
                                                  float g, float beta) {
    const float alpha = expf(g);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float delta = beta * (value[r] - alpha * prediction[r]);

#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { state[r][c] = alpha * state[r][c] + delta * key[c]; }
    }
}

// As update_state_rows, v_r of row r being lane r's v_local.
__device__ __forceinline__ void update_state(float (&state)[kDvPerWarp][kQkPerLane],
                                             const float (&prediction)[kDvPerWarp],
                                             const float (&key)[kQkPerLane], float v_local, float g, float beta) {
    float value[kDvPerWarp];
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) { value[r] = __shfl_sync(0xffffffff, v_local, r, kWarpSize); }
    update_state_rows(state, prediction, key, value, g, beta);
}

__device__ __forceinline__ void apply_gdn_transition(float (&state)[kDvPerWarp][kQkPerLane],
                                                     const float (&key)[kQkPerLane], float v_local,
                                                     float g, float beta) {
    float prediction[kDvPerWarp];
    row_partials(prediction, state, key);
    warp_sum_rows(prediction);
    update_state(state, prediction, key, v_local, g, beta);
}

// The readout of a prepared (normalized when the call normalizes) query lane.
__device__ __forceinline__ void readout_values_and_store(const float (&state)[kDvPerWarp][kQkPerLane],
                                                         const float (&query)[kQkPerLane], __nv_bfloat16* output,
                                                         std::uint32_t dv_base, int lane, float scale) {
    float partial[kDvPerWarp];
    row_partials(partial, state, query);
    const float sum = warp_reduce_scatter_rows(partial, lane);
    // Row r's sum is in lane r << shift.
    if ((lane & ((1 << kRowLaneShift<kDvPerWarp>) - 1)) == 0) {
        output[dv_base + (lane >> kRowLaneShift<kDvPerWarp>)] = __float2bfloat16(sum * scale);
    }
}

template <bool Normalize>
__device__ __forceinline__ void readout_and_store(float (&state)[kDvPerWarp][kQkPerLane],
                                                  const __nv_bfloat16* query, __nv_bfloat16* output,
                                                  std::uint32_t dqk_base, std::uint32_t dv_base,
                                                  int lane, float scale) {
    RawQkLane q = load_raw_qk_lane(query, dqk_base);
    normalize_qk_lane<Normalize>(q.value, lane);
    readout_values_and_store(state, q.value, output, dv_base, lane, scale);
}

struct RecurrentCoordinates {
    int lane;
    int warp;
    std::int32_t batch;
    std::int32_t layer;
    std::int32_t state_tile;
    std::uint32_t value_head;
    std::uint32_t qk_head;
    std::uint32_t dv_base;
    std::uint32_t dqk_base;
};

__device__ __forceinline__ RecurrentCoordinates make_coordinates(std::int32_t batch,
                                                                 std::int32_t layer,
                                                                 std::int32_t state_tile,
                                                                 head_map heads) {
    const int lane                 = threadIdx.x;
    const int warp                 = threadIdx.y;
    const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t qk_head =
        static_cast<std::uint32_t>(heads.qk_head(static_cast<int>(value_head)));
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
    return {lane,    warp,       batch,
            layer,   state_tile, value_head,
            qk_head, dv_base,    static_cast<std::uint32_t>(lane * kQkPerLane)};
}

struct OutputEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access&, const RecurrentCoordinates&,
                                                       std::int32_t, const RawQkLane&) {}

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access&, const RecurrentCoordinates&, std::int32_t,
                       const RawValueLane&, const RawGatePair&) {}

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                   const RecurrentCoordinates& coord, std::int32_t token) {
        readout_and_store<NormalizeInputs>(state, access.query_ptr(coord, token),
                                           access.output_ptr(coord, token), coord.dqk_base,
                                           coord.dv_base, coord.lane, access.scale);
    }
};

struct RecordEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access& access,
                                                       const RecurrentCoordinates& coord,
                                                       std::int32_t token, const RawQkLane& key) {
        access.store_key(coord, token, key);
    }

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access& access, const RecurrentCoordinates& coord, std::int32_t token,
                       const RawValueLane& value, const RawGatePair& gate) {
        access.store_value(coord, token, value);
        access.store_gate(coord, token, gate);
    }

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                   const RecurrentCoordinates& coord, std::int32_t token) {
        OutputEffects::publish_output<NormalizeInputs>(state, access, coord, token);
    }
};

struct FoldEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access&, const RecurrentCoordinates&,
                                                       std::int32_t, const RawQkLane&) {}

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access&, const RecurrentCoordinates&, std::int32_t,
                       const RawValueLane&, const RawGatePair&) {}

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&)[kDvPerWarp][kQkPerLane], const Access&, const RecurrentCoordinates&,
                   std::int32_t) {}
};

struct DirectAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const float* state_read;
    float* state_write;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(0, 0, static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)coord;
        return token;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return state_read + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        return state_write + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

struct BatchUpdateAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const float* states_read;
    float* states_write;
    const std::int32_t* source_state_slots;
    const std::int32_t* destination_state_slots;
    __nv_bfloat16* out;
    head_map heads;
    std::int64_t state_slot_stride;
    float scale;
    // gated_delta_net_batch_update_gating: g and beta are evaluated from these instead of read.
    const __nv_bfloat16* gate_a = nullptr;
    const __nv_bfloat16* gate_b = nullptr;
    std::int64_t gate_a_ld      = 0;
    std::int64_t gate_b_ld      = 0;
    const float* a_log          = nullptr;
    const float* dt_bias        = nullptr;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)token;
        return coord.batch;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states_read +
               static_cast<std::int64_t>(source_state_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        return states_write +
               static_cast<std::int64_t>(destination_state_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        if (gate_a != nullptr) {
            const std::int64_t c = column(coord, token);
            const int h          = coord.value_head;
            float g_value = 0.0f, beta_value = 0.0f;
            gdn_gate_values(gate_a[c * gate_a_ld + h], gate_b[c * gate_b_ld + h], a_log[h], dt_bias[h], g_value,
                            beta_value);
            return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
        }
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

template <bool Masked>
struct RecordAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const float* states;
    const std::int32_t* valid_columns;
    const std::int32_t* initial_slots;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return width;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + static_cast<std::int64_t>(initial_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 &&
            static_cast<int>(coord.value_head) % heads.group_size() == 0) {
            __nv_bfloat16* destination =
                key_record + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
            store_vec(destination + coord.dqk_base, raw.bits);
        }
    }

    __device__ __forceinline__ void store_value(const RecurrentCoordinates& coord,
                                                std::int32_t token, const RawValueLane& raw) const {
        if (coord.lane < kDvPerWarp) {
            __nv_bfloat16* destination =
                value_record + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
            destination[coord.dv_base + coord.lane] = raw.bits;
        }
    }

    __device__ __forceinline__ void store_gate(const RecurrentCoordinates& coord,
                                               std::int32_t token, const RawGatePair& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 && coord.lane == 0) {
            gate_record[column(coord, token) * heads.H_v + coord.value_head] = raw.bits;
        }
    }
};

// gated_delta_net_replay_record_conv: the record kernel with its q, k, v and gates evaluated by each CTA into
// shared memory from the convolution input and the control projection, with the arithmetic of
// causal_conv1d_from_states_kernel and gdn_gate_values (the same bits as those kernels write).
struct RecordConvAccess {
    RecordAccess<false> record; // states, initial slots, records, out (q, k, v, g and beta unused)
    const __nv_bfloat16* qkv;           // [C, width, rows]: q's channels, then k's, then v's
    const __nv_bfloat16* conv_weight;   // [C, 4]
    const __nv_bfloat16* conv_states;   // [C, 3, slots]
    const __nv_bfloat16* gate_a;
    const __nv_bfloat16* gate_b;
    std::int64_t gate_a_ld;
    std::int64_t gate_b_ld;
    const float* a_log;
    const float* dt_bias;
    std::int32_t conv_channels;
};

struct RecordConvShared {
    __nv_bfloat16 query[kRecordConvMaxWidth][kStateDim];
    __nv_bfloat16 key[kRecordConvMaxWidth][kStateDim];
    // Only the CTA's state tile's rows are evaluated; the full head width keeps RecordAccess's indexing.
    __nv_bfloat16 value[kRecordConvMaxWidth][kStateDim];
    float g[kRecordConvMaxWidth];
    float beta[kRecordConvMaxWidth];
};

// run_recurrent_sequence's view of the CTA's evaluated inputs; outputs and records go where RecordAccess puts them.
struct RecordConvSharedAccess {
    const RecordAccess<false>& record;
    const RecordConvShared& shared;
    float scale;

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates&, std::int32_t token) const {
        return shared.key[token];
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates&,
                                                              std::int32_t token) const {
        return shared.value[token];
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates&, std::int32_t token) const {
        const float g_value = shared.g[token], beta_value = shared.beta[token];
        return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates&,
                                                              std::int32_t token) const {
        return shared.query[token];
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord, std::int32_t token) const {
        return record.output_ptr(coord, token);
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        record.store_key(coord, token, raw);
    }

    __device__ __forceinline__ void store_value(const RecurrentCoordinates& coord, std::int32_t token,
                                                const RawValueLane& raw) const {
        record.store_value(coord, token, raw);
    }

    __device__ __forceinline__ void store_gate(const RecurrentCoordinates& coord, std::int32_t token,
                                               const RawGatePair& raw) const {
        record.store_gate(coord, token, raw);
    }
};

// One channel's taps and history: what causal_conv1d_from_states_kernel holds before its column loop.
struct ConvChannel {
    float w0, w1, w2, w3;
    __nv_bfloat16 s0, s1, s2;
};

__device__ __forceinline__ ConvChannel load_conv_channel(const __nv_bfloat16* weight, const __nv_bfloat16* history,
                                                         std::int64_t channels, std::int64_t c) {
    return {__bfloat162float(weight[c]),           __bfloat162float(weight[channels + c]),
            __bfloat162float(weight[2 * channels + c]), __bfloat162float(weight[3 * channels + c]),
            history[c],                            history[channels + c],
            history[2 * channels + c]};
}

// causal_conv1d_from_states_kernel's output for one column from its four inputs, oldest first.
__device__ __forceinline__ __nv_bfloat16 conv_column(const ConvChannel& ch, __nv_bfloat16 s0, __nv_bfloat16 s1,
                                                     __nv_bfloat16 s2, __nv_bfloat16 x0) {
    float acc = 0.0f;
    acc += ch.w0 * __bfloat162float(s0);
    acc += ch.w1 * __bfloat162float(s1);
    acc += ch.w2 * __bfloat162float(s2);
    acc += ch.w3 * __bfloat162float(x0);
    return __float2bfloat16_rn(silu(acc));
}

template <int Layers, int QkHeads, int ValueHeads, int ConvChannels>
struct FoldGeometry {
    static constexpr int kLayers       = Layers;
    static constexpr int kQkHeads      = QkHeads;
    static constexpr int kValueHeads   = ValueHeads;
    static constexpr int kConvChannels = ConvChannels;
    static_assert(ValueHeads % QkHeads == 0);
    static_assert(ConvChannels % 128 == 0);
};

using FoldGeometry48x48 = FoldGeometry<48, 16, 48, 10240>;
using FoldGeometry30x32 = FoldGeometry<30, 16, 32, 8192>;
// Qwen3.8-Flash-Next: 36 GDN layers with the 48x48 head and channel geometry.
using FoldGeometry36x48 = FoldGeometry<36, 16, 48, 10240>;

template <class Geometry>
struct FoldAccess {
    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const uint2* gate_record;
    const __nv_bfloat16* conv_record;
    float* recurrent_layer0;
    __nv_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    std::int32_t record_capacity;
    std::int32_t width;
    GdnReplayFoldKernelRows rows;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        const std::int32_t batch       = static_cast<std::int32_t>(blockIdx.y);
        const std::int32_t layer_tile  = static_cast<std::int32_t>(blockIdx.z);
        const int lane                 = threadIdx.x;
        const int warp                 = threadIdx.y;
        const std::int32_t state_tile  = layer_tile & 7;
        const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
        constexpr std::uint32_t kGroup = Geometry::kValueHeads / Geometry::kQkHeads;
        const std::uint32_t qk_head    = value_head / kGroup;
        const std::uint32_t dv_base =
            static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
        return {lane,
                warp,
                batch,
                layer_tile >> 3,
                state_tile,
                value_head,
                qk_head,
                dv_base,
                static_cast<std::uint32_t>(lane * kQkPerLane)};
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        return rows.row[coord.batch].commit_columns;
    }

    __device__ __forceinline__ std::int64_t record_outer(const RecurrentCoordinates& coord) const {
        return static_cast<std::int64_t>(coord.layer) * record_capacity + coord.batch;
    }

    __device__ __forceinline__ const float*
    state_read_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(Geometry::kValueHeads) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(rows.row[coord.batch].source_state_slot) * slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(Geometry::kValueHeads) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(rows.row[coord.batch].destination_state_slot) *
                   slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        const std::int64_t column = record_outer(coord) * width + token;
        return key_record + (column * Geometry::kQkHeads + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        const std::int64_t column = record_outer(coord) * width + token;
        return value_record + (column * Geometry::kValueHeads + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        const std::int64_t column = record_outer(coord) * width + token;
        return load_record_gate(gate_record, column * Geometry::kValueHeads + coord.value_head);
    }

    __device__ __forceinline__ void
    store_final_state(const RecurrentCoordinates& coord,
                      const float (&state)[kDvPerWarp][kQkPerLane]) const {
        float* destination = state_write_base(coord);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            store_state_lane(state[r],
                             destination + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                             coord.dqk_base);
        }
    }

    __device__ __forceinline__ void publish_final_conv_history(const RecurrentCoordinates& coord,
                                                               std::int32_t commit) const {
        const std::int32_t tile_block =
            static_cast<std::int32_t>(coord.value_head) * 8 + coord.state_tile;
        if (tile_block >= Geometry::kConvChannels / 128) { return; }

        const std::int32_t tid     = coord.warp * kWarpSize + coord.lane;
        const std::int32_t channel = tile_block * 128 + tid;
        const __nv_bfloat16* source_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(rows.row[coord.batch].source_state_slot) *
                (3LL * Geometry::kConvChannels) +
            channel;
        __nv_bfloat16* destination_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(rows.row[coord.batch].destination_state_slot) *
                (3LL * Geometry::kConvChannels) +
            channel;
        const __nv_bfloat16* record =
            conv_record + record_outer(coord) * width * Geometry::kConvChannels + channel;

        __nv_bfloat16 h0;
        __nv_bfloat16 h1;
        __nv_bfloat16 h2;
        if (commit == 1) {
            h0 = source_history[Geometry::kConvChannels];
            h1 = source_history[2LL * Geometry::kConvChannels];
            h2 = record[0];
        } else if (commit == 2) {
            h0 = source_history[2LL * Geometry::kConvChannels];
            h1 = record[0];
            h2 = record[Geometry::kConvChannels];
        } else {
            h0 = record[static_cast<std::int64_t>(commit - 3) * Geometry::kConvChannels];
            h1 = record[static_cast<std::int64_t>(commit - 2) * Geometry::kConvChannels];
            h2 = record[static_cast<std::int64_t>(commit - 1) * Geometry::kConvChannels];
        }
        destination_history[0]                             = h0;
        destination_history[Geometry::kConvChannels]       = h1;
        destination_history[2LL * Geometry::kConvChannels] = h2;
    }
};

__device__ __forceinline__ void load_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                                                const float* base,
                                                const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        load_state_lane(state[r], base + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                        coord.dqk_base);
    }
}

__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 float* base, const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_state_lane(state[r], base + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                         coord.dqk_base);
    }
}

template <bool NormalizeInputs, class Effects, class Access>
__device__ __forceinline__ void
run_recurrent_sequence(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                       const RecurrentCoordinates& coord, std::int32_t valid) {
    RawQkLane key = load_raw_qk_lane(access.key_ptr(coord, 0), coord.dqk_base);
    Effects::observe_key(access, coord, 0, key);
    normalize_qk_lane<NormalizeInputs>(key.value, coord.lane);

    for (std::int32_t token = 0; token < valid; ++token) {
        const RawGatePair gate = access.load_gate(coord, token);
        const RawValueLane value =
            load_value_lane(access.value_ptr(coord, token), coord.lane, coord.dv_base);
        Effects::observe_value_gate(access, coord, token, value, gate);

        apply_gdn_transition(state, key.value, value.value, gate.g, gate.beta);

        if (token + 1 < valid) {
            key = load_raw_qk_lane(access.key_ptr(coord, token + 1), coord.dqk_base);
            Effects::observe_key(access, coord, token + 1, key);
            normalize_qk_lane<NormalizeInputs>(key.value, coord.lane);
        }

        Effects::template publish_output<NormalizeInputs>(state, access, coord, token);
    }
}

template <class Access>
__device__ __forceinline__ void zero_output_suffix(const Access& access,
                                                   const RecurrentCoordinates& coord,
                                                   std::int32_t valid, std::int32_t width) {
    if (coord.lane < kDvPerWarp) {
        for (std::int32_t token = valid; token < width; ++token) {
            access.output_ptr(coord, token)[coord.dv_base + coord.lane] = __float2bfloat16(0.0f);
        }
    }
}

template <bool NormalizeInputs>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_bf16_direct_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                                 const float* __restrict__ beta,
                                 const float* __restrict__ state_read,
                                 float* __restrict__ state_write, __nv_bfloat16* __restrict__ out,
                                 std::int32_t width, head_map heads, float scale) {
    const DirectAccess access{q, k, v, g, beta, state_read, state_write, out, heads, width, scale};
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<NormalizeInputs, OutputEffects>(state, access, coord, width);
    store_state_tile(state, access.state_write_base(coord), coord);
}

template <bool NormalizeInputs>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_batch_update_kernel(BatchUpdateAccess access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // As in the record kernel: the state tile was last written by an earlier round and its slot comes
    // from the round's ingress, so it loads before waiting on the kernels that feed q/k/v and the gates.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::enter_streaming();
    run_recurrent_sequence<NormalizeInputs, OutputEffects>(state, access, coord, 1);
    pdl::trigger_dependents();
    store_state_tile(state, access.state_write_base(coord), coord);
}

template <bool Masked>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_record_kernel(RecordAccess<Masked> access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // Verification leaves the persistent state unchanged: it was last written by the preceding
    // round's fold, which completes before this round's graph starts, and its slot comes from the
    // round's ingress. The tile therefore loads before waiting on the projection that feeds q/k/v.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::enter_streaming();
    const std::int32_t valid = access.active_columns(coord);
    pdl::trigger_dependents();
    run_recurrent_sequence<true, RecordEffects>(state, access, coord, valid);
    zero_output_suffix(access, coord, valid, access.width);
}

// gated_delta_net_replay_record_conv. Thread i evaluates channel i of the CTA's q and k heads over the row's
// columns, value channel i mod 16 of their state tile at every eighth column from i / 16, and the last warp one
// column's gates per lane; the recurrence then runs from shared memory as recurrent_record_kernel's.
template <bool ADirect>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 7)
    recurrent_record_conv_kernel(const __grid_constant__ RecordConvAccess access) {
    __shared__ __align__(16) RecordConvShared shared;
    const RecordAccess<false>& record = access.record;
    const RecurrentCoordinates coord         = record.coordinates();
    const std::int32_t width                 = record.width;
    const int thread                         = coord.warp * kWarpSize + coord.lane;
    const std::int64_t C                     = access.conv_channels;
    const std::int64_t key_channels          = static_cast<std::int64_t>(record.heads.H_qk) * kStateDim;
    const std::int64_t qc = static_cast<std::int64_t>(coord.qk_head) * kStateDim + thread;
    const std::int64_t kc = key_channels + qc;
    const int value_row   = coord.state_tile * kBlockDv + thread % kBlockDv;
    const std::int64_t vc = 2 * key_channels + static_cast<std::int64_t>(coord.value_head) * kStateDim + value_row;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // As in recurrent_record_kernel; the convolution history likewise was last written by the preceding fold.
    load_state_tile(state, record.state_read_base(coord), coord);
    const __nv_bfloat16* history =
        access.conv_states + static_cast<std::int64_t>(record.initial_slots[coord.batch]) * 3 * C;
    const ConvChannel qch = load_conv_channel(access.conv_weight, history, C, qc);
    const ConvChannel kch = load_conv_channel(access.conv_weight, history, C, kc);
    const ConvChannel vch = load_conv_channel(access.conv_weight, history, C, vc);
    pdl::enter_streaming();

    const __nv_bfloat16* x = access.qkv + static_cast<std::int64_t>(coord.batch) * width * C;
    __nv_bfloat16 q0 = qch.s0, q1 = qch.s1, q2 = qch.s2;
    __nv_bfloat16 k0 = kch.s0, k1 = kch.s1, k2 = kch.s2;
    for (std::int32_t t = 0; t < width; ++t) {
        const __nv_bfloat16 xqt = x[t * C + qc];
        const __nv_bfloat16 xkt = x[t * C + kc];
        shared.query[t][thread] = conv_column(qch, q0, q1, q2, xqt);
        shared.key[t][thread]   = conv_column(kch, k0, k1, k2, xkt);
        q0 = q1;
        q1 = q2;
        q2 = xqt;
        k0 = k1;
        k1 = k2;
        k2 = xkt;
    }
    for (std::int32_t column = thread / kBlockDv; column < width; column += kStateDim / kBlockDv) {
        __nv_bfloat16 in[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::int32_t source = column - 3 + j;
            in[j] = source >= 0    ? x[source * C + vc]
                    : source == -3 ? vch.s0
                    : source == -2 ? vch.s1
                                   : vch.s2;
        }
        shared.value[column][value_row] = conv_column(vch, in[0], in[1], in[2], in[3]);
    }
    const int gate_column = thread - (kNumWarps - 1) * kWarpSize;
    if (gate_column >= 0 && gate_column < width) {
        const std::int64_t column = record.column(coord, gate_column);
        const int h               = static_cast<int>(coord.value_head);
        gdn_gate_values<ADirect>(access.gate_a[column * access.gate_a_ld + h],
                                 access.gate_b[column * access.gate_b_ld + h], access.a_log[h], access.dt_bias[h],
                                 shared.g[gate_column], shared.beta[gate_column]);
    }
    __syncthreads();
    pdl::trigger_dependents();
    const RecordConvSharedAccess inputs{record, shared, record.scale};
    run_recurrent_sequence<true, RecordEffects>(state, inputs, coord, width);
}

// One step of a verification-tree walk: the column it computes, where its starting state comes
// from (the state the previous step left, a shared-memory slot, or the state after its parent
// rebuilt from the initial state) and the slot that keeps its state for later children.
struct TreeWalkStep {
    std::int8_t column;
    std::int8_t restore;
    std::int8_t save;
    std::int8_t unused;
};

inline constexpr std::int8_t kTreeWalkContinue = -1;
inline constexpr std::int8_t kTreeWalkReplay   = -2;
inline constexpr std::int8_t kTreeWalkNoSlot   = -1;

// Orders a tree row's columns depth first, every node's later-drawn children before its first
// child (a main column's main-chain child), so a branch node holds a slot only while its side
// subtrees run: a main column's slot is released when the walk returns to the main chain, and a
// row with s side columns nests at most (s+1)/2 slots. A branch node beyond the Slots free slots
// is rebuilt from the initial state when the walk returns to it. Returns the step count (nodes).
template <int Slots>
__device__ inline int build_tree_walk(const SpeculativeTreeRow& row, TreeWalkStep* steps) {
    struct Pending {
        int node;
        int next;
        int slot;
    };

    // A pending node has an unvisited child, so it is an inner node with at least two children:
    // a row has at most leaves-1 <= kSpeculativeTreeMaxPaths-1 of them.
    Pending stack[kSpeculativeTreeMaxPaths];
    int depth           = 0;
    int count           = 0;
    unsigned free_slots = (1U << Slots) - 1U;
    int node            = 0;
    std::int8_t restore = kTreeWalkContinue;
    while (true) {
        const int first  = row.first_child[node];
        const int second = first >= 0 ? row.next_sibling[first] : -1;
        TreeWalkStep step{static_cast<std::int8_t>(node), restore, kTreeWalkNoSlot, 0};
        restore = kTreeWalkContinue;
        if (second >= 0) {
            int slot = kTreeWalkNoSlot;
            if (free_slots != 0U) {
                slot = __ffs(static_cast<int>(free_slots)) - 1;
                free_slots &= free_slots - 1U;
            }
            step.save       = static_cast<std::int8_t>(slot);
            steps[count++]  = step;
            const int after = row.next_sibling[second];
            stack[depth++]  = {node, after >= 0 ? after : first, slot};
            node            = second;
            continue;
        }
        steps[count++] = step;
        if (first >= 0) {
            node = first;
            continue;
        }
        if (depth == 0) { return count; }
        Pending& top = stack[depth - 1];
        node         = top.next;
        restore      = top.slot >= 0 ? static_cast<std::int8_t>(top.slot) : kTreeWalkReplay;
        if (node == row.first_child[top.node]) {
            // The last child: the slot is read by this step before any later step saves into it.
            if (top.slot >= 0) { free_slots |= 1U << top.slot; }
            --depth;
        } else {
            const int after = row.next_sibling[node];
            top.next        = after >= 0 ? after : row.first_child[top.node];
        }
    }
}

template <int Slots>
struct TreeWalkShared {
    TreeWalkStep steps[kSpeculativeTreeMaxNodes];
    int count;
    // Slot s holds every thread's state tile, [s][r][thread] for row r of its tile.
    float4 saved[Slots][kDvPerWarp][kWarpSize * kNumWarps];
};

__device__ __forceinline__ void save_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                float4 (&slot)[kDvPerWarp][kWarpSize * kNumWarps],
                                                int thread) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        slot[r][thread] = make_float4(state[r][0], state[r][1], state[r][2], state[r][3]);
    }
}

__device__ __forceinline__ void
restore_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                   const float4 (&slot)[kDvPerWarp][kWarpSize * kNumWarps], int thread) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float4 value = slot[r][thread];
        state[r][0]        = value.x;
        state[r][1]        = value.y;
        state[r][2]        = value.z;
        state[r][3]        = value.w;
    }
}

// Rebuilds the state after `node` from the initial state along its root path: the same
// transitions the walk applied there, without effects.
__device__ inline void replay_root_path(float (&state)[kDvPerWarp][kQkPerLane],
                                 const RecordAccess<true>& access,
                                 const RecurrentCoordinates& coord, const SpeculativeTreeRow& row,
                                 int node) {
    int path[kSpeculativeTreeMaxPathLength];
    int length = 0;
    for (int at = node; at >= 0; at = row.parent[at]) { path[length++] = at; }
    load_state_tile(state, access.state_read_base(coord), coord);
    for (int i = length - 1; i >= 0; --i) {
        RawQkLane key = load_raw_qk_lane(access.key_ptr(coord, path[i]), coord.dqk_base);
        normalize_qk_lane<true>(key.value, coord.lane);
        const RawGatePair gate = access.load_gate(coord, path[i]);
        const RawValueLane value =
            load_value_lane(access.value_ptr(coord, path[i]), coord.lane, coord.dv_base);
        apply_gdn_transition(state, key.value, value.value, gate.g, gate.beta);
    }
}

// Verification-tree record: one CTA per (request row, value head, state tile) walks its row's tree
// once (build_tree_walk), so every live column is computed exactly once, by the chain recurrence
// of its root path from the row's initial state, and publishes its output and records. A chain
// row of a tree round walks its valid prefix.
template <int Slots>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 4)
    recurrent_tree_walk_kernel(const __grid_constant__ RecordAccess<true> access,
                               const SpeculativeTreeRow* __restrict__ trees) {
    __shared__ TreeWalkShared<Slots> shared;
    const RecurrentCoordinates coord = access.coordinates();
    const SpeculativeTreeRow& row    = trees[coord.batch];
    const int thread                 = coord.warp * kWarpSize + coord.lane;
    // Tree rows and valid columns come from the round's ingress and tree build, which precede the
    // verification forward, so the walk is ordered before waiting on the projection.
    if (thread == 0) {
        if (row.tree != 0) {
            shared.count = build_tree_walk<Slots>(row, shared.steps);
        } else {
            const std::int32_t valid = access.valid_columns[coord.batch];
            for (int c = 0; c < valid; ++c) {
                shared.steps[c] = {static_cast<std::int8_t>(c), kTreeWalkContinue, kTreeWalkNoSlot,
                                   0};
            }
            shared.count = valid < 0 ? 0 : valid;
        }
    }
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    __syncthreads();
    pdl::enter_streaming();
    const int count = shared.count;
    if (count > 0) {
        TreeWalkStep step = shared.steps[0];
        RawQkLane key     = load_raw_qk_lane(access.key_ptr(coord, step.column), coord.dqk_base);
        RecordEffects::observe_key(access, coord, step.column, key);
        normalize_qk_lane<true>(key.value, coord.lane);
        for (int i = 0; i < count; ++i) {
            const int column = step.column;
            if (step.restore >= 0) {
                restore_state_tile(state, shared.saved[step.restore], thread);
            } else if (step.restore == kTreeWalkReplay) {
                replay_root_path(state, access, coord, row, row.parent[column]);
            }
            const RawGatePair gate = access.load_gate(coord, column);
            const RawValueLane value =
                load_value_lane(access.value_ptr(coord, column), coord.lane, coord.dv_base);
            RecordEffects::observe_value_gate(access, coord, column, value, gate);
            apply_gdn_transition(state, key.value, value.value, gate.g, gate.beta);
            if (step.save >= 0) { save_state_tile(state, shared.saved[step.save], thread); }
            if (i + 1 < count) {
                step = shared.steps[i + 1];
                key  = load_raw_qk_lane(access.key_ptr(coord, step.column), coord.dqk_base);
                RecordEffects::observe_key(access, coord, step.column, key);
                normalize_qk_lane<true>(key.value, coord.lane);
            }
            RecordEffects::publish_output<true>(state, access, coord, column);
        }
    }
    const std::int32_t live = row.tree != 0 ? row.nodes : count;
    zero_output_suffix(access, coord, live, access.width);
}

template <class Geometry>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_fold_kernel(const __grid_constant__ FoldAccess<Geometry> access) {
    const RecurrentCoordinates coord = access.coordinates();
    const std::int32_t valid         = access.active_columns(coord);
    if (valid == 0) { return; }
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<true, FoldEffects>(state, access, coord, valid);
    access.store_final_state(coord, state);
    access.publish_final_conv_history(coord, valid);
}

} // namespace infernix::ops::detail::gated_delta_net
