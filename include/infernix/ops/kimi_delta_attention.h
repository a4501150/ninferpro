#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::ops {

/**
 * Caller-owned transient capacity for every T in [min_tokens,max_tokens]. D=128,
 * Hqk>=1, Hv>=Hqk and Hv%Hqk==0. Returns zero when all calls use scratch-free recurrence.
 */
[[nodiscard]] std::size_t kimi_delta_attention_workspace_capacity_bytes(std::int32_t qk_heads,
                                                                        std::int32_t value_heads,
                                                                        std::int32_t min_tokens,
                                                                        std::int32_t max_tokens);

/**
 * Kimi Delta Attention, independently for every value head h. Its shared query/key head is
 * qh=floor(h/(Hv/Hqk)). Normalize each represented q/k row with epsilon 1e-6, then define
 *
 *   a_h          = exp(A_log[h])
 *   log_alpha[c] = lower_bound * sigmoid(a_h * (g[c,h,t] + dt_bias[c,h]))
 *   alpha[c]     = exp(log_alpha[c])
 *   b            = sigmoid(beta[h,t]).
 *
 * Starting from logical FP32 state S_h[value,key], for t in increasing order:
 *
 *   decayed      = S_h * diag(alpha)
 *   delta        = b * (v[:,h,t] - decayed * k[:,qh,t])
 *   S_h          = decayed + outer(delta, k[:,qh,t])
 *   ideal[:,h,t] = scale * S_h * q[:,qh,t].
 *
 * Contiguous represented inputs are q/k BF16 [128,Hqk,T], v/g/out BF16 [128,Hv,T],
 * beta BF16 [Hv,T], A_log FP32 [Hv], dt_bias FP32 [128,Hv], state FP32 [128,128,Hv].
 * Physical state index is ((h*128+value)*128+key). Hqk>=1, Hv>=Hqk, Hv%Hqk==0, T>=1.
 * lower_bound is finite in [-5,0]; scale is 1/sqrt(128). Inputs/out are non-overlapping.
 * State input/output may be disjoint or exactly alias; no other operand overlaps state.
 *
 * The independent oracle evaluates the complete recurrence naively in FP64 from the represented
 * BF16 inputs and FP32 parameters/state, with no private staging or output rounding. Recurrent
 * FP32 SIMT and chunked BF16/TF32 MMA are private arithmetic profiles qualified directly against
 * that oracle. Running and published state stay FP32; the output epilogue rounds once to BF16.
 * Q/K normalization, activated gates, triangular solves, residuals and accumulators stay FP32;
 * chunked decay-weighted Q/K operands have private BF16 storage. Chunked state prediction and
 * small matrix products use TF32 MMA; Q readout and state updates use BF16 MMA with FP32
 * accumulators. State snapshots and Delta stay FP32, converting only their BF16 MMA operands.
 * Transcendental approximations and reduction association are implementation details.
 *
 * workspace supplies the capacity query above and is scoped to the call; the Op allocates no
 * device storage. execution supplies the stream and physical SM count for launch decomposition.
 * Chunked execution supports partial final chunks. This overload publishes state after all T
 * tokens into the same state storage.
 */
void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& A_log, const Tensor& dt_bias,
                          float lower_bound, float scale, WorkspaceArena& workspace, Tensor& state,
                          Tensor& out, DeviceExecutionView execution);

/** Distinct-state form of the same mathematical contract; exact state alias is also allowed. */
void kimi_delta_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                          const Tensor& beta, const Tensor& A_log, const Tensor& dt_bias,
                          float lower_bound, float scale, WorkspaceArena& workspace,
                          const Tensor& state_in, Tensor& state_out, Tensor& out,
                          DeviceExecutionView execution);

/**
 * Scratch-free one-token update for B independent state-pool slots, using the same head mapping.
 * q/k BF16 [128,Hqk,1,B], v/g/out BF16 [128,Hv,1,B], beta BF16 [Hv,1,B],
 * A_log FP32 [Hv], dt_bias FP32 [128,Hv], states FP32 [128,128,Hv,Slots], device I32 slots [B].
 * B is in [1,8]. Caller-provided active slots are valid and distinct. Each row reads and writes
 * its selected state. Inputs, out, selectors and state do not overlap.
 */
void kimi_delta_attention_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                       const Tensor& g, const Tensor& beta, const Tensor& A_log,
                                       const Tensor& dt_bias, float lower_bound, float scale,
                                       Tensor& states, const Tensor& slots, Tensor& out,
                                       cudaStream_t stream);

/**
 * Read-only W-token form for speculative verification, whose state is committed later by
 * kimi_delta_attention_fold. q/k BF16 [128,Hqk,W,B], v/g/out BF16 [128,Hv,W,B], beta BF16
 * [Hv,W,B], states FP32 [128,128,Hv,Slots] (only read), device I32 slots [B]. B is 1..8 and W is
 * 1..16. Row b starts from the state in slots[b] and runs its W tokens in order; every token uses
 * the one-token update's arithmetic, so column j of a row equals the output that j+1 successive
 * batch-update calls from the same state would produce, bit for bit. No state is written and no
 * workspace is used; out does not overlap any input.
 */
void kimi_delta_attention_batch_verify(const Tensor& q, const Tensor& k, const Tensor& v,
                                       const Tensor& g, const Tensor& beta, const Tensor& A_log,
                                       const Tensor& dt_bias, float lower_bound, float scale,
                                       const Tensor& states, const Tensor& slots, Tensor& out,
                                       cudaStream_t stream);

struct KimiDeltaAttentionFoldRow {
    std::int32_t source_slot      = 0;
    std::int32_t destination_slot = 0;
    std::int32_t columns          = 0; // in [0,W]; zero leaves the row's states untouched
};

/**
 * Commits a verified prefix: row b replays its first rows[b].columns tokens of the verify call's
 * k/v/g/beta (the same [128,H,W,B] / [Hv,W,B] layout) from the state in source_slot and writes
 * the final state to destination_slot. The state equals the one that many successive batch-update
 * calls from the source state would publish, bit for bit (the query does not enter the state, so
 * it is not an operand). rows.size() is B (1..8); a row may be in place; destinations are
 * distinct and none is another row's source. No output and no workspace.
 */
void kimi_delta_attention_fold(const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, const Tensor& A_log, const Tensor& dt_bias,
                               float lower_bound, Tensor& states,
                               std::span<const KimiDeltaAttentionFoldRow> rows,
                               cudaStream_t stream);

/**
 * Device-indexed in-place form of kimi_delta_attention_fold for CUDA Graph capture. `slots` and
 * `columns` are contiguous device I32 [B]: row b folds its first columns[b] tokens (in [0,W];
 * zero leaves the slot untouched) from and into states slot slots[b] in place. Active slots are
 * valid and distinct; neither selector overlaps states.
 */
void kimi_delta_attention_fold(const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, const Tensor& A_log, const Tensor& dt_bias,
                               float lower_bound, Tensor& states, const Tensor& slots,
                               const Tensor& columns, cudaStream_t stream);

} // namespace infernix::ops
