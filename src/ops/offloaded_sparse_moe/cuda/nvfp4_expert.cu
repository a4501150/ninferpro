// NVFP4 (nvfp4_expert_rg16_v1) narrow CUDA backend for offloaded_sparse_moe (ExpertBankKind::kNvfp4):
// W4A4 one-column kernels, W4A16 dp4a rows kernels, and W4A16 narrow tensor-core kernels.

#include "ops/offloaded_sparse_moe/cuda/backend.h"

#include "core/pdl.cuh"
#include "ops/common/canonical_math.h"
#include "ops/ggml/ggml_tile.cuh"
#include "ops/offloaded_sparse_moe/cuda/a16_limbs.cuh"
#include "ops/offloaded_sparse_moe/cuda/nvfp4_encode_x.cuh"

#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::offloaded_moe::backend {
namespace {

namespace moe = offloaded_moe;

constexpr int kGateUpGroups = 2; // row groups per gate/up CTA: one 16-wide block of h
constexpr int kDownGroups   = 4; // row groups per down CTA: 64 output rows
constexpr int kGateUpCtas   = moe::kGateUpRowGroups / kGateUpGroups; // 40
constexpr int kDownCtas     = moe::kDownRowGroups / kDownGroups;     // 40
constexpr int kHBlocks      = moe::kHBlocks;                         // 40
static_assert(kGateUpCtas == kHBlocks, "a gate/up CTA produces one A4 block of h");

// --------------------------------------------------------------------------------------- experts
//
// The W4A4 narrow kernels compute one column of a job at a time (a job of n columns makes n passes
// over its staged weights): at op level (frames, cold L2, uniform routing) they beat the removed
// eight-column form at every width from one to 64 columns per expert (design §8.5; RESEARCH_NOTES.md,
// "Offloaded MoE layer: removed expert-kernel forms").
//
// Half2 unit products. A unit's code byte 32q + 4i + j holds rows i (low nibble) and i + 8 (high nibble) at k = 4q + j.
// cvt.rn.f16x2.e2m1x2 turns it into the two E2M1 values as a half2 (low nibble in .x), so lane
// l = 8q + i of a warp takes code word q, i of a unit and accumulates rows i and i + 8 over its four
// k with three HFMA2 against the activation codes, stored with each code in both nibbles so the
// same conversion broadcasts them. Every value is a multiple of 1/2 at most 6 in magnitude, so the
// products are multiples of 1/4 at most 36 and a lane's four-term sum, at most 144, is exact in
// FP16 (ulp 1/8 below 256). Four times it is the lane's share of the doubled-code product sum
// P_b of design §17.2, an integer of at most 576: (P_q * Sw) * Sa summed over the four lanes of a
// row equals (P_b * Sw) * Sa, so the int64 row sums are exactly the CPU engine's.

// One column's A4 block: in byte j of dup[q] the E2M1 code of element
// 4q + j in both nibbles, and the block's e4m3_scaled scale.
struct ActCodes {
    std::uint32_t dup[4];
    std::int32_t scale;
};

__device__ __forceinline__ std::uint32_t dup_nibbles(std::uint32_t codes) { return codes | (codes << 4); }

// The E2M1 code of a doubled value c2 (e2m1_x2's inverse; zero maps to code 0).
__device__ __forceinline__ std::uint32_t e2m1_code_of_x2(int c2) {
    const int m = c2 < 0 ? -c2 : c2; // 0, 1, 2, 3, 4, 6, 8, 12
    const std::uint32_t idx = m <= 4 ? static_cast<std::uint32_t>(m) : m == 6 ? 5U : m == 8 ? 6U : 7U;
    return idx | (c2 < 0 ? 8U : 0U);
}

__device__ __forceinline__ ActCodes act_codes_of(const canon::A4Block& a) {
    ActCodes out;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        std::uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { w |= e2m1_code_of_x2(a.c2[4 * q + j]) << (8 * j); }
        out.dup[q] = dup_nibbles(w);
    }
    out.scale = a.scale_scaled;
    return out;
}

// The four bytes of a word converted from E2M1 pairs to half2 (low nibble in .x).
__device__ __forceinline__ void e2m1x2_word_to_half2(std::uint32_t word, std::uint32_t (&h)[4]) {
    asm("{\n\t.reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(word));
}

// The integer shares (P_q of rows i and i + 8) of one unit's code word (q, i) against one activation word.
__device__ __forceinline__ void unit_shares(std::uint32_t code_word, std::uint32_t act_word, int& lo, int& hi) {
    std::uint32_t w[4], a[4];
    e2m1x2_word_to_half2(code_word, w);
    e2m1x2_word_to_half2(act_word, a);
    __half2 acc = __hmul2(*reinterpret_cast<const __half2*>(&w[0]), *reinterpret_cast<const __half2*>(&a[0]));
#pragma unroll
    for (int j = 1; j < 4; ++j) {
        acc = __hfma2(*reinterpret_cast<const __half2*>(&w[j]), *reinterpret_cast<const __half2*>(&a[j]), acc);
    }
    const __half2 four = __hmul2(acc, __float2half2_rn(4.0F));
    lo = __half2int_rn(__low2half(four));
    hi = __half2int_rn(__high2half(four));
}

// Exact sums of one column against `Groups` row groups: this warp's units over blocks b = warp,
// warp + kWarps, ... of every group (the groups of a block share its activation word), the int64
// sums of rows i and i + 8 per lane, then the four lanes of a row reduced so that lanes 0..15 hold
// row (lane & 15) of each group. Any order gives the same integers.
template <int Groups>
__device__ void unit_sums(const std::uint8_t* matrix, int blocks, const ActCodes* acts, std::int64_t (&s)[Groups]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int slot = lane >> 3, i = lane & 7;
    std::int64_t lo[Groups], hi[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) { lo[g] = hi[g] = 0; }
    // Lane 8 slot + i takes rows i and i + 8 of blocks b = warp + kWarps (4 n + slot), all four quads:
    // |P_q| <= 576, so a row's block sum is at most 2304 and times Sw < 2^18 still fits int32.
    for (int b = warp + kWarps * slot; b < blocks; b += 4 * kWarps) {
        const ActCodes& a = acts[b];
        const std::int32_t sa = a.scale;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const std::uint8_t* unit = matrix + (static_cast<std::size_t>(g) * blocks + b) * moe::kUnitBytes;
            int p_lo = 0, p_hi = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t code_word = *reinterpret_cast<const std::uint32_t*>(unit + 32 * q + 4 * i);
                int share_lo, share_hi;
                unit_shares(code_word, a.dup[q], share_lo, share_hi);
                p_lo += share_lo;
                p_hi += share_hi;
            }
            lo[g] += static_cast<std::int64_t>(p_lo * canon::e4m3_scaled(unit[128 + i])) * sa;
            hi[g] += static_cast<std::int64_t>(p_hi * canon::e4m3_scaled(unit[136 + i])) * sa;
        }
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            lo[g] += __shfl_xor_sync(0xFFFFFFFFU, lo[g], offset);
            hi[g] += __shfl_xor_sync(0xFFFFFFFFU, hi[g], offset);
        }
        s[g] = (lane & 8) != 0 ? hi[g] : lo[g];
    }
}

// Quantizes column x[:, t] of entry `first` to A4 codes of blocks [0, blocks) with `scale` into smem.
__device__ void quantize_column_codes(const bf16* __restrict__ x, int hidden, const std::int32_t* entries, int first,
                                      int top_k, float scale, ActCodes* acts, int blocks) {
    const int t = entries[first] / top_k;
    for (int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const auto* v = reinterpret_cast<const std::uint16_t*>(x + static_cast<std::size_t>(t) * hidden + 16 * b);
        const canon::A4Codes c = canon::quantize_a4_codes(v, scale);
        ActCodes out;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t w = static_cast<std::uint32_t>(c.code[4 * q]) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 1]) << 8) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 2]) << 16) |
                                    (static_cast<std::uint32_t>(c.code[4 * q + 3]) << 24);
            out.dup[q] = dup_nibbles(w);
        }
        out.scale = canon::e4m3_scaled(c.scale_word);
        acts[b]   = out;
    }
}

constexpr int kGateUpSliceBytes = kGateUpGroups * moe::kGateUpBlocks * static_cast<int>(moe::kUnitBytes); // 46,080
constexpr int kDownSliceBytes   = kDownGroups * moe::kDownBlocks * static_cast<int>(moe::kUnitBytes);     // 23,040
static_assert(kGateUpSliceBytes % 16 == 0 && kDownSliceBytes % 16 == 0);

struct GateUpShared {
    alignas(16) std::uint8_t stage[kGateUpSliceBytes];
    // The activations are read only by unit_sums and the partial sums are written only after the
    // barrier that follows it, so they share storage. That keeps the CTA (49,376 B) under half of an
    // SM's 100 KB, so two of them fit per SM.
    union {
        ActCodes acts[moe::kGateUpBlocks];
        std::int64_t partial[kWarps][16 * kGateUpGroups];
    };
    std::uint16_t y[16 * kGateUpGroups];
    std::uint16_t h[16];
};

static_assert(sizeof(GateUpShared) + 1024 <= 102400 / 2, "two gate/up CTAs must fit an SM");

__global__ void __launch_bounds__(kThreads, 2)
    gate_up_kernel(const bf16* __restrict__ x, int hidden, MoeDispatch dispatch,
                   MoeExpertSource source, int top_k, const std::uint8_t* const* __restrict__ job_records,
                   const std::int32_t* __restrict__ cpu_flags, int job_base, canon::A4Block* __restrict__ h_blocks,
                   PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm       = *reinterpret_cast<GateUpShared*>(smem_raw);
    const int job  = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int slice  = blockIdx.x; // row groups 2*slice, 2*slice+1; h block `slice`
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales scales = source.scales[expert];
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(count, scales)) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool split_input = scales.input_up != scales.input_gate;
    stage_async(record + static_cast<std::size_t>(kGateUpGroups * slice) * moe::kGateUpBlocks * moe::kUnitBytes,
                sm.stage, kGateUpSliceBytes);

    for (int c = 0; c < count; ++c) { // one pass per column of the job
        // Gate rows are even, up rows odd; with distinct input scales the up rows use their own A4.
        for (int parity = 0; parity < (split_input ? 2 : 1); ++parity) {
            __syncthreads();
            const float input_scale = parity == 0 ? scales.input_gate : scales.input_up;
            quantize_column_codes(x, hidden, dispatch.entries, first + c, top_k, input_scale, sm.acts,
                                  moe::kGateUpBlocks);
            stage_wait();
            // The down pass (a programmatic dependent in captured graphs) may launch once every CTA has its
            // slice: its CTAs then fetch their weights while this pass computes and finishes.
            pdl::trigger_dependents();
            __syncthreads();
            std::int64_t s[kGateUpGroups];
            unit_sums<kGateUpGroups>(sm.stage, moe::kGateUpBlocks, sm.acts, s);
            __syncthreads(); // every warp has read sm.acts before sm.partial overwrites it
            if (lane < 16) {
#pragma unroll
                for (int g = 0; g < kGateUpGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
            }
            __syncthreads();
            for (int row = threadIdx.x; row < 16 * kGateUpGroups; row += blockDim.x) {
                const bool gate = (row & 1) == 0;
                if (split_input && gate != (parity == 0)) { continue; }
                std::int64_t total = 0;
                for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
                sm.y[row] = canon::a4_row_output(total, gate ? scales.alpha_gate : scales.alpha_up);
            }
        }
        __syncthreads();
        for (int k = threadIdx.x; k < 16; k += blockDim.x) { sm.h[k] = canon::swiglu_bf16(sm.y[2 * k], sm.y[2 * k + 1]); }
        __syncthreads();
        if (threadIdx.x == 0) {
            h_blocks[static_cast<std::size_t>(first + c) * kHBlocks + slice] = canon::quantize_a4_block(sm.h, scales.input_down);
        }
    }
}

struct DownShared {
    alignas(16) std::uint8_t stage[kDownSliceBytes];
    ActCodes acts[kHBlocks];
    std::int64_t partial[kWarps][16 * kDownGroups];
};

__global__ void __launch_bounds__(kThreads)
    down_kernel(MoeDispatch dispatch, MoeExpertSource source, int hidden,
                const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ cpu_flags,
                int job_base, const canon::A4Block* __restrict__ h_blocks, int columns_out,
                bf16* __restrict__ outputs, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm      = *reinterpret_cast<DownShared*>(smem_raw);
    const int job = job_base + static_cast<int>(blockIdx.y);
    const int tile = blockIdx.x; // down row groups 4*tile .. 4*tile+3
    // Launched as a programmatic dependent of the gate/up pass: everything read before the PDL wait (the
    // dispatch, the CPU flags, the job records, the frames and the weights) was written before that pass
    // started; only h_blocks, its output, is read after the wait. Every CTA waits, so this grid's
    // completion implies the gate/up pass's.
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(count, scales)) { record = nullptr; }
    }
    if (record != nullptr) {
        stage_async(record + moe::kGateUpBytes +
                        static_cast<std::size_t>(kDownGroups * tile) * moe::kDownBlocks * moe::kUnitBytes,
                    sm.stage, kDownSliceBytes);
    }
    pdl::wait_for_dependencies();
    if (record == nullptr) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int c = 0; c < count; ++c) { // one pass per column of the job
        __syncthreads();
        for (int i = threadIdx.x; i < kHBlocks; i += blockDim.x) {
            sm.acts[i] = act_codes_of(h_blocks[static_cast<std::size_t>(first + c) * kHBlocks + i]);
        }
        stage_wait();
        __syncthreads();
        std::int64_t s[kDownGroups];
        unit_sums<kDownGroups>(sm.stage, moe::kDownBlocks, sm.acts, s);
        if (lane < 16) {
#pragma unroll
            for (int g = 0; g < kDownGroups; ++g) { sm.partial[warp][g * 16 + lane] = s[g]; }
        }
        __syncthreads();
        const int column = dispatch.entries[first + c];
        for (int row = threadIdx.x; row < 16 * kDownGroups; row += blockDim.x) {
            std::int64_t total = 0;
            for (int w = 0; w < kWarps; ++w) { total += sm.partial[w][row]; }
            const std::uint16_t y = canon::a4_row_output(total, scales.alpha_down);
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(column) * hidden +
                                                      16 * kDownGroups * tile + row] = y;
        }
    }
    (void)columns_out;
}

void launch_expert_pass(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                        const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                        canon::A4Block* h_blocks, int columns_out, bf16* outputs, cudaStream_t stream,
                        PassPhase phase = PassPhase::All) {
    static const bool configured = [] {
        cudaFuncSetAttribute(gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(sizeof(GateUpShared)));
        cudaFuncSetAttribute(down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(DownShared)));
        cudaFuncSetAttribute(gate_up_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(down_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        return true;
    }();
    (void)configured;
    gate_up_kernel<<<dim3(kGateUpCtas, jobs), kThreads, sizeof(GateUpShared), stream>>>(
        x, moe::kHidden, dispatch, source, top_k, job_records, flags, base, h_blocks, phase);
    check_launch("gate/up");
    // A programmatic dependent of the gate/up pass in captured graphs (down_kernel's PDL contract).
    CUDA_CHECK(pdl::launch_consumer({dim3(kDownCtas, jobs), dim3(kThreads), sizeof(DownShared), stream}, down_kernel,
                                    dispatch, source, static_cast<int>(moe::kHidden), job_records, flags, base,
                                    static_cast<const canon::A4Block*>(h_blocks), columns_out, outputs, phase));
}

// ------------------------------------------------------------------------ A16 narrow route (§17.3)
//
// Experts stored without activation scales: x and h are encoded per column (canon::a16_value) and
// every product is three dp4a (signed codes times the unsigned lo and mid bytes and the signed hi
// bytes of X), so P_b and the int64 row sums are the CPU engine's bit for bit. Gate/up CTAs write
// h in BF16 to the entry's row of the workspace's h rows (wide_expert.h) and count themselves
// into their job's gate/up CTA count; each down CTA encodes the column under its own exponent
// once that count is complete (wait_job_h), not after the whole gate/up grid. A call of at most
// kA16RowsMaxColumns columns runs these kernels; a wider call's narrow jobs run the tensor-core
// kernels of narrow_a16_mma.cuh (included below).

template <int H, int I>
__global__ void __launch_bounds__(H / 16)
    encode_x_acts_kernel(const bf16* __restrict__ x, int columns, A16Act* __restrict__ acts,
                         std::int32_t* __restrict__ emax, std::uint32_t* __restrict__ job_ctas,
                         int max_jobs) {
    constexpr int kThreads = H / 16;
    __shared__ unsigned keys[kThreads / 32];
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    if (t == columns) { // the rows route's per-job gate/up CTA counts, cleared once per call
        for (int j = b; j < max_jobs; j += kThreads) { job_ctas[j] = 0U; }
        return;
    }
    const auto* src = reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint16_t*>(x) +
                                                     static_cast<std::size_t>(t) * H + 16 * b);
    const uint4 v0 = src[0], v1 = src[1];
    const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const unsigned m = __reduce_max_sync(0xFFFFFFFFU, a16_block_key(words));
    if (b % 32 == 0) { keys[b / 32] = m; }
    __syncthreads();
    unsigned k = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) { k = max(k, keys[w]); }
    const int e = a16_column_exponent(k);
    acts[static_cast<std::size_t>(t) * kThreads + b] = a16_encode_block(words, e);
    if (b == 0) { emax[t] = e; }
}

template <int H, int I>
void launch_encode_x_acts(const Tensor& x, std::int32_t max_jobs,
                          const moe::wide::ExpertsWorkspace& layout, cudaStream_t stream) {
    encode_x_acts_kernel<H, I><<<static_cast<unsigned>(x.ne[1]) + 1, H / 16, 0, stream>>>(
        static_cast<const bf16*>(x.data), static_cast<int>(x.ne[1]),
        reinterpret_cast<A16Act*>(layout.x_acts), layout.x_acts_emax, layout.job_ctas,
        static_cast<int>(max_jobs));
    check_launch("A16 encode x");
}

// Register-streamed A16 units. A unit is 128 code bytes, word (q, i) at 32 q + 4 i holding rows i (low
// nibbles) and i + 8 (high) at k = 4q .. 4q+3, then the 16 rows' scale bytes. A warp takes four units at a
// time: lane l = 8 s + i reads rows i and i + 8 of unit s, its four code words and two scale bytes, a
// batch of units ahead of the one it computes. A row's block product P_b (the doubled E2M1 codes times
// the 16 X values) is below 2^29 in magnitude (design §17.3), so its dp4a partial sums wrap in 32 bits
// to the exact P_b, which then takes the row's scale once: P_b * Sw is the exact int64 term, and the row
// sums are the exact sums of §17.3 (any order gives the same integers).
struct UnitRows {
    std::uint32_t codes[4]; // words (q, i), q = 0..3
    std::uint32_t scales;   // byte 0: row i's scale word, byte 1: row i + 8's
};

__device__ __forceinline__ UnitRows load_unit_rows(const std::uint8_t* unit, int i) {
    UnitRows w;
#pragma unroll
    for (int q = 0; q < 4; ++q) { w.codes[q] = __ldcs(reinterpret_cast<const unsigned*>(unit + 32 * q + 4 * i)); }
    w.scales = static_cast<std::uint32_t>(__ldcs(unit + 128 + i)) | (static_cast<std::uint32_t>(__ldcs(unit + 136 + i)) << 8);
    return w;
}

// P_b * Sw of rows i (lo) and i + 8 (hi) of one unit against its column block `a`.
struct DecodedUnitRows {
    int c0[4];
    int c1[4];
    std::int32_t s0;
    std::int32_t s1;
};

__device__ __forceinline__ DecodedUnitRows decode_unit_rows(const UnitRows& w) {
    DecodedUnitRows d;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        d.c0[q] = static_cast<int>(canon::e2m1_x2_quad(w.codes[q] & 0x0F0F0F0FU));
        d.c1[q] = static_cast<int>(canon::e2m1_x2_quad((w.codes[q] >> 4) & 0x0F0F0F0FU));
    }
    d.s0 = canon::e4m3_scaled(w.scales & 0xFFU);
    d.s1 = canon::e4m3_scaled((w.scales >> 8) & 0xFFU);
    return d;
}

__device__ __forceinline__ void a16_decoded_terms(const DecodedUnitRows& d, const A16Act& a,
                                                  std::int64_t& lo_row, std::int64_t& hi_row) {
    int l0 = 0, m0 = 0, h0 = 0, l1 = 0, m1 = 0, h1 = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        l0 = dp4a_su(d.c0[q], a.lo[q], l0);
        m0 = dp4a_su(d.c0[q], a.mid[q], m0);
        h0 = __dp4a(d.c0[q], a.hi[q], h0);
        l1 = dp4a_su(d.c1[q], a.lo[q], l1);
        m1 = dp4a_su(d.c1[q], a.mid[q], m1);
        h1 = __dp4a(d.c1[q], a.hi[q], h1);
    }
    // Wrapping assembly: the true block sums fit int32; mad.wide.s32 avoids 64-bit multiply promotion.
    const unsigned p0 = static_cast<unsigned>(l0) + (static_cast<unsigned>(m0) << 8) + (static_cast<unsigned>(h0) << 16);
    const unsigned p1 = static_cast<unsigned>(l1) + (static_cast<unsigned>(m1) << 8) + (static_cast<unsigned>(h1) << 16);
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(lo_row) : "r"(static_cast<int>(p0)), "r"(d.s0));
    asm("mad.wide.s32 %0, %1, %2, %0;" : "+l"(hi_row) : "r"(static_cast<int>(p1)), "r"(d.s1));
}

__device__ __forceinline__ void a16_unit_terms(const UnitRows& w, const A16Act& a, std::int64_t& lo_row,
                                               std::int64_t& hi_row) {
    a16_decoded_terms(decode_unit_rows(w), a, lo_row, hi_row);
}

// Units per warp: a gate/up row group's blocks (kGateUpBlocks / kWarps) or half of a down row
// group's (kDownBlocks / 2), the whole record's geometry-dependent shapes. The default geometry's
// count is 20: a gate/up row group's 160 blocks or half of a down group's 40 x 4.

// The step counts whose units a lane holds in registers across a job's columns: the default
// geometry's gate/up and down warps hold five (20 units, ~25 registers, no spills at
// kA16RowsMinCtas). A bigger geometry's warps stream their units in kA16RowChunkSteps-unit steps
// across up to kA16StreamBatch columns at a time so multi-column experts reuse each weight read.
constexpr int kA16RowHeldSteps    = 5;
constexpr int kA16RowChunkSteps   = 4;
constexpr int kA16MultiChunkSteps = 2;
constexpr int kA16StreamBatch     = 4;

__device__ __forceinline__ A16Act ldg_a16_act(const A16Act* p) {
    const auto* v = reinterpret_cast<const uint4*>(p);
    const uint4 a = __ldg(v);
    const uint4 b = __ldg(v + 1);
    const uint4 c = __ldg(v + 2);
    A16Act out;
    out.lo[0]  = a.x;
    out.lo[1]  = a.y;
    out.lo[2]  = a.z;
    out.lo[3]  = a.w;
    out.mid[0] = b.x;
    out.mid[1] = b.y;
    out.mid[2] = b.z;
    out.mid[3] = b.w;
    out.hi[0]  = static_cast<std::int32_t>(c.x);
    out.hi[1]  = static_cast<std::int32_t>(c.y);
    out.hi[2]  = static_cast<std::int32_t>(c.z);
    out.hi[3]  = static_cast<std::int32_t>(c.w);
    return out;
}

// A lane's rows of the warp's units j (unit j = 4 step + s), block base + j * stride of `matrix`,
// all in flight at once. They stay in registers for every column of the job, so a job of n columns
// reads its weights once.
template <int WarpUnits>
__device__ __forceinline__ void load_warp_units(const std::uint8_t* matrix, int base, int stride,
                                                UnitRows (&w)[WarpUnits / 4]) {
    constexpr int kSteps = WarpUnits / 4;
    const int lane = threadIdx.x % 32, s = lane >> 3, i = lane & 7;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        w[step] = load_unit_rows(matrix + static_cast<std::size_t>(base + (4 * step + s) * stride) * moe::kUnitBytes, i);
    }
}

// The warp's exact sums of rows i (lo) and i + 8 (hi) of one row group over its units for one column's
// acts [blocks]. Lanes 0..7 hold the sums on return.
template <int WarpUnits>
__device__ __forceinline__ void a16_row_sums(const UnitRows (&w)[WarpUnits / 4], int base,
                                             int stride, const A16Act* acts, std::int64_t& lo,
                                             std::int64_t& hi) {
    constexpr int kSteps = WarpUnits / 4;
    const int lane = threadIdx.x % 32, s = lane >> 3;
    lo = hi = 0;
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        a16_unit_terms(w[step], acts[base + (4 * step + s) * stride], lo, hi);
    }
#pragma unroll
    for (int offset = 8; offset <= 16; offset <<= 1) {
        lo += __shfl_xor_sync(0xFFFFFFFFU, lo, offset);
        hi += __shfl_xor_sync(0xFFFFFFFFU, hi, offset);
    }
}

// Three CTAs per SM (80 registers, no spills): with a row pair's four quads per lane (one scale and one
// int64 product per unit), which the CTA-shape sweep measured fastest (its per-variant numbers are in
// RESEARCH_NOTES.md, "Offloaded MoE layer: removed expert-kernel forms"; the routed form's own
// per-layer times are design §8.5).
constexpr int kA16RowsMinCtas = 3;

template <int H, int I>
struct GateUpRowShared16 {
    static constexpr bool kHeld =
        (moe::Nvfp4Geometry<H, I>::kGateUpBlocks / kWarps / 4) <= kA16RowHeldSteps;
    A16Act acts[kHeld ? moe::Nvfp4Geometry<H, I>::kGateUpBlocks : 1];
    std::int64_t partial[kHeld ? 1 : kA16StreamBatch][kWarps][16];
    int tokens[kHeld ? 1 : kA16StreamBatch];
};

// One warp's lanes 0..15 reduce one column's 8-warp partial sums, compute gate/up BF16 and SwiGLU
// via warp shuffles (no CTA barrier), and lane 0 issues one 16-byte h_plane store + one release.
template <int H, int I, float kLimit>
__device__ __forceinline__ void
gate_up_write_h_col(const std::int64_t (&partial)[kWarps][16], int lane, int token, int entry,
                    int g, const std::int32_t* x_emax, const moe::ExpertScales* scales_ptr,
                    std::uint16_t* h_plane, std::uint32_t* job_ctas, int job,
                    bool count_elements) {
    std::int64_t total = 0;
#pragma unroll
    for (int v = 0; v < kWarps; ++v) { total += partial[v][lane]; }
    const float alpha = (lane & 1) == 0 ? __ldg(&scales_ptr->alpha_gate) : __ldg(&scales_ptr->alpha_up);
    const unsigned y  = canon::a16_row_output(total, x_emax[token], alpha);
    const unsigned up = __shfl_xor_sync(0xFFFFU, y, 1);
    std::uint32_t hk  = 0U;
    if ((lane & 1) == 0) {
        hk = kLimit > 0.0F ? canon::swiglu_bf16_clamped(static_cast<std::uint16_t>(y),
                                                        static_cast<std::uint16_t>(up), kLimit)
                           : canon::swiglu_bf16(static_cast<std::uint16_t>(y),
                                                static_cast<std::uint16_t>(up));
    }
    const std::uint32_t pair = hk | (__shfl_xor_sync(0xFFFFU, hk, 2) << 16);
    uint4 packed;
    packed.x = pair;
    packed.y = __shfl_sync(0xFFFFU, pair, 4);
    packed.z = __shfl_sync(0xFFFFU, pair, 8);
    packed.w = __shfl_sync(0xFFFFU, pair, 12);
    if (lane == 0) {
        *reinterpret_cast<uint4*>(
            h_plane + static_cast<std::size_t>(entry) * moe::wide::A16Rows<H, I>::kHRowElements +
            8 * g) = packed;
        if (count_elements) {
            // Ordered after this thread's 16-byte h store covering all 8 elements of this row group.
            asm volatile("red.release.gpu.global.add.u32 [%0], 8;" ::"l"(job_ctas + job) : "memory");
        }
    }
}

// One CTA per (gate/up row group g, job): gate rows even, up rows odd, so it gives h elements
// 8g .. 8g+7 of each of the job's columns. kLimit clamps gate and up before the SwiGLU (0: no clamp).
template <int H, int I, float kLimit>
__global__ void __launch_bounds__(kThreads, kA16RowsMinCtas)
    gate_up_rows_kernel_a16(MoeDispatch dispatch, MoeExpertSource source, int top_k,
                            const std::uint8_t* const* __restrict__ job_records,
                            const std::int32_t* __restrict__ cpu_flags, int job_base,
                            const A16Act* __restrict__ x_acts,
                            const std::int32_t* __restrict__ x_emax,
                            std::uint16_t* __restrict__ h_plane,
                            std::uint32_t* __restrict__ job_ctas, bool count_elements,
                            PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm                       = *reinterpret_cast<GateUpRowShared16<H, I>*>(smem_raw);
    constexpr int kGateUpBlocks    = moe::Nvfp4Geometry<H, I>::kGateUpBlocks;
    constexpr int kGateUpWarpUnits = kGateUpBlocks / kWarps;
    // The down pass (a programmatic dependent in captured graphs) may launch and load its weights
    // now: it reads h only after its job's count below is complete. The trigger must stay first, on
    // every path: a dependent grid launches only once every CTA of this grid has triggered or
    // exited, so every CTA a spinning down CTA (wait_job_h) waits for is already resident. A trigger
    // after the work would let down CTAs occupy SMs that unscheduled gate/up CTAs still need.
    pdl::trigger_dependents();
    const int job = job_base + static_cast<int>(blockIdx.y);
    if (job >= *dispatch.job_count || (cpu_flags != nullptr && cpu_flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int g      = static_cast<int>(blockIdx.x);
    const std::uint8_t* record = pass_record(phase, source, expert, job_records, job);
    if (record == nullptr) { return; }
    const moe::ExpertScales* scales_ptr = source.scales + expert;
    const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
    if (moe::wide_route(count, *scales_ptr)) { return; }
    const std::uint8_t* matrix =
        record + static_cast<std::size_t>(g) * kGateUpBlocks * moe::kUnitBytes;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int s = lane >> 3, i = lane & 7;
    constexpr int kGateUpSteps = kGateUpWarpUnits / 4;
    if constexpr (kGateUpSteps <= kA16RowHeldSteps) {
        // Stage column 0's x_acts via L2->SMEM cp.async BEFORE issuing DRAM weight loads so the
        // L2 copy hides behind DRAM weight latency and the dp4a loop reads x_acts via LDS.128
        // without L1/TEX contention. Contiguous warp blocks (stride 1) keep adjacent 144 B units
        // in shared 128 B cache lines.
        int token0 = __ldg(dispatch.entries + first) / top_k;
        stage_async(reinterpret_cast<const std::uint8_t*>(
                        x_acts + static_cast<std::size_t>(token0) * kGateUpBlocks),
                    reinterpret_cast<std::uint8_t*>(sm.acts), sizeof(A16Act) * kGateUpBlocks);
        const int base = warp * kGateUpWarpUnits;
        UnitRows w[kGateUpSteps];
        load_warp_units<kGateUpWarpUnits>(matrix, base, 1, w);
        for (int c = 0; c < count; ++c) {
            const int token = c == 0 ? token0 : (__ldg(dispatch.entries + first + c) / top_k);
            if (c > 0) {
                __syncthreads();
                stage_async(reinterpret_cast<const std::uint8_t*>(
                                x_acts + static_cast<std::size_t>(token) * kGateUpBlocks),
                            reinterpret_cast<std::uint8_t*>(sm.acts),
                            sizeof(A16Act) * kGateUpBlocks);
            }
            stage_wait();
            __syncthreads();
            std::int64_t lo, hi;
            a16_row_sums<kGateUpWarpUnits>(w, base, 1, sm.acts, lo, hi);
            if (lane < 8) {
                sm.partial[0][warp][lane]     = lo;
                sm.partial[0][warp][lane + 8] = hi;
            }
            __syncthreads();
            if (warp == 0 && lane < 16) {
                gate_up_write_h_col<H, I, kLimit>(sm.partial[0], lane, token, first + c, g,
                                                  x_emax, scales_ptr, h_plane, job_ctas, job,
                                                  count_elements);
            }
        }
    } else {
        // Streamed geometry: read x_acts directly through L1/L2 (__ldg, uniform across lanes 8s..8s+7
        // and all row-group CTAs of the job) and reuse each streamed weight chunk across up to
        // kA16StreamBatch columns with identical exact int64 sums.
        if (count == 1) {
            const int token    = __ldg(dispatch.entries + first) / top_k;
            const A16Act* acts = x_acts + static_cast<std::size_t>(token) * kGateUpBlocks;
            std::int64_t lo = 0, hi = 0;
            for (int k0 = 0; k0 < kGateUpSteps; k0 += kA16RowChunkSteps) {
                UnitRows w[kA16RowChunkSteps];
#pragma unroll
                for (int step = 0; step < kA16RowChunkSteps; ++step) {
                    w[step] = load_unit_rows(
                        matrix + static_cast<std::size_t>(warp + (4 * (k0 + step) + s) * kWarps) * moe::kUnitBytes, i);
                }
#pragma unroll
                for (int step = 0; step < kA16RowChunkSteps; ++step) {
                    a16_unit_terms(w[step], ldg_a16_act(acts + warp + (4 * (k0 + step) + s) * kWarps), lo, hi);
                }
            }
#pragma unroll
            for (int offset = 8; offset <= 16; offset <<= 1) {
                lo += __shfl_xor_sync(0xFFFFFFFFU, lo, offset);
                hi += __shfl_xor_sync(0xFFFFFFFFU, hi, offset);
            }
            if (lane < 8) {
                sm.partial[0][warp][lane]     = lo;
                sm.partial[0][warp][lane + 8] = hi;
            }
            __syncthreads();
            if (warp == 0 && lane < 16) {
                gate_up_write_h_col<H, I, kLimit>(sm.partial[0], lane, token, first, g, x_emax,
                                                  scales_ptr, h_plane, job_ctas, job, count_elements);
            }
            return;
        }
        for (int c0 = 0; c0 < count; c0 += kA16StreamBatch) {
            if (c0 > 0) { __syncthreads(); }
            const int batch = min(kA16StreamBatch, count - c0);
            if (threadIdx.x < kA16StreamBatch) {
                sm.tokens[threadIdx.x] = static_cast<int>(threadIdx.x) < batch
                                             ? __ldg(dispatch.entries + first + c0 + threadIdx.x) / top_k
                                             : 0;
            }
            __syncthreads();
            std::int64_t lo[kA16StreamBatch] = {}, hi[kA16StreamBatch] = {};
            UnitRows cur[kA16MultiChunkSteps];
#pragma unroll
            for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                cur[step] = load_unit_rows(
                    matrix + static_cast<std::size_t>(warp + (4 * step + s) * kWarps) * moe::kUnitBytes, i);
            }
            for (int k0 = 0; k0 < kGateUpSteps; k0 += kA16MultiChunkSteps) {
                UnitRows nxt[kA16MultiChunkSteps];
                const bool has_next = k0 + kA16MultiChunkSteps < kGateUpSteps;
                if (has_next) {
#pragma unroll
                    for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                        nxt[step] = load_unit_rows(
                            matrix + static_cast<std::size_t>(warp + (4 * (k0 + kA16MultiChunkSteps + step) + s) * kWarps) *
                                         moe::kUnitBytes,
                            i);
                    }
                }
#pragma unroll
                for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                    const DecodedUnitRows d = decode_unit_rows(cur[step]);
                    const int blk           = warp + (4 * (k0 + step) + s) * kWarps;
#pragma unroll
                    for (int b = 0; b < kA16StreamBatch; ++b) {
                        if (b < batch) {
                            const A16Act* acts = x_acts + static_cast<std::size_t>(sm.tokens[b]) * kGateUpBlocks;
                            a16_decoded_terms(d, ldg_a16_act(acts + blk), lo[b], hi[b]);
                        }
                    }
                }
                if (has_next) {
#pragma unroll
                    for (int step = 0; step < kA16MultiChunkSteps; ++step) { cur[step] = nxt[step]; }
                }
            }
#pragma unroll
            for (int b = 0; b < kA16StreamBatch; ++b) {
                if (b < batch) {
#pragma unroll
                    for (int offset = 8; offset <= 16; offset <<= 1) {
                        lo[b] += __shfl_xor_sync(0xFFFFFFFFU, lo[b], offset);
                        hi[b] += __shfl_xor_sync(0xFFFFFFFFU, hi[b], offset);
                    }
                    if (lane < 8) {
                        sm.partial[b][warp][lane]     = lo[b];
                        sm.partial[b][warp][lane + 8] = hi[b];
                    }
                }
            }
            __syncthreads();
            if (warp < batch && lane < 16) {
                gate_up_write_h_col<H, I, kLimit>(sm.partial[warp], lane, sm.tokens[warp],
                                                  first + c0 + warp, g, x_emax, scales_ptr, h_plane,
                                                  job_ctas, job, count_elements);
            }
        }
    }
}

// A down CTA's per-job wait. The gate/up pass's CTAs count every h element they store with a
// fire-and-forget release (gate_up_rows_kernel_a16), so polling the job's count with acquire
// loads until all `target` elements have been counted synchronizes with all their h stores. It
// replaces the grid-wide PDL wait: a job's down CTAs proceed as soon as that job's h is complete,
// while other jobs' gate/up CTAs still run, and this grid's completion still implies the gate/up
// pass's writes — every job a down CTA served was fully counted before it proceeded.
// Bounded (kErrorRowsWaitTimeout, the DeviceFault convention — a trap would lose the context, and
// on sm_120 one hung the driver until a power cycle): the fast path stays one acquire load, and
// only a count found incomplete starts the clock. A count still short of its target after
// source.rows_wait_timeout_ns never completes (a gate/up job counts its elements in
// microseconds, so only a producer bug holds it back), so the wait reports the code through the
// call's error word and returns false: the CTA leaves h unread — the round fails, its outputs
// undefined as with the other faults — and the stream drains instead of the GPU hanging forever.
__device__ __forceinline__ bool wait_job_h(const MoeExpertSource& source, const std::uint32_t* count,
                                           unsigned target) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(count) : "memory");
    if (v >= target) { return true; }
    const std::uint64_t start = global_ns();
    do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(count) : "memory");
        if (v >= target) { return true; }
        if (global_ns() - start > source.rows_wait_timeout_ns) {
            report_error(source, offloaded_moe::kErrorRowsWaitTimeout);
            return false;
        }
        __nanosleep(64);
    } while (true);
}

// The down pass's single-column encode: branchless FP32 a16_value_scaled with two CTA barriers
// (every active warp derives emax from warp maxima directly, eliminating the thread-0 broadcast barrier).
template <int I>
__device__ __forceinline__ void encode_a16_h(const std::uint16_t* column, A16Act* acts, int* emax,
                                             unsigned (&key)[kWarps]) {
    constexpr int kVectors     = I / 8;
    constexpr int kActiveWarps = (kVectors + 31) / 32;
    static_assert(kVectors <= kThreads && I % 16 == 0);
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
    unsigned words[4] = {};
    if (t < kVectors) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(column) + t);
        words[0] = v.x;
        words[1] = v.y;
        words[2] = v.z;
        words[3] = v.w;
    }
    if (warp < kActiveWarps) {
        unsigned m = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) { m = max(m, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU)); }
        m = __reduce_max_sync(0xFFFFFFFFU, m);
        if (lane == 0) { key[warp] = m; }
    }
    __syncthreads();
    if (t < kVectors) {
        unsigned k = 0;
#pragma unroll
        for (int w = 0; w < kActiveWarps; ++w) { k = max(k, key[w]); }
        const int e = a16_column_exponent(k);
        if (t == 0) { emax[0] = e; }
        A16Act& out = acts[t >> 1];
        if (e == canon::kA16NonFinite) {
            const int q0 = 2 * (t & 1);
            out.lo[q0] = out.lo[q0 + 1] = 0U;
            out.mid[q0] = out.mid[q0 + 1] = 0U;
            out.hi[q0] = out.hi[q0 + 1] = 0;
        } else {
            float s1, s2;
            a16_encode_scales(e, s1, s2);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int q            = 2 * (t & 1) + half;
                const unsigned w0      = words[2 * half];
                const unsigned w1      = words[2 * half + 1];
                const std::uint32_t x0 = a16_value_scaled(static_cast<std::uint16_t>(w0 & 0xFFFFU), s1, s2);
                const std::uint32_t x1 = a16_value_scaled(static_cast<std::uint16_t>(w0 >> 16), s1, s2);
                const std::uint32_t x2 = a16_value_scaled(static_cast<std::uint16_t>(w1 & 0xFFFFU), s1, s2);
                const std::uint32_t x3 = a16_value_scaled(static_cast<std::uint16_t>(w1 >> 16), s1, s2);
                out.lo[q]  = __byte_perm(__byte_perm(x0, x1, 0x0040U), __byte_perm(x2, x3, 0x0040U), 0x5410U);
                out.mid[q] = __byte_perm(__byte_perm(x0, x1, 0x0051U), __byte_perm(x2, x3, 0x0051U), 0x5410U);
                out.hi[q]  = static_cast<std::int32_t>(
                    __byte_perm(__byte_perm(x0, x1, 0x0062U), __byte_perm(x2, x3, 0x0062U), 0x5410U));
            }
        }
    }
    __syncthreads();
}

template <int H, int I>
struct DownRowShared16 {
    static constexpr bool kHeld =
        (moe::Nvfp4Geometry<H, I>::kDownBlocks / 2 / 4) <= kA16RowHeldSteps;
    static constexpr int kActCols     = kHeld ? 1 : kA16StreamBatch;
    static constexpr int kPartialCols = kHeld ? 1 : kA16StreamBatch;
    A16Act acts[kActCols][moe::Nvfp4Geometry<H, I>::kHBlocks];
    std::int64_t partial[kPartialCols][kWarps][16];
    int emax[kActCols];
    unsigned key[kWarps];
};

// One CTA per (4 down row groups, job): warps 2r and 2r + 1 take row group 4 * tile + r, blocks
// 0..19 and 20..39. A programmatic dependent of the gate/up pass: the dispatch, the job records,
// the frames and the weights are read before the wait, h_plane only after it. In a call of at
// most kA16PerJobWaitColumns columns the wait is the job's own element count (wait_job_h), not
// the grid-wide PDL wait — a job's down CTAs proceed as soon as that job's h is complete, while
// the other jobs' gate/up CTAs still run — because there the earlier start measured faster; in a
// wider call both passes contend for the same DRAM and the whole-grid wait measured faster. The
// per-job wait is bounded: past rows_wait_timeout_ns the CTA reports kErrorRowsWaitTimeout and
// returns without reading h.
template <int H, int I>
__global__ void __launch_bounds__(kThreads, kA16RowsMinCtas)
    down_rows_kernel_a16(MoeDispatch dispatch, MoeExpertSource source, int hidden,
                         const std::uint8_t* const* __restrict__ job_records,
                         const std::int32_t* __restrict__ cpu_flags, int job_base,
                         const std::uint16_t* __restrict__ h_plane,
                         const std::uint32_t* __restrict__ job_ctas, bool per_job_wait,
                         bf16* __restrict__ outputs, PassPhase phase) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm                     = *reinterpret_cast<DownRowShared16<H, I>*>(smem_raw);
    constexpr int kDownBlocks    = moe::Nvfp4Geometry<H, I>::kDownBlocks;
    constexpr int kDownWarpUnits = kDownBlocks / 2;
    const int job  = job_base + static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int expert = 0, first = 0, count = 0;
    const std::uint8_t* record = nullptr;
    if (job < *dispatch.job_count && (cpu_flags == nullptr || cpu_flags[job] == 0)) {
        expert = dispatch.jobs[job];
        record = pass_record(phase, source, expert, job_records, job);
    }
    moe::ExpertScales scales{};
    if (record != nullptr) {
        scales = source.scales[expert];
        first  = dispatch.offsets[expert];
        count  = dispatch.offsets[expert + 1] - first;
        if (moe::wide_route(count, scales)) { record = nullptr; }
    }
    const int group = kDownGroups * tile + warp / 2, base = (warp % 2) * kDownWarpUnits;
    constexpr int kDownSteps = kDownWarpUnits / 4;
    const std::uint8_t* down_matrix =
        record + moe::Nvfp4Geometry<H, I>::kGateUpBytes +
        static_cast<std::size_t>(group) * kDownBlocks * moe::kUnitBytes;
    const int s = lane >> 3, i = lane & 7;
    // The held-or-streamed weight choice of gate_up_rows_kernel_a16 (kA16RowHeldSteps): held
    // geometries preload all units before the wait; streamed geometries preload their first
    // kA16RowChunkSteps-unit chunk before the wait and reuse every chunk across up to
    // kA16StreamBatch columns after it (exact int64 sums, identical bits).
    UnitRows w0[kDownSteps <= kA16RowHeldSteps ? kDownSteps : kA16MultiChunkSteps];
    if (record != nullptr) {
        if constexpr (kDownSteps <= kA16RowHeldSteps) {
            load_warp_units<kDownWarpUnits>(down_matrix, base, 1, w0);
        } else {
#pragma unroll
            for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                w0[step] = load_unit_rows(
                    down_matrix + static_cast<std::size_t>(base + 4 * step + s) * moe::kUnitBytes, i);
            }
        }
    }
    if (per_job_wait) {
        if (record == nullptr) { return; }
        __shared__ int h_ready; // wait_job_h's outcome, written by thread 0 and read past the barrier
        if (threadIdx.x == 0) {
            h_ready = wait_job_h(source, job_ctas + job,
                                 8U * moe::Nvfp4Geometry<H, I>::kGateUpRowGroups *
                                     static_cast<unsigned>(count));
        }
        __syncthreads();
        if (h_ready == 0) { return; } // the wait's bound passed: the call's error word fails the round
    } else {
        pdl::wait_for_dependencies();
        if (record == nullptr) { return; }
    }
    static_assert(16 * kDownGroups == 64 && kA16StreamBatch * 64 == kThreads);
    if constexpr (kDownSteps <= kA16RowHeldSteps) {
        for (int c = 0; c < count; ++c) {
            if (c > 0) { __syncthreads(); }
            encode_a16_h<I>(h_plane + static_cast<std::size_t>(first + c) *
                                          moe::wide::A16Rows<H, I>::kHRowElements,
                            sm.acts[0], &sm.emax[0], sm.key);
            std::int64_t lo, hi;
            a16_row_sums<kDownWarpUnits>(w0, base, 1, sm.acts[0], lo, hi);
            if (lane < 8) {
                sm.partial[0][warp][lane]     = lo;
                sm.partial[0][warp][lane + 8] = hi;
            }
            __syncthreads();
            if (threadIdx.x < 16 * kDownGroups) {
                const int row = threadIdx.x, r = row / 16, k = row % 16;
                const std::int64_t total = sm.partial[0][2 * r][k] + sm.partial[0][2 * r + 1][k];
                const int entry          = __ldg(dispatch.entries + first + c);
                reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(entry) * hidden +
                                                          16 * kDownGroups * tile + row] =
                    canon::a16_row_output(total, sm.emax[0], scales.alpha_down);
            }
        }
    } else if (count == 1) {
        encode_a16_h<I>(h_plane + static_cast<std::size_t>(first) *
                                      moe::wide::A16Rows<H, I>::kHRowElements,
                        sm.acts[0], &sm.emax[0], sm.key);
        std::int64_t lo = 0, hi = 0;
        for (int k0 = 0; k0 + kA16MultiChunkSteps < kDownSteps; k0 += kA16MultiChunkSteps) {
            UnitRows nxt[kA16MultiChunkSteps];
#pragma unroll
            for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                nxt[step] = load_unit_rows(
                    down_matrix +
                        static_cast<std::size_t>(base + 4 * (k0 + kA16MultiChunkSteps + step) + s) * moe::kUnitBytes,
                    i);
            }
#pragma unroll
            for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                a16_unit_terms(w0[step], sm.acts[0][base + 4 * (k0 + step) + s], lo, hi);
            }
#pragma unroll
            for (int step = 0; step < kA16MultiChunkSteps; ++step) { w0[step] = nxt[step]; }
        }
#pragma unroll
        for (int step = 0; step < kA16MultiChunkSteps; ++step) {
            a16_unit_terms(w0[step], sm.acts[0][base + 4 * (kDownSteps - kA16MultiChunkSteps + step) + s], lo, hi);
        }
#pragma unroll
        for (int offset = 8; offset <= 16; offset <<= 1) {
            lo += __shfl_xor_sync(0xFFFFFFFFU, lo, offset);
            hi += __shfl_xor_sync(0xFFFFFFFFU, hi, offset);
        }
        if (lane < 8) {
            sm.partial[0][warp][lane]     = lo;
            sm.partial[0][warp][lane + 8] = hi;
        }
        __syncthreads();
        if (threadIdx.x < 16 * kDownGroups) {
            const int row = threadIdx.x, r = row / 16, k = row % 16;
            const std::int64_t total = sm.partial[0][2 * r][k] + sm.partial[0][2 * r + 1][k];
            const int entry          = __ldg(dispatch.entries + first);
            reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(entry) * hidden + 16 * kDownGroups * tile + row] =
                canon::a16_row_output(total, sm.emax[0], scales.alpha_down);
        }
    } else {
        for (int c0 = 0; c0 < count; c0 += kA16StreamBatch) {
            if (c0 > 0) { __syncthreads(); }
            const int batch = min(kA16StreamBatch, count - c0);
            for (int b = 0; b < batch; ++b) {
                encode_a16_h<I>(h_plane + static_cast<std::size_t>(first + c0 + b) *
                                              moe::wide::A16Rows<H, I>::kHRowElements,
                                sm.acts[b], &sm.emax[b], sm.key);
            }
            if (c0 > 0) {
#pragma unroll
                for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                    w0[step] = load_unit_rows(
                        down_matrix + static_cast<std::size_t>(base + 4 * step + s) * moe::kUnitBytes, i);
                }
            }
            std::int64_t lo[kA16StreamBatch] = {}, hi[kA16StreamBatch] = {};
            for (int k0 = 0; k0 + kA16MultiChunkSteps < kDownSteps; k0 += kA16MultiChunkSteps) {
                UnitRows nxt[kA16MultiChunkSteps];
#pragma unroll
                for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                    nxt[step] = load_unit_rows(
                        down_matrix +
                            static_cast<std::size_t>(base + 4 * (k0 + kA16MultiChunkSteps + step) + s) * moe::kUnitBytes,
                        i);
                }
#pragma unroll
                for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                    const DecodedUnitRows d = decode_unit_rows(w0[step]);
                    const int blk           = base + 4 * (k0 + step) + s;
#pragma unroll
                    for (int b = 0; b < kA16StreamBatch; ++b) {
                        if (b < batch) { a16_decoded_terms(d, sm.acts[b][blk], lo[b], hi[b]); }
                    }
                }
#pragma unroll
                for (int step = 0; step < kA16MultiChunkSteps; ++step) { w0[step] = nxt[step]; }
            }
#pragma unroll
            for (int step = 0; step < kA16MultiChunkSteps; ++step) {
                const DecodedUnitRows d = decode_unit_rows(w0[step]);
                const int blk           = base + 4 * (kDownSteps - kA16MultiChunkSteps + step) + s;
#pragma unroll
                for (int b = 0; b < kA16StreamBatch; ++b) {
                    if (b < batch) { a16_decoded_terms(d, sm.acts[b][blk], lo[b], hi[b]); }
                }
            }
#pragma unroll
            for (int b = 0; b < kA16StreamBatch; ++b) {
                if (b < batch) {
#pragma unroll
                    for (int offset = 8; offset <= 16; offset <<= 1) {
                        lo[b] += __shfl_xor_sync(0xFFFFFFFFU, lo[b], offset);
                        hi[b] += __shfl_xor_sync(0xFFFFFFFFU, hi[b], offset);
                    }
                    if (lane < 8) {
                        sm.partial[b][warp][lane]     = lo[b];
                        sm.partial[b][warp][lane + 8] = hi[b];
                    }
                }
            }
            __syncthreads();
            const int tid = static_cast<int>(threadIdx.x);
            const int b = tid >> 6, row = tid & 63;
            if (b < batch) {
                const int r = row >> 4, k = row & 15;
                const std::int64_t total = sm.partial[b][2 * r][k] + sm.partial[b][2 * r + 1][k];
                const int entry          = __ldg(dispatch.entries + first + c0 + b);
                reinterpret_cast<std::uint16_t*>(outputs)[static_cast<std::size_t>(entry) * hidden +
                                                          16 * kDownGroups * tile + row] =
                    canon::a16_row_output(total, sm.emax[b], scales.alpha_down);
            }
        }
    }
}

template <int H, int I>
void launch_expert_pass_a16_rows(const MoeDispatch& dispatch, const MoeExpertSource& source,
                                 int top_k, const std::uint8_t* const* job_records,
                                 const std::int32_t* flags, int base, int jobs,
                                 const moe::wide::ExpertsWorkspace& layout, bool per_job_wait,
                                 bf16* outputs, cudaStream_t stream, PassPhase phase) {
    constexpr float kLimit = moe::geometry_swiglu_limit<H, I>();
    auto* h_plane = reinterpret_cast<std::uint16_t*>(layout.h_rows);
    gate_up_rows_kernel_a16<H, I, kLimit><<<dim3(moe::Nvfp4Geometry<H, I>::kGateUpRowGroups, jobs),
                                            kThreads, sizeof(GateUpRowShared16<H, I>), stream>>>(
        dispatch, source, top_k, job_records, flags, base,
        reinterpret_cast<const A16Act*>(layout.x_acts), layout.x_acts_emax, h_plane,
        layout.job_ctas, per_job_wait, phase);
    check_launch("A16 gate/up rows");
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(moe::Nvfp4Geometry<H, I>::kDownRowGroups / kDownGroups, jobs), dim3(kThreads),
         sizeof(DownRowShared16<H, I>), stream},
        down_rows_kernel_a16<H, I>, dispatch, source, static_cast<int>(H), job_records, flags, base,
        static_cast<const std::uint16_t*>(h_plane),
        static_cast<const std::uint32_t*>(layout.job_ctas), per_job_wait, outputs, phase));
}



#include "ops/offloaded_sparse_moe/cuda/narrow_a16_mma.cuh"

} // namespace

void nvfp4_prepare_x(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                     const wide::ExpertsWorkspace& layout, cudaStream_t stream) {
    if (x.ne[1] <= static_cast<std::int64_t>(kA16RowsMaxColumns)) {
        with_nvfp4_geometry(source.geometry, [&](auto geometry) {
            launch_encode_x_acts<decltype(geometry)::kHidden, decltype(geometry)::kIntermediate>(
                x, max_jobs, layout, stream);
        });
    } else {
        with_nvfp4_geometry(source.geometry, [&](auto geometry) {
            launch_prepare_a16_nmma<decltype(geometry)::kHidden, decltype(geometry)::kIntermediate>(
                x, static_cast<int>(max_jobs), layout, stream);
        });
    }
}

void nvfp4_launch_pass(const PassArgs& a) {
    const int columns = a.columns_out / a.top_k;
    if (a.source.activation == moe::ExpertActivation::kA16) {
        const bool rows = columns <= kA16RowsMaxColumns;
        with_nvfp4_geometry(a.source.geometry, [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden;
            constexpr int I = decltype(geometry)::kIntermediate;
            if (rows) {
                launch_expert_pass_a16_rows<H, I>(a.dispatch, a.source, a.top_k, a.job_records,
                                                  a.flags, a.base, a.jobs, a.layout,
                                                  columns <= kA16PerJobWaitColumns, a.outputs,
                                                  a.stream, a.phase);
            } else {
                launch_expert_pass_a16_nmma<H, I>(columns, a.dispatch, a.source, a.top_k,
                                                  a.job_records, a.flags, a.base, a.jobs, a.layout,
                                                  a.outputs, a.stream, a.phase);
            }
        });
        return;
    }
    launch_expert_pass(a.x, a.dispatch, a.source, a.top_k, a.job_records, a.flags, a.base, a.jobs,
                       a.layout.h_blocks, a.columns_out, a.outputs, a.stream, a.phase);
}

} // namespace infernix::ops::offloaded_moe::backend
