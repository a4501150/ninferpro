// The wide route of offloaded_sparse_moe: work planning, A4 quantization of x for the wide
// entries, TMA descriptors and the per-pass GEMM launches (wide_expert.h, wide_expert.cuh), and the
// W4A16 route's limb encodings and exact integer GEMMs (wide_expert_a16.cuh).

#include "ops/offloaded_sparse_moe/cuda/wide_expert_a16.cuh"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::ops::offloaded_moe::wide {
namespace {

constexpr int kPlanThreads     = 256;
constexpr int kPlanWarps       = kPlanThreads / 32;
constexpr int kQuantizeThreads = 256;

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe wide ") + what + ": " + cudaGetErrorString(error));
    }
}

// One CTA: the call's wide work tiles, (job, first column) for each 64-column slice of every wide
// job in job order, and for each pass of pass_jobs jobs the index of its first tile.
__global__ void __launch_bounds__(kPlanThreads)
    plan_kernel(MoeDispatch dispatch, const ExpertScales* __restrict__ scales,
                const std::int32_t* __restrict__ cpu_flags, bool all_jobs, int max_jobs,
                int pass_jobs, int passes, std::int32_t* __restrict__ tiles,
                std::int32_t* __restrict__ pass_tiles) {
    __shared__ int warp_totals[kPlanWarps];
    const int tid         = static_cast<int>(threadIdx.x);
    const int lane        = tid & 31;
    const int warp        = tid >> 5;
    const int jobs        = min(*dispatch.job_count, max_jobs);
    const int total_slots = passes * pass_jobs;
    int base              = 0;
    for (int chunk = 0; chunk < total_slots; chunk += kPlanThreads) {
        const int job = chunk + tid;
        int n         = 0;
        if (job < jobs) {
            const int expert  = dispatch.jobs[job];
            const int columns = dispatch.offsets[expert + 1] - dispatch.offsets[expert];
            const bool active = cpu_flags == nullptr || cpu_flags[job] == 0;
            if (active && (all_jobs || wide_route(columns, scales[expert]))) {
                n = (columns + kTileColumns - 1) / kTileColumns;
            }
        }
        int v = n;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int other = __shfl_up_sync(0xFFFFFFFFU, v, offset);
            if (lane >= offset) { v += other; }
        }
        if (lane == 31) { warp_totals[warp] = v; }
        __syncthreads();
        if (warp == 0) {
            int wv = lane < kPlanWarps ? warp_totals[lane] : 0;
#pragma unroll
            for (int offset = 1; offset < kPlanWarps; offset <<= 1) {
                const int other = __shfl_up_sync(0xFFFFFFFFU, wv, offset);
                if (lane >= offset) { wv += other; }
            }
            if (lane < kPlanWarps) { warp_totals[lane] = wv; }
        }
        __syncthreads();
        const int warp_prefix = warp > 0 ? warp_totals[warp - 1] : 0;
        const int first       = base + warp_prefix + v - n;
        for (int i = 0; i < n; ++i) {
            tiles[2 * (first + i)]     = job;
            tiles[2 * (first + i) + 1] = i * kTileColumns;
        }
        if (job % pass_jobs == 0 && job / pass_jobs < passes) { pass_tiles[job / pass_jobs] = first; }
        base += warp_totals[kPlanWarps - 1];
        if (chunk + kPlanThreads < total_slots) { __syncthreads(); }
    }
    if (tid == 0) { pass_tiles[passes] = base; }
}

// A4(x) of every wide entry with its expert's gate/up input scale, in the plane layout of
// wide_expert.h: row p (the entry's dispatch index) holds 1,280 code bytes then 160 scale bytes.
__global__ void __launch_bounds__(kQuantizeThreads)
    quantize_kernel(const std::uint16_t* __restrict__ x, int top_k, MoeDispatch dispatch,
                    const ExpertScales* __restrict__ scales, const std::int32_t* __restrict__ tiles,
                    const std::int32_t* __restrict__ pass_tiles, int passes, std::uint8_t* __restrict__ plane) {
    const int total = pass_tiles[passes];
    for (int tile = static_cast<int>(blockIdx.x); tile < total; tile += static_cast<int>(gridDim.x)) {
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int first  = dispatch.offsets[expert] + column;
        const int count  = min(kTileColumns, dispatch.offsets[expert + 1] - first);
        const float scale = scales[expert].input_gate;
        for (int task = static_cast<int>(threadIdx.x); task < count * kGateUpBlocks; task += kQuantizeThreads) {
            const int i = task / kGateUpBlocks, b = task % kGateUpBlocks;
            const int p = first + i;
            const int t = dispatch.entries[p] / top_k;
            const auto* source = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * kHidden + 16 * b);
            const uint4 v0 = source[0], v1 = source[1];
            std::uint16_t v[16];
            const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                v[2 * w]     = static_cast<std::uint16_t>(words[w] & 0xFFFFU);
                v[2 * w + 1] = static_cast<std::uint16_t>(words[w] >> 16);
            }
            const canon::A4Codes q = canon::quantize_a4_codes(v, scale);
            unsigned low = 0, high = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                low |= (static_cast<unsigned>(q.code[j]) | (static_cast<unsigned>(q.code[4 + j]) << 4)) << (8 * j);
                high |= (static_cast<unsigned>(q.code[8 + j]) | (static_cast<unsigned>(q.code[12 + j]) << 4)) << (8 * j);
            }
            std::uint8_t* row  = plane + static_cast<std::size_t>(p) * kXRowBytes;
            const int position = plane_block(b);
            *reinterpret_cast<uint2*>(row + 8 * position) = make_uint2(low, high);
            row[kXCodeBytes + position]                   = q.scale_word;
        }
    }
}

Descriptors make_descriptors(const std::uint8_t* x_plane, const std::uint8_t* h_plane, int entries) {
    const auto rows = static_cast<std::uint64_t>(entries);
    auto* x = const_cast<std::uint8_t*>(x_plane);
    auto* h = const_cast<std::uint8_t*>(h_plane);
    Descriptors d{};
    d.x_codes  = detail::nvfp4_make_tma_2d(x, CU_TENSOR_MAP_DATA_TYPE_UINT8, kXCodeBytes, rows, kXRowBytes,
                                           Schedule::kCodeRowBytes, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode wide x codes TMA");
    d.x_scales = detail::nvfp4_make_tma_2d(x + kXCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, kXScaleBytes, rows,
                                           kXRowBytes, 16, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide x scales TMA");
    d.h_codes  = detail::nvfp4_make_tma_2d(h, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHCodeBytes, rows, kHRowStride,
                                           Schedule::kCodeRowBytes, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_64B,
                                           "encode wide h codes TMA");
    // 40 scale bytes per row: the last K tile's 16-byte box also reads the 8 bytes after them
    // (inside the row), which no MMA step uses.
    d.h_scales = detail::nvfp4_make_tma_2d(h + kHCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8, kHScaleMapBytes, rows,
                                           kHRowStride, 16, Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide h scales TMA");
    return d;
}

// Kernel parameters are copied at launch, so one host copy serves every call in turn.
Descriptors& host_descriptors() {
    static Descriptors descriptors;
    return descriptors;
}

} // namespace

std::int32_t max_tiles(std::int32_t max_jobs, std::int32_t entries) {
    return max_jobs + (entries + kTileColumns - 1) / kTileColumns;
}

namespace {

// Byte offsets of the workspace's regions; `end` is its size.
struct Offsets {
    std::size_t job_records, cpu_flags, cpu_call, tiles, pass_tiles;
    std::size_t h_blocks, x_plane;                      // W4A4
    std::size_t x_limbs, h_rows, x_emax, h_emax;        // W4A16
    std::size_t x_acts, x_acts_emax;                    // W4A16 dp4a narrow route
    std::size_t job_ctas;                               // W4A16 tensor-core narrow route
    std::size_t x_terms_plane, x_token_terms, x_row_scale, h_terms_plane, h_row_scale; // W4A16 residual A4
    std::size_t ggml_planes;                            // GGUF banks' kGgmlBf16
    std::size_t exl3_xh, exl3_gu, exl3_partials;        // EXL3 banks (ExpertBankKind::kExl3)
    bool has_ggml_planes;
    std::size_t end;
};

Offsets offsets(std::int32_t max_jobs, std::int32_t entries, std::int32_t columns,
                ExpertActivation activation, WideA16 wide_a16, const Geometry& geometry,
                ExpertBankKind bank) {
    const int a16_x_row_bytes   = geometry.hidden / kA16KTile * kA16LimbTileBytes;
    const int a16_h_row_bytes   = geometry.intermediate / kA16KTile * kA16LimbTileBytes;
    const int terms_x_row_bytes = kResidualTerms * (geometry.hidden / 2 + (geometry.hidden / 16 + 15) / 16 * 16);
    const int terms_h_stride    = geometry.intermediate == kIntermediate
                                      ? kHBlocks * static_cast<int>(sizeof(canon::A4Block))
                                      : geometry.intermediate / 2 + (geometry.intermediate / 16 + 15) / 16 * 16;
    const int terms_h_row_bytes = kResidualTerms * terms_h_stride;
    const int terms_h_inplace_bytes =
        (std::max(geometry.intermediate * 2, terms_h_row_bytes) + 15) / 16 * 16;
    const bool a4_all =
        bank == ExpertBankKind::kNvfp4 && a4_residual_all_jobs(columns, activation, wide_a16, geometry);
    if (max_jobs <= 0 || entries <= 0 || columns <= 0) {
        throw std::invalid_argument("offloaded_sparse_moe experts workspace: empty call");
    }
    const auto e = static_cast<std::size_t>(entries), j = static_cast<std::size_t>(max_jobs);
    const auto t = static_cast<std::size_t>(columns);
    Offsets o{};
    std::size_t p = 0;
    const auto take = [&p](std::size_t bytes) {
        const std::size_t at = p;
        p += round256(bytes);
        return at;
    };
    o.job_records = take(j * sizeof(void*));
    o.cpu_flags   = take(j * sizeof(std::int32_t));
    o.cpu_call    = take(kCpuCallBytes);
    const std::size_t tiles_cap =
        bank == ExpertBankKind::kExl3
            ? static_cast<std::size_t>(max_jobs + (entries + kExl3WideTileColumns - 1) / kExl3WideTileColumns)
            : static_cast<std::size_t>(max_tiles(max_jobs, entries));
    o.tiles      = take(tiles_cap * 2 * sizeof(std::int32_t));
    o.pass_tiles = take((j + 2) * sizeof(std::int32_t));

    switch (bank) {
    case ExpertBankKind::kExl3: {
        const std::size_t xh_mult   = columns <= kMaxColumns ? 2ULL : 1ULL;
        const std::size_t xh_stride = static_cast<std::size_t>(std::max(geometry.hidden, geometry.intermediate));
        o.exl3_xh = take(xh_mult * e * xh_stride * sizeof(std::uint16_t));
        o.exl3_gu = take(e * 2ULL * static_cast<std::size_t>(geometry.intermediate) * sizeof(std::uint16_t));
        if (columns <= kMaxColumns) {
            const std::size_t max_out =
                static_cast<std::size_t>(std::max(2 * geometry.intermediate, geometry.hidden));
            o.exl3_partials = take(8ULL * e * max_out * sizeof(float));
        }
        o.end = p;
        return o;
    }
    case ExpertBankKind::kGgml:
    case ExpertBankKind::kFp8Block:
        o.x_acts      = take(t * a16_x_row_bytes);
        o.x_acts_emax = take(t * sizeof(std::int32_t));
        o.x_limbs     = take(t * a16_x_row_bytes);
        o.h_rows      = take(e * a16_h_row_bytes);
        o.x_emax      = take(t * sizeof(std::int32_t));
        o.h_emax      = take(e * sizeof(std::int32_t));
        o.job_ctas    = take(j * sizeof(std::uint32_t));
        if (bank == ExpertBankKind::kGgml && wide_a16 == WideA16::kGgmlBf16 &&
            columns >= kGgmlBf16MinColumns && geometry.hidden == kDefaultGeometry.hidden) {
            o.ggml_planes     = take(kGgmlBf16PlaneBytes);
            o.has_ggml_planes = true;
        }
        o.end = p;
        return o;
    case ExpertBankKind::kNvfp4:
        break;
    }
    // NVFP4 bank (W4A4 or W4A16 exact / residual A4).
    if (activation == ExpertActivation::kA16 && !a4_all) {
        o.x_acts      = take(t * a16_x_row_bytes);
        o.x_acts_emax = take(t * sizeof(std::int32_t));
    }
    if (activation == ExpertActivation::kA16 && wide_a16 == WideA16::kA4Residual) {
        if (a4_all) {
            o.h_rows        = take(std::max(e * terms_h_inplace_bytes, t * terms_x_row_bytes));
            o.x_token_terms = o.h_rows;
            o.h_terms_plane = o.h_rows;
            o.x_terms_plane = take(e * terms_x_row_bytes);
            o.x_row_scale   = take(t * sizeof(float));
            o.h_row_scale   = take(e * sizeof(float));
        } else {
            o.h_rows        = take(e * a16_h_row_bytes);
            o.h_emax        = take(e * sizeof(std::int32_t));
            o.x_emax        = take(t * sizeof(std::int32_t));
            o.x_limbs       = take(t * a16_x_row_bytes);
            o.job_ctas      = take(j * sizeof(std::uint32_t));
            o.x_terms_plane = take(e * terms_x_row_bytes);
            o.x_token_terms = take(t * terms_x_row_bytes);
            o.x_row_scale   = take(t * sizeof(float));
            o.h_terms_plane = take(e * terms_h_row_bytes);
            o.h_row_scale   = take(e * sizeof(float));
        }
    } else if (activation == ExpertActivation::kA16) {
        o.x_limbs  = take(t * a16_x_row_bytes);
        o.h_rows   = take(e * a16_h_row_bytes);
        o.x_emax   = take(t * sizeof(std::int32_t));
        o.h_emax   = take(e * sizeof(std::int32_t));
        o.job_ctas = take(j * sizeof(std::uint32_t));
    } else {
        o.h_blocks = take(e * kHBlocks * sizeof(canon::A4Block));
        o.x_plane  = take(e * kXRowBytes);
    }
    o.end = p;
    return o;
}

// The limb-plane encoders (pack16, store_a16_block, unpack16, a16_key, a16_emax) are
// a16_limbs.cuh's, shared with the tensor-core narrow route, reached through wide_expert_a16.cuh.

constexpr int kEncodeWarps = 8;

// Every token's x limbs and column exponent (W4A16 wide calls): one CTA per token, a
// 16-element block per thread.
template <int H, int I>
__global__ void __launch_bounds__(H / 16)
    encode_x_kernel(const std::uint16_t* __restrict__ x, const std::int32_t* __restrict__ pass_tiles,
                    int passes, std::uint8_t* __restrict__ limbs, std::int32_t* __restrict__ emax) {
    if (pass_tiles[passes] == 0) { return; }
    constexpr int kThreads = H / 16;
    __shared__ unsigned keys[kThreads / 32];
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    const auto* source =
        reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * H + 16 * b);
    std::uint16_t v[16];
    unpack16(source[0], source[1], v);
    const unsigned key = __reduce_max_sync(0xFFFFFFFFU, a16_key(v));
    if (b % 32 == 0) { keys[b / 32] = key; }
    __syncthreads();
    unsigned all = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) { all = max(all, keys[w]); }
    const int e = a16_emax(all);
    store_a16_block(limbs + static_cast<std::size_t>(t) * A16Rows<H, I>::kXRowBytes, b, v, e);
    if (b == 0) { emax[t] = e; }
}

// The pass's wide entries' h rows rewritten in place from BF16 to limbs, with their exponents: one
// warp per entry, which holds the whole BF16 row in registers before it writes.
template <int H, int I>
__global__ void __launch_bounds__(kEncodeWarps * 32)
    encode_h_kernel(MoeDispatch dispatch, const std::int32_t* __restrict__ tiles,
                    const std::int32_t* __restrict__ pass_tiles, int pass,
                    std::uint8_t* __restrict__ h_rows, std::int32_t* __restrict__ h_emax) {
    constexpr int kBlocks     = I / 16; // a lane holds blocks lane, lane + 32, ... of the row
    constexpr int kMaxPerLane = (kBlocks + 31) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int warp = static_cast<int>(blockIdx.x) * kEncodeWarps + static_cast<int>(threadIdx.x) / 32;
    const int warps = static_cast<int>(gridDim.x) * kEncodeWarps;
    const int first_tile = pass_tiles[pass], tile_count = pass_tiles[pass + 1] - first_tile;
    for (int task = warp; task < tile_count * kTileColumns; task += warps) {
        const int tile = first_tile + task / kTileColumns, c = task % kTileColumns;
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int entry  = dispatch.offsets[expert] + column + c;
        if (entry >= dispatch.offsets[expert + 1]) { continue; } // warp-uniform
        std::uint8_t* row  = h_rows + static_cast<std::size_t>(entry) * A16Rows<H, I>::kHRowBytes;
        const auto* source = reinterpret_cast<const uint4*>(row);
        std::uint16_t v[kMaxPerLane][16] = {};
        unsigned key                     = 0;
#pragma unroll
        for (int t = 0; t < kMaxPerLane; ++t) {
            const int b = lane + 32 * t;
            if (b < kBlocks) {
                unpack16(source[2 * b], source[2 * b + 1], v[t]);
                key = max(key, a16_key(v[t]));
            }
        }
        const int e = a16_emax(__reduce_max_sync(0xFFFFFFFFU, key));
        __syncwarp();
#pragma unroll
        for (int t = 0; t < kMaxPerLane; ++t) {
            const int b = lane + 32 * t;
            if (b < kBlocks) { store_a16_block(row, b, v[t], e); }
        }
        if (lane == 0) { h_emax[entry] = e; }
    }
}

// ---------------------------------------------------------- W4A16 residual A4 (design §13.4)

// A row scale: amax / (6 * 448), so every block's first-term E4M3 scale stays finite. An all-zero row
// has scale 0 and zero terms; a non-finite row has scale NaN and zero terms, so the epilogues'
// products are NaN, as on the exact route.
__device__ __forceinline__ float residual_row_scale(float amax) {
    if (!isfinite(amax)) { return __int_as_float(0x7FC00000); }
    return amax > 0.0F ? amax / (6.0F * 448.0F) : 0.0F;
}

// The NVFP4 terms of one 16-element block of a BF16 row in the A4 plane layout: the A4 residual
// profile (ops/linear/nvfp4/nvfp4_codec.cuh, quantize_nvfp4_terms_k16) of the row divided by its row
// scale, with the codes re-paired from that codec's element order (byte i: elements 2i, 2i + 1) to
// the plane's (byte i: elements 8 (i / 4) + i % 4 and + 4, quantize_kernel's order).
struct TermBlock {
    unsigned low[kResidualTerms], high[kResidualTerms];
    std::uint8_t scale[kResidualTerms];
};

__device__ __forceinline__ void plane_order(std::uint32_t lo, std::uint32_t hi, unsigned& low, unsigned& high) {
    unsigned nibble[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) { nibble[k] = ((k < 8 ? lo : hi) >> (4 * (k % 8))) & 0xFU; }
    low = high = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        low |= (nibble[j] | (nibble[4 + j] << 4)) << (8 * j);
        high |= (nibble[8 + j] | (nibble[12 + j] << 4)) << (8 * j);
    }
}

// 16 BF16 values already loaded into registers `p0, p1`; `row_scale`: their row's (0 or NaN: zero terms).
__device__ __forceinline__ void term_block_packed(uint4 p0, uint4 p1, float row_scale, TermBlock& out) {
    const float divisor = row_scale > 0.0F ? 1.0F / row_scale : 0.0F;
    ops::detail::Nvfp4QuantizedK16 terms[kResidualTerms];
    ops::detail::quantize_nvfp4_terms_k16_packed<kResidualTerms>(p0, p1, divisor, terms);
#pragma unroll
    for (int term = 0; term < kResidualTerms; ++term) {
        plane_order(terms[term].codes_lo, terms[term].codes_hi, out.low[term], out.high[term]);
        out.scale[term] = terms[term].scale;
    }
}

// Writes block b's terms into a residual plane row: term t's A4 row at row + t * term_stride.
__device__ __forceinline__ void store_terms(std::uint8_t* row, int b, int code_bytes, int term_stride,
                                            const TermBlock& q) {
    const int position = plane_block(b);
#pragma unroll
    for (int term = 0; term < kResidualTerms; ++term) {
        std::uint8_t* at = row + term * term_stride;
        *reinterpret_cast<uint2*>(at + 8 * position) = make_uint2(q.low[term], q.high[term]);
        at[code_bytes + position]                    = q.scale[term];
    }
}

// Every token's x row scale and terms: one CTA per token, a 16-element block per thread. A token feeds
// up to top_k wide entries with the same terms, so they are formed once here and copied to the entries.
template <int H, int I>
__global__ void __launch_bounds__(H / 16)
    x_token_terms_kernel(const std::uint16_t* __restrict__ x,
                         const std::int32_t* __restrict__ pass_tiles, int passes,
                         float* __restrict__ row_scale, std::uint8_t* __restrict__ token_terms) {
    if (pass_tiles[passes] == 0) { return; }
    constexpr int kThreads = H / 16;
    using Terms            = A4Terms<H, I>;
    __shared__ float maxima[kThreads / 32];
    __shared__ float scale;
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(threadIdx.x);
    const auto* source =
        reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * H + 16 * b);
    const uint4 p0 = source[0], p1 = source[1];
    const unsigned words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    float amax = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float a     = fabsf(canon::bf16_to_f32(static_cast<std::uint16_t>(words[w] & 0xFFFFU)));
        const float b_val = fabsf(canon::bf16_to_f32(static_cast<std::uint16_t>(words[w] >> 16)));
        amax              = a > amax || a != a ? a : amax; // NaN propagates (the row then has no terms)
        amax              = b_val > amax || b_val != b_val ? b_val : amax;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
        amax              = other > amax || other != other ? other : amax;
    }
    if (b % 32 == 0) { maxima[b / 32] = amax; }
    __syncthreads();
    if (b == 0) {
        float all = 0.0F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) { all = maxima[w] > all || maxima[w] != maxima[w] ? maxima[w] : all; }
        scale        = residual_row_scale(all);
        row_scale[t] = scale;
    }
    __syncthreads();
    TermBlock q;
    term_block_packed(p0, p1, scale, q);
    store_terms(token_terms + static_cast<std::size_t>(t) * Terms::kXTermsRowBytes, b,
                Terms::kXCodeBytes, Terms::kXRowBytes, q);
}

// Every wide entry's x terms: its token's row of x_token_terms_kernel, as quantize_kernel lays out A4.
template <int H, int I>
__global__ void __launch_bounds__(kQuantizeThreads)
    copy_x_terms_kernel(int top_k, MoeDispatch dispatch, const std::int32_t* __restrict__ tiles,
                        const std::int32_t* __restrict__ pass_tiles, int passes,
                        const std::uint8_t* __restrict__ token_terms, std::uint8_t* __restrict__ plane) {
    using Terms          = A4Terms<H, I>;
    constexpr int kWords = Terms::kXTermsRowBytes / 16;
    static_assert(Terms::kXTermsRowBytes % 16 == 0);
    const int total = pass_tiles[passes];
    for (int tile = static_cast<int>(blockIdx.x); tile < total; tile += static_cast<int>(gridDim.x)) {
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int first  = dispatch.offsets[expert] + column;
        const int count  = min(kTileColumns, dispatch.offsets[expert + 1] - first);
        for (int task = static_cast<int>(threadIdx.x); task < count * kWords; task += kQuantizeThreads) {
            const int i = task / kWords, word = task % kWords;
            const int p = first + i;
            const int t = dispatch.entries[p] / top_k;
            reinterpret_cast<uint4*>(plane + static_cast<std::size_t>(p) * Terms::kXTermsRowBytes)[word] =
                reinterpret_cast<const uint4*>(token_terms + static_cast<std::size_t>(t) * Terms::kXTermsRowBytes)[word];
        }
    }
}

// The pass's wide entries' h (BF16 rows) as terms with their row scales: one warp per entry.
// When kInPlace is true, plane aliases h_rows and the warp holds all blocks in registers before writing.
template <int H, int I, int kHRowBytes, int kHTermsStride, bool kInPlace>
__global__ void __launch_bounds__(kEncodeWarps * 32)
    quantize_h_terms_kernel(MoeDispatch dispatch, const std::int32_t* __restrict__ tiles,
                            const std::int32_t* __restrict__ pass_tiles, int pass,
                            const std::uint8_t* __restrict__ h_rows,
                            std::uint8_t* __restrict__ plane, float* __restrict__ row_scale) {
    using Terms               = A4Terms<H, I>;
    constexpr int kBlocks     = I / 16;
    constexpr int kMaxPerLane = (kBlocks + 31) / 32;
    const int lane  = static_cast<int>(threadIdx.x) % 32;
    const int warp  = static_cast<int>(blockIdx.x) * kEncodeWarps + static_cast<int>(threadIdx.x) / 32;
    const int warps = static_cast<int>(gridDim.x) * kEncodeWarps;
    const int first_tile = pass_tiles[pass], tile_count = pass_tiles[pass + 1] - first_tile;
    for (int task = warp; task < tile_count * kTileColumns; task += warps) {
        const int tile = first_tile + task / kTileColumns, c = task % kTileColumns;
        const int job = tiles[2 * tile], column = tiles[2 * tile + 1];
        const int expert = dispatch.jobs[job];
        const int entry  = dispatch.offsets[expert] + column + c;
        if (entry >= dispatch.offsets[expert + 1]) { continue; } // warp-uniform
        const auto* source =
            reinterpret_cast<const uint4*>(h_rows + static_cast<std::size_t>(entry) * kHRowBytes);
        uint4 p0[kMaxPerLane], p1[kMaxPerLane];
        float amax = 0.0F;
#pragma unroll
        for (int t = 0; t < kMaxPerLane; ++t) {
            const int b = lane + 32 * t;
            if (b < kBlocks) {
                p0[t] = source[2 * b];
                p1[t] = source[2 * b + 1];
                const unsigned words[8] = {p0[t].x, p0[t].y, p0[t].z, p0[t].w,
                                           p1[t].x, p1[t].y, p1[t].z, p1[t].w};
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float a     = fabsf(canon::bf16_to_f32(static_cast<std::uint16_t>(words[w] & 0xFFFFU)));
                    const float b_val = fabsf(canon::bf16_to_f32(static_cast<std::uint16_t>(words[w] >> 16)));
                    amax              = a > amax || a != a ? a : amax;
                    amax              = b_val > amax || b_val != b_val ? b_val : amax;
                }
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFU, amax, offset);
            amax              = other > amax || other != other ? other : amax;
        }
        const float rs = residual_row_scale(amax);
        if constexpr (kInPlace) { __syncwarp(); }
        std::uint8_t* row = plane + static_cast<std::size_t>(entry) * kHTermsStride;
#pragma unroll
        for (int t = 0; t < kMaxPerLane; ++t) {
            const int b = lane + 32 * t;
            if (b < kBlocks) {
                TermBlock q;
                term_block_packed(p0[t], p1[t], rs, q);
                store_terms(row, b, Terms::kHCodeBytes, Terms::kHRowStride, q);
            }
        }
        if (lane == 0) { row_scale[entry] = rs; }
    }
}

template <int H, int I, int kHTermsStride>
Descriptors make_descriptors_terms(const std::uint8_t* x_terms_plane,
                                   const std::uint8_t* h_terms_plane, int entries) {
    using Terms     = A4Terms<H, I>;
    const auto rows = static_cast<std::uint64_t>(entries);
    auto* x = const_cast<std::uint8_t*>(x_terms_plane);
    auto* h = const_cast<std::uint8_t*>(h_terms_plane);
    Descriptors d{};
    const auto x_maps = [&](std::uint8_t* base, CUtensorMap& codes, CUtensorMap& scales) {
        codes  = detail::nvfp4_make_tma_2d(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, Terms::kXCodeBytes, rows,
                                           Terms::kXTermsRowBytes, Schedule::kCodeRowBytes, Schedule::kBlockTokens,
                                           CU_TENSOR_MAP_SWIZZLE_64B, "encode wide residual x codes TMA");
        scales = detail::nvfp4_make_tma_2d(base + Terms::kXCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                           Terms::kXScaleMapBytes, rows, Terms::kXTermsRowBytes, 16,
                                           Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide residual x scales TMA");
    };
    const auto h_maps = [&](std::uint8_t* base, CUtensorMap& codes, CUtensorMap& scales) {
        codes  = detail::nvfp4_make_tma_2d(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, Terms::kHCodeBytes, rows,
                                           kHTermsStride, Schedule::kCodeRowBytes, Schedule::kBlockTokens,
                                           CU_TENSOR_MAP_SWIZZLE_64B, "encode wide residual h codes TMA");
        scales = detail::nvfp4_make_tma_2d(base + Terms::kHCodeBytes, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                                           Terms::kHScaleMapBytes, rows, kHTermsStride, 16,
                                           Schedule::kBlockTokens, CU_TENSOR_MAP_SWIZZLE_NONE,
                                           "encode wide residual h scales TMA");
    };
    x_maps(x, d.x_codes, d.x_scales);
    x_maps(x + Terms::kXRowBytes, d.x2_codes, d.x2_scales);
    x_maps(x + 2 * Terms::kXRowBytes, d.x3_codes, d.x3_scales);
    h_maps(h, d.h_codes, d.h_scales);
    h_maps(h + Terms::kHRowStride, d.h2_codes, d.h2_scales);
    h_maps(h + 2 * Terms::kHRowStride, d.h3_codes, d.h3_scales);
    return d;
}

} // namespace

std::size_t experts_workspace_bytes(std::int32_t max_jobs, std::int32_t entries,
                                    std::int32_t columns, ExpertActivation activation,
                                    WideA16 wide_a16, const Geometry& geometry,
                                    ExpertBankKind bank) {
    return offsets(max_jobs, entries, columns, activation, wide_a16, geometry, bank).end;
}

ExpertsWorkspace carve_experts_workspace(void* base, std::int32_t max_jobs, std::int32_t entries,
                                         std::int32_t columns, ExpertActivation activation,
                                         WideA16 wide_a16, const Geometry& geometry,
                                         ExpertBankKind bank) {
    const Offsets o = offsets(max_jobs, entries, columns, activation, wide_a16, geometry, bank);
    auto* p         = static_cast<std::byte*>(base);
    ExpertsWorkspace w{};
    w.job_records = reinterpret_cast<const std::uint8_t**>(p + o.job_records);
    w.cpu_flags   = reinterpret_cast<std::int32_t*>(p + o.cpu_flags);
    w.cpu_call    = p + o.cpu_call;
    w.tiles       = reinterpret_cast<std::int32_t*>(p + o.tiles);
    w.pass_tiles  = reinterpret_cast<std::int32_t*>(p + o.pass_tiles);
    switch (bank) {
    case ExpertBankKind::kExl3:
        w.exl3_xh       = reinterpret_cast<std::uint16_t*>(p + o.exl3_xh);
        w.exl3_gu       = reinterpret_cast<std::uint16_t*>(p + o.exl3_gu);
        w.exl3_partials = columns <= kMaxColumns ? reinterpret_cast<float*>(p + o.exl3_partials) : nullptr;
        return w;
    case ExpertBankKind::kGgml:
    case ExpertBankKind::kFp8Block:
        w.x_acts      = reinterpret_cast<std::uint8_t*>(p + o.x_acts);
        w.x_acts_emax = reinterpret_cast<std::int32_t*>(p + o.x_acts_emax);
        w.x_limbs     = reinterpret_cast<std::uint8_t*>(p + o.x_limbs);
        w.h_rows      = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
        w.x_emax      = reinterpret_cast<std::int32_t*>(p + o.x_emax);
        w.h_emax      = reinterpret_cast<std::int32_t*>(p + o.h_emax);
        w.job_ctas    = reinterpret_cast<std::uint32_t*>(p + o.job_ctas);
        w.ggml_planes = o.has_ggml_planes ? reinterpret_cast<std::uint8_t*>(p + o.ggml_planes) : nullptr;
        return w;
    case ExpertBankKind::kNvfp4:
        break;
    }
    const bool a4_all = a4_residual_all_jobs(columns, activation, wide_a16, geometry);
    if (activation == ExpertActivation::kA16 && !a4_all) {
        w.x_acts      = reinterpret_cast<std::uint8_t*>(p + o.x_acts);
        w.x_acts_emax = reinterpret_cast<std::int32_t*>(p + o.x_acts_emax);
    }
    if (activation == ExpertActivation::kA16 && wide_a16 == WideA16::kA4Residual) {
        w.h_rows = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
        if (!a4_all) {
            w.h_emax   = reinterpret_cast<std::int32_t*>(p + o.h_emax);
            w.x_emax   = reinterpret_cast<std::int32_t*>(p + o.x_emax);
            w.x_limbs  = reinterpret_cast<std::uint8_t*>(p + o.x_limbs);
            w.job_ctas = reinterpret_cast<std::uint32_t*>(p + o.job_ctas);
        }
        w.x_terms_plane = reinterpret_cast<std::uint8_t*>(p + o.x_terms_plane);
        w.x_token_terms = reinterpret_cast<std::uint8_t*>(p + o.x_token_terms);
        w.x_row_scale   = reinterpret_cast<float*>(p + o.x_row_scale);
        w.h_terms_plane = reinterpret_cast<std::uint8_t*>(p + o.h_terms_plane);
        w.h_row_scale   = reinterpret_cast<float*>(p + o.h_row_scale);
    } else if (activation == ExpertActivation::kA16) {
        w.x_limbs  = reinterpret_cast<std::uint8_t*>(p + o.x_limbs);
        w.h_rows   = reinterpret_cast<std::uint8_t*>(p + o.h_rows);
        w.x_emax   = reinterpret_cast<std::int32_t*>(p + o.x_emax);
        w.h_emax   = reinterpret_cast<std::int32_t*>(p + o.h_emax);
        w.job_ctas = reinterpret_cast<std::uint32_t*>(p + o.job_ctas);
    } else {
        w.h_blocks = reinterpret_cast<canon::A4Block*>(p + o.h_blocks);
        w.x_plane  = reinterpret_cast<std::uint8_t*>(p + o.x_plane);
    }
    return w;
}

int persistent_ctas() {
    static const int ctas = [] {
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        return sms * Schedule::kMinBlocksPerSm;
    }();
    return ctas;
}

Call prepare(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source, std::int32_t top_k,
             std::int32_t max_jobs, std::int32_t pass_jobs, const ExpertsWorkspace& workspace, Tensor& outputs,
             cudaStream_t stream, const std::int32_t* cpu_flags, bool x_limbs_ready) {
    if (pass_jobs <= 0 || max_jobs <= 0) { throw std::invalid_argument("offloaded_sparse_moe wide: empty passes"); }
    const int entries = outputs.ne[1];
    const bool a4_all =
        a4_residual_all_jobs(static_cast<std::int32_t>(x.ne[1]), source.activation, source.wide_a16, source.geometry);
    Call call;
    call.dispatch    = dispatch;
    call.scales      = source.scales;
    call.job_records = workspace.job_records;
    call.tiles       = workspace.tiles;
    call.pass_tiles  = workspace.pass_tiles;
    call.h_plane     = reinterpret_cast<std::uint8_t*>(workspace.h_blocks);
    call.outputs     = static_cast<std::uint16_t*>(outputs.data);
    call.passes         = (max_jobs + pass_jobs - 1) / pass_jobs;
    call.entries        = entries;
    const int tile_cap  = max_tiles(max_jobs, entries);
    call.max_wide_tiles = a4_all ? tile_cap : std::max(1, std::min(tile_cap, entries / (kMaxColumns + 1)));
    plan_kernel<<<1, kPlanThreads, 0, stream>>>(dispatch, source.scales, cpu_flags, a4_all, max_jobs, pass_jobs,
                                                call.passes, workspace.tiles, workspace.pass_tiles);
    check_launch("plan");
    if (source.activation == ExpertActivation::kA16 && source.wide_a16 == WideA16::kA4Residual) {
        // W4A16 residual A4: every token's row scale, then each wide entry's x terms; h's terms
        // are formed per pass from the BF16 h the gate/up epilogue writes.
        call.a4_residual   = true;
        call.all_jobs      = a4_all;
        call.geometry      = source.geometry;
        call.h_rows        = workspace.h_rows;
        call.top_k         = top_k;
        call.x_row_scale   = workspace.x_row_scale;
        call.h_terms_plane = workspace.h_terms_plane;
        call.h_row_scale   = workspace.h_row_scale;
        Descriptors descriptors{};
        const int copy_ctas = std::min(persistent_ctas() * 2, call.max_wide_tiles);
        const auto prepare_terms = [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            x_token_terms_kernel<H, I><<<x.ne[1], H / 16, 0, stream>>>(
                static_cast<const std::uint16_t*>(x.data), workspace.pass_tiles, call.passes,
                workspace.x_row_scale, workspace.x_token_terms);
            check_launch("residual x");
            copy_x_terms_kernel<H, I><<<copy_ctas, kQuantizeThreads, 0, stream>>>(
                top_k, dispatch, workspace.tiles, workspace.pass_tiles, call.passes, workspace.x_token_terms,
                workspace.x_terms_plane);
            check_launch("copy residual x");
            if (a4_all) {
                descriptors = make_descriptors_terms<H, I, A4Terms<H, I>::kHInPlaceRowBytes>(
                    workspace.x_terms_plane, workspace.h_terms_plane, entries);
            } else {
                descriptors = make_descriptors_terms<H, I, A4Terms<H, I>::kHTermsRowBytes>(
                    workspace.x_terms_plane, workspace.h_terms_plane, entries);
            }
        };
        if (source.geometry.hidden == kGeometries[0].hidden &&
            source.geometry.intermediate == kGeometries[0].intermediate) {
            prepare_terms(Nvfp4Geometry<kGeometries[0].hidden, kGeometries[0].intermediate>{});
        } else if (source.geometry.hidden == kGeometries[1].hidden &&
                   source.geometry.intermediate == kGeometries[1].intermediate) {
            prepare_terms(Nvfp4Geometry<kGeometries[1].hidden, kGeometries[1].intermediate>{});
        } else if (source.geometry.hidden == kGeometries[2].hidden &&
                   source.geometry.intermediate == kGeometries[2].intermediate) {
            prepare_terms(Nvfp4Geometry<kGeometries[2].hidden, kGeometries[2].intermediate>{});
        } else {
            throw std::invalid_argument("offloaded_sparse_moe wide: unsupported record geometry");
        }
        host_descriptors() = descriptors;
        call.descriptors   = &host_descriptors();
        return call;
    }
    if (source.activation == ExpertActivation::kA16) {
        // W4A16: every token's x limbs once (a token feeds up to top_k experts); h is encoded per pass.
        call.a16            = true;
        call.geometry       = source.geometry;
        call.x_limbs        = workspace.x_limbs;
        call.h_rows         = workspace.h_rows;
        call.x_emax         = workspace.x_emax;
        call.h_emax         = workspace.h_emax;
        call.top_k          = top_k;
        if (!x_limbs_ready) {
            const auto encode_x = [&](auto geometry) {
                constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
                encode_x_kernel<H, I><<<x.ne[1], H / 16, 0, stream>>>(
                    static_cast<const std::uint16_t*>(x.data), workspace.pass_tiles, call.passes,
                    workspace.x_limbs, workspace.x_emax);
            };
            if (source.geometry.hidden == kGeometries[0].hidden &&
                source.geometry.intermediate == kGeometries[0].intermediate) {
                encode_x(Nvfp4Geometry<kGeometries[0].hidden, kGeometries[0].intermediate>{});
            } else if (source.geometry.hidden == kGeometries[1].hidden &&
                       source.geometry.intermediate == kGeometries[1].intermediate) {
                encode_x(Nvfp4Geometry<kGeometries[1].hidden, kGeometries[1].intermediate>{});
            } else if (source.geometry.hidden == kGeometries[2].hidden &&
                       source.geometry.intermediate == kGeometries[2].intermediate) {
                encode_x(Nvfp4Geometry<kGeometries[2].hidden, kGeometries[2].intermediate>{});
            } else {
                throw std::invalid_argument("offloaded_sparse_moe wide: unsupported record geometry");
            }
            check_launch("encode x");
        }
        return call;
    }
    const int quant_ctas = std::min(persistent_ctas() * 2, call.max_wide_tiles);
    quantize_kernel<<<quant_ctas, kQuantizeThreads, 0, stream>>>(
        static_cast<const std::uint16_t*>(x.data), top_k, dispatch, source.scales, workspace.tiles,
        workspace.pass_tiles, call.passes, workspace.x_plane);
    check_launch("quantize");
    const Descriptors descriptors = make_descriptors(workspace.x_plane, call.h_plane, entries);
    host_descriptors()            = descriptors;
    call.descriptors              = &host_descriptors();
    return call;
}

void run_pass(const Call& call, std::int32_t pass, cudaStream_t stream) {
    if (pass < 0 || pass >= call.passes) { throw std::out_of_range("offloaded_sparse_moe wide: pass out of range"); }
    const int encode_ctas = call.entries > 0
                                ? std::min(persistent_ctas(), (call.entries + kEncodeWarps - 1) / kEncodeWarps)
                                : persistent_ctas();
    if (call.a4_residual) {
        const auto run_residual = [&](auto geometry) {
            constexpr int H       = decltype(geometry)::kHidden;
            constexpr int I       = decltype(geometry)::kIntermediate;
            constexpr float limit = geometry_swiglu_limit<H, I>();
            if (call.all_jobs) {
                constexpr int kRow = A4Terms<H, I>::kHInPlaceRowBytes;
                launch<Matrix::GateUp, ScheduleResidual, H, I>(
                    call, pass,
                    GateUpEpilogueResidual<limit, kRow>{call.scales, call.dispatch.entries, call.x_row_scale,
                                                        call.h_rows, call.top_k},
                    stream);
                quantize_h_terms_kernel<H, I, kRow, kRow, true><<<encode_ctas, kEncodeWarps * 32, 0, stream>>>(
                    call.dispatch, call.tiles, call.pass_tiles, pass, call.h_rows, call.h_terms_plane,
                    call.h_row_scale);
            } else {
                constexpr int kRow    = A16Rows<H, I>::kHRowBytes;
                constexpr int kStride = A4Terms<H, I>::kHTermsRowBytes;
                launch<Matrix::GateUp, ScheduleResidual, H, I>(
                    call, pass,
                    GateUpEpilogueResidual<limit, kRow>{call.scales, call.dispatch.entries, call.x_row_scale,
                                                        call.h_rows, call.top_k},
                    stream);
                quantize_h_terms_kernel<H, I, kRow, kStride, false>
                    <<<encode_ctas, kEncodeWarps * 32, 0, stream>>>(call.dispatch, call.tiles, call.pass_tiles,
                                                                    pass, call.h_rows, call.h_terms_plane,
                                                                    call.h_row_scale);
            }
            check_launch("quantize residual h");
            launch<Matrix::Down, ScheduleResidual, H, I>(
                call, pass,
                DownEpilogueResidual<H>{call.scales, call.dispatch.entries, call.h_row_scale, call.outputs}, stream);
        };
        if (call.geometry.hidden == kGeometries[0].hidden &&
            call.geometry.intermediate == kGeometries[0].intermediate) {
            run_residual(Nvfp4Geometry<kGeometries[0].hidden, kGeometries[0].intermediate>{});
        } else if (call.geometry.hidden == kGeometries[1].hidden &&
                   call.geometry.intermediate == kGeometries[1].intermediate) {
            run_residual(Nvfp4Geometry<kGeometries[1].hidden, kGeometries[1].intermediate>{});
        } else if (call.geometry.hidden == kGeometries[2].hidden &&
                   call.geometry.intermediate == kGeometries[2].intermediate) {
            run_residual(Nvfp4Geometry<kGeometries[2].hidden, kGeometries[2].intermediate>{});
        } else {
            throw std::invalid_argument("offloaded_sparse_moe wide: unsupported record geometry");
        }
        return;
    }
    if (call.a16) {
        const auto run_one = [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            constexpr float limit = geometry_swiglu_limit<H, I>();
            launch_a16<Matrix::GateUp, H, I>(
                call, pass,
                GateUpEpilogueA16<limit, A16Rows<H, I>::kHRowBytes>{
                    call.scales, call.dispatch.entries, call.x_emax, call.h_rows, call.top_k},
                stream);
            encode_h_kernel<H, I><<<encode_ctas, kEncodeWarps * 32, 0, stream>>>(
                call.dispatch, call.tiles, call.pass_tiles, pass, call.h_rows, call.h_emax);
            check_launch("encode h");
            launch_a16<Matrix::Down, H, I>(
                call, pass,
                DownEpilogueA16<H>{call.scales, call.dispatch.entries, call.h_emax, call.outputs},
                stream);
        };
        if (call.geometry.hidden == kGeometries[0].hidden &&
            call.geometry.intermediate == kGeometries[0].intermediate) {
            run_one(Nvfp4Geometry<kGeometries[0].hidden, kGeometries[0].intermediate>{});
        } else if (call.geometry.hidden == kGeometries[1].hidden &&
                   call.geometry.intermediate == kGeometries[1].intermediate) {
            run_one(Nvfp4Geometry<kGeometries[1].hidden, kGeometries[1].intermediate>{});
        } else if (call.geometry.hidden == kGeometries[2].hidden &&
                   call.geometry.intermediate == kGeometries[2].intermediate) {
            run_one(Nvfp4Geometry<kGeometries[2].hidden, kGeometries[2].intermediate>{});
        } else {
            throw std::invalid_argument("offloaded_sparse_moe wide: unsupported record geometry");
        }
        return;
    }
    launch<Matrix::GateUp>(call, pass, GateUpEpilogue{call.scales, call.h_plane}, stream);
    launch<Matrix::Down>(call, pass, DownEpilogue{call.scales, call.dispatch.entries, call.outputs}, stream);
}

} // namespace infernix::ops::offloaded_moe::wide
