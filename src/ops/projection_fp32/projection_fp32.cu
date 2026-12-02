#include "infernix/ops/projection_fp32.h"
#include "ops/projection_fp32/projection_fp32_route.h"
#include "ops/projection_fp32/projection_fp32_mma.h"
#include "ops/common/memory.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <limits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads     = 256;
constexpr int kWarps       = kThreads / 32;
constexpr int kRowsPerWarp = 4;
constexpr int kRowsPerCta  = kWarps * kRowsPerWarp;
constexpr int kColumns     = 8; // columns staged per CTA
constexpr int kMaxSegments = 4;
constexpr int kMaxK        = 3072;
constexpr int kExtendedK     = 4096; // one head dimension past kMaxK (a 4,096-deep router or head)
constexpr int kMaxLaneChunks = kMaxK / 8 / 32; // 8-element chunks one lane reads per row
constexpr int kMaxLaneChunksExt = kExtendedK / 8 / 32;

struct Segments {
    const bf16* data[kMaxSegments];
    int begin[kMaxSegments + 1]; // first output row of each segment, then the total
    int count;
};

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("projection_fp32: ") + message); }
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

// The total row count. Segment fields are read at compile-time indices only: a runtime index into
// the kernel parameter would copy it to local memory and put a local load before the weight loads.
__device__ __forceinline__ int total_rows(const Segments& segments) {
    int rows = segments.begin[1];
#pragma unroll
    for (int s = 2; s <= kMaxSegments; ++s) {
        if (s == segments.count) { rows = segments.begin[s]; }
    }
    return rows;
}

// acc = fma(w[i], x[i], acc) for the eight BF16 elements in order. The mixed-precision FMA takes
// each BF16 operand exactly as its FP32 widening, so it rounds as fmaf on widened values does, and it
// reads either half of a register (FHFMA.BF16 on sm_120a), which leaves no conversion instructions.
__device__ __forceinline__ void fma8_bf16(const uint4& w, const uint4& x, float& acc) {
    const auto* wv = reinterpret_cast<const unsigned short*>(&w);
    const auto* xv = reinterpret_cast<const unsigned short*>(&x);
#pragma unroll
    for (int i = 0; i < 8; ++i) { asm("fma.rn.f32.bf16 %0, %1, %2, %0;" : "+f"(acc) : "h"(wv[i]), "h"(xv[i])); }
}

// Issues lane `lane`'s chunk loads of `row` (chunks lane, lane + 32, ...) into `loaded`.
template <int MaxChunks>
__device__ __forceinline__ void load_row(const Segments& segments, int row, int k, int chunks,
                                         int lane, uint4 (&loaded)[MaxChunks]) {
    const bf16* data = segments.data[0];
    int begin        = 0;
#pragma unroll
    for (int s = 1; s < kMaxSegments; ++s) {
        if (s < segments.count && row >= segments.begin[s]) {
            data  = segments.data[s];
            begin = segments.begin[s];
        }
    }
    const auto* w = reinterpret_cast<const uint4*>(data + static_cast<std::size_t>(row - begin) * k);
#pragma unroll
    for (int i = 0; i < MaxChunks; ++i) {
        const int chunk = lane + 32 * i;
        if (chunk < chunks) { loaded[i] = w[chunk]; }
    }
}

// Warp w of a CTA owns rows first + w, first + w + Warps, ...; lane l accumulates the 8-element
// chunks l, l + 32, ... in order and the warp reduces by a fixed butterfly, so an output's bits
// depend only on K. A lane issues all of a row's chunk loads before its FMAs, and the first row's
// loads before x is staged, so the weights' DRAM trip overlaps the staging instead of following
// it. Decode-width calls give each warp one row (Threads = 128, RowsPerWarp = 1: 129 CTAs for a
// 513-row router instead of 17), so a router's latency is one DRAM round trip instead of ~40; wide
// calls keep four rows per warp, which stages x in fewer CTAs. Both mappings produce the same bits.
template <int Threads, int RowsPerWarp, int MaxChunks = kMaxLaneChunks>
__global__ void __launch_bounds__(Threads)
    projection_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments,
                      float* __restrict__ out) {
    constexpr int Warps = Threads / 32;
    // 16-byte x chunks of the CTA's columns, as one unrolled batch of at most this many per thread.
    constexpr int kStagePerThread = (kColumns * MaxChunks * 32 + Threads - 1) / Threads;
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(kColumns, columns - first_column);
    const int chunks       = k / 8;
    const int rows         = total_rows(segments);
    const int lane         = threadIdx.x % 32;
    const int first_row    = blockIdx.x * (Warps * RowsPerWarp) + threadIdx.x / 32;
    uint4 loaded[MaxChunks];
    if (first_row < rows) { load_row(segments, first_row, k, chunks, lane, loaded); }
    // Launched as a programmatic dependent: the weights are immutable, so their loads precede the wait.
    pdl::enter();
    // The CTA's columns of x are contiguous, so chunk i of the staging is chunk i of x from there.
    const auto* xs = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first_column) * k);
#pragma unroll
    for (int u = 0; u < kStagePerThread; ++u) {
        const int i = static_cast<int>(threadIdx.x) + u * Threads;
        if (i < count * chunks) {
            const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(staged + i));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(xs + i) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    for (int r = 0; r < RowsPerWarp; ++r) {
        const int row = first_row + r * Warps;
        if (row >= rows) { return; }
        if (r > 0) { load_row(segments, row, k, chunks, lane, loaded); }
        float sums[kColumns] = {};
#pragma unroll
        for (int i = 0; i < MaxChunks; ++i) {
            const int chunk = lane + 32 * i;
            if (chunk >= chunks) { break; }
            const uint4 packed = loaded[i];
#pragma unroll
            for (int column = 0; column < kColumns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    fma8_bf16(packed, xp, sums[column]);
                }
            }
        }
        for (int column = 0; column < kColumns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && column < count) {
                out[static_cast<std::size_t>(first_column + column) * rows + row] = v;
            }
        }
    }
}

// Wide calls (prefill chunks and verification rounds of 21 or more columns). The narrow mapping
// re-reads a CTA's weight rows for every eight columns. Here a CTA owns an output tile and walks K in
// slices of 256 elements, which is exactly one 8-element chunk per lane: in slice s lane l handles
// chunk 32 s + l, the narrow kernels' l-th lane partial in the same order. Each slice's weight rows
// and x columns are staged with cp.async (three stages, one barrier per slice); a warp owns a
// TileRows x TileColumns sub-tile and multiplies BF16 operands without widening them (fma8_bf16).
// After the last slice each warp reduces its partials by the same butterfly, so the bits equal the
// narrow kernels' (an output's summation still depends only on K). The tile shapes and the
// wide-call boundary they won by are measured in the design record (qwen3_8-flash-next-design.md
// §8.4); the earlier 4 x 8 tile with widened operands is in RESEARCH_NOTES.md, "Router projection
// wide tiles".
template <int TileRows, int TileColumns, int RowWarps, int ColumnWarps, int Stages, int MinBlocks>
struct WideShape {
    static constexpr int kTileRows    = TileRows; // per warp
    static constexpr int kTileColumns = TileColumns;
    static constexpr int kRowWarps    = RowWarps;
    static constexpr int kStages      = Stages;
    static constexpr int kMinBlocks   = MinBlocks;
    static constexpr int kRows        = TileRows * RowWarps; // output rows per CTA
    static constexpr int kColumns     = TileColumns * ColumnWarps;
    static constexpr int kThreads     = RowWarps * ColumnWarps * 32;
    static constexpr int kStageWords  = (kRows + kColumns) * 32; // 16-byte words per stage
    static constexpr int kSharedBytes = Stages * kStageWords * 16;
    static_assert(Stages >= 2 && (TileRows * TileColumns) % 32 == 0);
    static_assert((kRows * 32) % kThreads == 0 && (kColumns * 32) % kThreads == 0);
};
// 16 x 16 tiles, two CTAs per SM, up to 512 columns; 32 x 32 tiles, one CTA per SM, beyond
// (measured; see the note above).
using WideSmall = WideShape<4, 8, 4, 2, 3, 2>;
using WideLarge = WideShape<4, 16, 8, 2, 3, 1>;
constexpr int kSliceChunks         = 32; // chunks per K slice: one per lane
// Narrower calls keep the narrow mappings (same bits). In a round's graph the row mapping loads a
// row's whole K before its dependency wait, which the wide kernel's two staged slices do not match,
// so the boundary sits where the wide kernel starts to win (the measured crossover is in the design
// record, qwen3_8-flash-next-design.md §8.4).
constexpr int kWideMinColumns      = 21;
constexpr int kWideLargeMinColumns = 513;
// Calls up to this many columns give each warp one row (one CTA per four rows and eight columns),
// which the verification-round widths measured fastest (qwen3_8-flash-next-design.md §8.4). Same
// bits as the other mapping.
constexpr int kRowMappingMaxColumns = 32;

// The address of chunk `chunk` (8 elements) of output row `row`.
__device__ __forceinline__ const uint4* row_chunk(const Segments& segments, int row, int k, int chunk) {
    const bf16* data = segments.data[0];
    int begin        = 0;
#pragma unroll
    for (int s = 1; s < kMaxSegments; ++s) {
        if (s < segments.count && row >= segments.begin[s]) {
            data  = segments.data[s];
            begin = segments.begin[s];
        }
    }
    return reinterpret_cast<const uint4*>(data + static_cast<std::size_t>(row - begin) * k) + chunk;
}

__device__ __forceinline__ void widen8(const uint4& packed, float (&out)[8]) {
    const auto* v = reinterpret_cast<const bf16*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = __bfloat162float(v[i]); }
}

// 16 bytes from `src` to shared `dst`, or zeros when `valid` is false (src is then not read).
__device__ __forceinline__ void stage16(uint4* dst, const void* src, bool valid) {
    const auto d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template <class Shape>
__global__ void __launch_bounds__(Shape::kThreads, Shape::kMinBlocks)
    projection_wide_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments, float* __restrict__ out) {
    constexpr int kTileRows = Shape::kTileRows, kTileColumns = Shape::kTileColumns, kStages = Shape::kStages;
    constexpr int kStageWords = Shape::kStageWords, kThreads = Shape::kThreads, kCtaRows = Shape::kRows;
    extern __shared__ uint4 stage[]; // [kStages][rows then columns][kSliceChunks]
    const int chunks       = k / 8;
    const int slices       = (chunks + kSliceChunks - 1) / kSliceChunks;
    const int rows         = total_rows(segments);
    const int first_row    = static_cast<int>(blockIdx.x) * kCtaRows;
    const int first_column = static_cast<int>(blockIdx.y) * Shape::kColumns;
    // Slice `slice`'s weight rows, then its x columns, into stage slice % kStages.
    const auto issue_rows = [&](int slice) {
        uint4* base = stage + (slice % kStages) * kStageWords;
#pragma unroll
        for (int u = 0; u < kCtaRows * kSliceChunks / kThreads; ++u) {
            const int i      = static_cast<int>(threadIdx.x) + u * kThreads;
            const int row    = first_row + i / kSliceChunks;
            const int chunk  = slice * kSliceChunks + i % kSliceChunks;
            const bool valid = row < rows && chunk < chunks;
            stage16(base + i, valid ? static_cast<const void*>(row_chunk(segments, row, k, chunk)) : x, valid);
        }
    };
    const auto issue_columns = [&](int slice) {
        uint4* base = stage + (slice % kStages) * kStageWords + kCtaRows * kSliceChunks;
#pragma unroll
        for (int u = 0; u < Shape::kColumns * kSliceChunks / kThreads; ++u) {
            const int i      = static_cast<int>(threadIdx.x) + u * kThreads;
            const int column = first_column + i / kSliceChunks;
            const int chunk  = slice * kSliceChunks + i % kSliceChunks;
            const bool valid = column < columns && chunk < chunks;
            stage16(base + i, valid ? static_cast<const void*>(x + static_cast<std::size_t>(column) * k + 8 * chunk) : x,
                    valid);
        }
    };
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    const int r0 = (warp % Shape::kRowWarps) * kTileRows;
    const int c0 = (warp / Shape::kRowWarps) * kTileColumns;
    float sums[kTileRows][kTileColumns] = {};
    // Launched as a programmatic dependent: the weights are immutable, so the first stages' weight
    // loads precede the wait. They join the first commit group, which slice 0 waits for.
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < slices) { issue_rows(s); }
    }
    pdl::enter();
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < slices) { issue_columns(s); }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    const bool active = first_row + r0 < rows; // warp-uniform: a warp with no row skips the FMAs
    for (int s = 0; s < slices; ++s) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2) : "memory");
        // Every warp has finished slice s - 1, whose buffer the issue below overwrites.
        __syncthreads();
        if (s + kStages - 1 < slices) {
            issue_rows(s + kStages - 1);
            issue_columns(s + kStages - 1);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        if (active && s * kSliceChunks + lane < chunks) { // the narrow kernels' loop ends at the last chunk too
            const uint4* base = stage + (s % kStages) * kStageWords;
            uint4 w[kTileRows];
#pragma unroll
            for (int r = 0; r < kTileRows; ++r) { w[r] = base[(r0 + r) * kSliceChunks + lane]; }
#pragma unroll
            for (int c = 0; c < kTileColumns; ++c) {
                const uint4 xc = base[(kCtaRows + c0 + c) * kSliceChunks + lane];
#pragma unroll
                for (int r = 0; r < kTileRows; ++r) { fma8_bf16(w[r], xc, sums[r][c]); }
            }
        }
    }
    // The butterfly as a reduce-scatter: at each offset a lane keeps the half of its outputs whose
    // half matches its lane bit and adds its partner's copy of them, so lane l ends with outputs
    // l * n .. l * n + n - 1 (n = outputs per lane / 32) in row-major order of the warp's sub-tile.
    // Every output still takes the xor 16..1 tree, own value first.
    constexpr int kOutputs = kTileRows * kTileColumns;
    float v[kOutputs];
#pragma unroll
    for (int r = 0; r < kTileRows; ++r) {
#pragma unroll
        for (int c = 0; c < kTileColumns; ++c) { v[r * kTileColumns + c] = sums[r][c]; }
    }
#pragma unroll
    for (int offset = 16, half = kOutputs / 2; offset > 0; offset >>= 1, half >>= 1) {
        const bool upper = (lane & offset) != 0;
#pragma unroll
        for (int j = 0; j < half; ++j) {
            const float keep = upper ? v[j + half] : v[j];
            const float send = upper ? v[j] : v[j + half];
            v[j]             = keep + __shfl_xor_sync(0xFFFFFFFFU, send, offset);
        }
    }
    constexpr int kPerLane = kOutputs / 32;
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
        const int o = lane * kPerLane + j;
        const int row = first_row + r0 + o / kTileColumns, column = first_column + c0 + o % kTileColumns;
        if (row < rows && column < columns) { out[static_cast<std::size_t>(column) * rows + row] = v[j]; }
    }
}

// The extended-K row-mapping kernels stage kColumns columns of up to kExtendedK BF16 values: 64 KiB,
// past the default dynamic shared memory limit (kMaxK's 48 KiB is exactly at it).
template <int Threads, int RowsPerWarp>
void configure_extended_staging() {
    static const bool configured = [] {
        return cudaFuncSetAttribute(projection_kernel<Threads, RowsPerWarp, kMaxLaneChunksExt>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kColumns * kExtendedK * static_cast<int>(sizeof(bf16))) == cudaSuccess;
    }();
    require(configured, "the extended projection kernel's shared memory could not be configured");
}

template <class Shape>
void launch_wide(const bf16* x, int k, int rows, int columns, const Segments& segments, float* out,
                 cudaStream_t stream) {
    static const bool configured = [] {
        return cudaFuncSetAttribute(projection_wide_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    Shape::kSharedBytes) == cudaSuccess;
    }();
    require(configured, "the wide kernel's shared memory could not be configured");
    CUDA_CHECK(pdl::launch_consumer({dim3((rows + Shape::kRows - 1) / Shape::kRows,
                                          (columns + Shape::kColumns - 1) / Shape::kColumns),
                                     dim3(Shape::kThreads), Shape::kSharedBytes, stream},
                                    projection_wide_kernel<Shape>, x, k, columns, segments, out));
}

// Small-N decode BF16 projections (MoE routers, rows < kTallMinRows, columns <= 8). One warp per
// CTA (513 CTAs for a 513-row router, 256 for a 256-row router — filling all 188 SMs) preloads
// every weight chunk before pdl::enter(), reads x (<= 40 KiB, fits in SM120's 128 KiB L1) directly
// with zero shared memory or barriers, and accumulates in the exact same lane order with fma8_bf16
// (bitwise identical to projection_kernel).
template <int MaxCols, int MaxChunks>
__global__ void __launch_bounds__(32)
    projection_direct_kernel(const bf16* __restrict__ x, int k, int columns, Segments segments,
                             float* __restrict__ out) {
    const int lane   = static_cast<int>(threadIdx.x);
    const int row    = static_cast<int>(blockIdx.x);
    const int chunks = k >> 3;
    const int rows   = total_rows(segments);
    uint4 loaded[MaxChunks];
    if (row < rows) { load_row(segments, row, k, chunks, lane, loaded); }
    pdl::enter();
    if (row >= rows) { return; }
    const auto* x_u4    = reinterpret_cast<const uint4*>(x);
    float sums[MaxCols] = {};
#pragma unroll
    for (int i = 0; i < MaxChunks; ++i) {
        const int chunk = lane + 32 * i;
        if (chunk >= chunks) { break; }
        const uint4 w = loaded[i];
#pragma unroll
        for (int col = 0; col < MaxCols; ++col) {
            if (col < columns) {
                const uint4 xv = __ldg(x_u4 + static_cast<std::size_t>(col) * chunks + chunk);
                fma8_bf16(w, xv, sums[col]);
            }
        }
    }
#pragma unroll
    for (int col = 0; col < MaxCols; ++col) {
        if (col < columns) {
            float v = sums[col];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFFU, v, offset);
            }
            if (lane == 0) { out[static_cast<std::size_t>(col) * rows + row] = v; }
        }
    }
}

template <int MaxChunks>
void launch_direct_chunks(const bf16* x, int k, int rows, int columns, const Segments& segments,
                          float* out, cudaStream_t stream) {
    const auto launch = [&]<int MaxCols>() {
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(rows)), dim3(32), 0, stream},
                                        projection_direct_kernel<MaxCols, MaxChunks>, x, k, columns,
                                        segments, out));
    };
    if (columns == 1) {
        launch.template operator()<1>();
    } else if (columns <= 4) {
        launch.template operator()<4>();
    } else {
        launch.template operator()<8>();
    }
}

void launch_direct(const bf16* x, int k, int rows, int columns, const Segments& segments,
                   float* out, cudaStream_t stream) {
    if (k <= 2560) {
        launch_direct_chunks<10>(x, k, rows, columns, segments, out, stream);
    } else if (k <= kMaxK) {
        launch_direct_chunks<kMaxLaneChunks>(x, k, rows, columns, segments, out, stream);
    } else {
        launch_direct_chunks<kMaxLaneChunksExt>(x, k, rows, columns, segments, out, stream);
    }
}

// The q8_g32_fp16 form: row r's codes start at r * padded_k, its FP16 scales at r * padded_k / 32.
// Lane l reads the same 8-element chunks as the BF16 form, decodes each weight exactly and
// accumulates in the same order.
__global__ void projection_q8_kernel(const bf16* __restrict__ x, int k, int padded_k, int columns, int rows,
                                     const std::int8_t* __restrict__ codes, const __half* __restrict__ scales,
                                     float* __restrict__ out) {
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(kColumns, columns - first_column);
    const int chunks       = k / 8;
    for (int i = threadIdx.x; i < count * chunks; i += blockDim.x) {
        const int column = i / chunks, chunk = i % chunks;
        staged[column * chunks + chunk] =
            reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first_column + column) * k)[chunk];
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = blockIdx.x * kRowsPerCta + r * kWarps + threadIdx.x / 32;
        if (row >= rows) { return; }
        const auto* w      = reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * padded_k);
        const __half* srow = scales + static_cast<std::size_t>(row) * (padded_k / 32);
        float sums[kColumns] = {};
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            // Read once per call (a full-vocabulary head is 636 MB): it leaves L2 first.
            const uint2 packed = ld_nc_na_evict_first(w + chunk);
            const float scale  = __half2float(srow[chunk / 4]);
            const auto* wv     = reinterpret_cast<const std::int8_t*>(&packed);
            float wf[8];
            for (int i = 0; i < 8; ++i) { wf[i] = static_cast<float>(wv[i]) * scale; }
            for (int column = 0; column < kColumns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
                    for (int i = 0; i < 8; ++i) { sums[column] = fmaf(wf[i], __bfloat162float(xv[i]), sums[column]); }
                }
            }
        }
        for (int column = 0; column < kColumns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && column < count) {
                out[static_cast<std::size_t>(first_column + column) * rows + row] = v;
            }
        }
    }
}

// The q4_g64_fp16 form: row r's two's-complement nibbles start at r * padded_k / 2 (low nibble
// first), its FP16 scales at r * padded_k / 64. Same chunks and order as the other forms.
__global__ void projection_q4_kernel(const bf16* __restrict__ x, int k, int padded_k, int columns, int rows,
                                     const std::uint8_t* __restrict__ codes, const __half* __restrict__ scales,
                                     float* __restrict__ out) {
    extern __shared__ uint4 staged[];
    const int first_column = blockIdx.y * kColumns;
    const int count        = min(kColumns, columns - first_column);
    const int chunks       = k / 8;
    for (int i = threadIdx.x; i < count * chunks; i += blockDim.x) {
        const int column = i / chunks, chunk = i % chunks;
        staged[column * chunks + chunk] =
            reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(first_column + column) * k)[chunk];
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int row = blockIdx.x * kRowsPerCta + r * kWarps + threadIdx.x / 32;
        if (row >= rows) { return; }
        const auto* w      = reinterpret_cast<const std::uint32_t*>(codes + static_cast<std::size_t>(row) * (padded_k / 2));
        const __half* srow = scales + static_cast<std::size_t>(row) * (padded_k / 64);
        float sums[kColumns] = {};
        for (int chunk = lane; chunk < chunks; chunk += 32) {
            const std::uint32_t packed = w[chunk];
            const float scale          = __half2float(srow[chunk / 8]);
            float wf[8];
            for (int i = 0; i < 8; ++i) {
                const int u = static_cast<int>((packed >> (4 * i)) & 0xFU);
                wf[i]       = static_cast<float>(u >= 8 ? u - 16 : u) * scale;
            }
            for (int column = 0; column < kColumns; ++column) {
                if (column < count) {
                    const uint4 xp = staged[column * chunks + chunk];
                    const bf16* xv = reinterpret_cast<const bf16*>(&xp);
                    for (int i = 0; i < 8; ++i) { sums[column] = fmaf(wf[i], __bfloat162float(xv[i]), sums[column]); }
                }
            }
        }
        for (int column = 0; column < kColumns; ++column) {
            float v = sums[column];
            for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
            if (lane == 0 && column < count) {
                out[static_cast<std::size_t>(first_column + column) * rows + row] = v;
            }
        }
    }
}

// Tall projections (vocabulary heads, ~250K rows) at verification widths. The narrow mapping stages
// eight columns per CTA, so 9..16 columns read every weight twice, and it gives each warp one row at a
// time, so each staged x chunk is widened again for every row: the BF16 head [248320, 2560] ran far
// over its DRAM floor there (the measured ms are in the design record, qwen3_8-flash-next-design.md
// §8.4). Here a CTA stages all of a
// pass's columns once, each warp preloads all of its two rows' chunks before the first FMA, and each x
// chunk is widened once for both rows. Lane l still accumulates chunks l, l + 32, ... in order per
// (row, column) and the warp reduces by the same butterfly, so the bits equal the narrow kernels' at
// every width. A pass holds up to 16 columns, or 17..19 in one pass of a wider body; wider calls run
// balanced passes, each reading the weights once, where the narrow mapping read them once per eight
// columns (the per-width measurements are in the design record; the persistent variant they rejected
// is in RESEARCH_NOTES.md, "LM-head tall mapping").
constexpr int kTallThreads     = 256;
constexpr int kTallWarps       = kTallThreads / 32;
constexpr int kTallRowsPerWarp = 2;
constexpr int kTallMaxColumns  = 16; // per pass of the common body
// 17..19 columns take a 19-column body in one pass (19 x 2560 BF16 columns fill a CTA's 99 KB);
// its larger unrolled body costs ~5 % per call at 16 columns or fewer, so they keep the 16-column one.
constexpr int kTallWideColumns = 19;
constexpr int kTallMaxShared   = 101376;
constexpr int kTallMinRows     = 32768;
// The BF16 heads keep the tall mapping for 8..16 columns (tensor-core heads take 1..16).
constexpr int kTallMaxColumnsBf16 = 16;
// From these widths the tall mapping is faster; the measured crossovers are in the design record
// (qwen3_8-flash-next-design.md §8.4).
constexpr int kTallMinColumnsBf16 = 8;
constexpr int kTallMinColumnsQ8   = 9;

struct TallBf16 {
    Segments segments;
    int k;
    using Chunk = uint4;
    __device__ Chunk load(int row, int chunk) const { return *row_chunk(segments, row, k, chunk); }
    __device__ static void decode(const Chunk& c, float (&w)[8]) { widen8(c, w); }
};

struct TallQ8 {
    const std::int8_t* codes;
    const __half* scales;
    int padded_k;
    struct Chunk {
        uint2 code;
        float scale;
    };
    __device__ Chunk load(int row, int chunk) const {
        return {reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * padded_k)[chunk],
                __half2float(scales[static_cast<std::size_t>(row) * (padded_k / 32) + chunk / 4])};
    }
    __device__ static void decode(const Chunk& c, float (&w)[8]) {
        const auto* v = reinterpret_cast<const std::int8_t*>(&c.code);
#pragma unroll
        for (int i = 0; i < 8; ++i) { w[i] = static_cast<float>(v[i]) * c.scale; }
    }
};

template <class Codec, int MaxColumns, int MaxChunks = kMaxLaneChunks>
__global__ void __launch_bounds__(kTallThreads, 1)
    projection_tall_kernel(const bf16* __restrict__ x, int k, int columns, int rows, Codec codec,
                           float* __restrict__ out) {
    extern __shared__ uint4 staged[]; // [columns][chunks]
    const int chunks    = k / 8;
    const int lane      = static_cast<int>(threadIdx.x) % 32;
    const int first_row = (static_cast<int>(blockIdx.x) * kTallWarps + static_cast<int>(threadIdx.x) / 32) *
                          kTallRowsPerWarp;
    // 1. Every chunk of both rows, before x is staged.
    typename Codec::Chunk w[kTallRowsPerWarp][MaxChunks];
#pragma unroll
    for (int r = 0; r < kTallRowsPerWarp; ++r) {
        const int row = min(first_row + r, rows - 1);
#pragma unroll
        for (int i = 0; i < MaxChunks; ++i) {
            const int chunk = lane + 32 * i;
            if (chunk < chunks) { w[r][i] = codec.load(row, chunk); }
        }
    }
    for (int i = static_cast<int>(threadIdx.x); i < columns * chunks; i += kTallThreads) {
        const auto dst = static_cast<unsigned>(__cvta_generic_to_shared(staged + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(reinterpret_cast<const uint4*>(x) + i)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    // 2. Per chunk in lane order: widen both rows' weights, then each column's x once.
    float sums[kTallRowsPerWarp][MaxColumns] = {};
#pragma unroll
    for (int i = 0; i < MaxChunks; ++i) {
        const int chunk = lane + 32 * i;
        if (chunk >= chunks) { break; }
        float wf[kTallRowsPerWarp][8];
#pragma unroll
        for (int r = 0; r < kTallRowsPerWarp; ++r) { Codec::decode(w[r][i], wf[r]); }
#pragma unroll
        for (int column = 0; column < MaxColumns; ++column) {
            if (column < columns) {
                float xf[8];
                widen8(staged[column * chunks + chunk], xf);
#pragma unroll
                for (int r = 0; r < kTallRowsPerWarp; ++r) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sums[r][column] = fmaf(wf[r][j], xf[j], sums[r][column]); }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kTallRowsPerWarp; ++r) {
        const int row = first_row + r;
#pragma unroll
        for (int column = 0; column < MaxColumns; ++column) {
            if (column < columns) {
                float v = sums[r][column];
                for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFU, v, offset); }
                if (lane == 0 && row < rows) { out[static_cast<std::size_t>(column) * rows + row] = v; }
            }
        }
    }
}

template <class Codec, int MaxColumns, int MaxChunks = kMaxLaneChunks>
void launch_tall_pass(const bf16* x, int k, int columns, int rows, const Codec& codec, float* out,
                      cudaStream_t stream) {
    static const bool configured = [] {
        return cudaFuncSetAttribute(projection_tall_kernel<Codec, MaxColumns, MaxChunks>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kTallMaxShared) == cudaSuccess;
    }();
    require(configured, "the tall kernel's shared memory could not be configured");
    const int rows_per_cta   = kTallWarps * kTallRowsPerWarp;
    const std::size_t staged = static_cast<std::size_t>(columns) * k * sizeof(bf16);
    require(staged <= static_cast<std::size_t>(kTallMaxShared), "the tall pass's columns exceed shared memory");
    projection_tall_kernel<Codec, MaxColumns, MaxChunks>
        <<<(rows + rows_per_cta - 1) / rows_per_cta, kTallThreads, staged, stream>>>(
            x, k, columns, rows, codec, out);
}

// 17..19 columns in one pass of the 19-column body when they fit; otherwise passes of at most 16
// columns, balanced, each reading the weights once.
template <class Codec, int MaxChunks = kMaxLaneChunks>
void launch_tall(const Tensor& x, int k, int columns, int rows, const Codec& codec, Tensor& out,
                 cudaStream_t stream) {
    const auto* xs = static_cast<const bf16*>(x.data);
    auto* os       = static_cast<float*>(out.data);
    if (columns > kTallMaxColumns && columns <= kTallWideColumns &&
        static_cast<std::size_t>(columns) * k * sizeof(bf16) <= static_cast<std::size_t>(kTallMaxShared)) {
        return launch_tall_pass<Codec, kTallWideColumns, MaxChunks>(xs, k, columns, rows, codec, os,
                                                                    stream);
    }
    const int capacity = std::min(kTallMaxColumns, kTallMaxShared / (k * static_cast<int>(sizeof(bf16))));
    const int passes   = (columns + capacity - 1) / capacity;
    const int per_pass = (columns + passes - 1) / passes;
    for (int c0 = 0; c0 < columns; c0 += per_pass) {
        launch_tall_pass<Codec, kTallMaxColumns, MaxChunks>(
            xs + static_cast<std::size_t>(c0) * k, k, std::min(per_pass, columns - c0), rows, codec,
            os + static_cast<std::size_t>(c0) * rows, stream);
    }
}

// BF16 vocabulary heads at 1..16 columns: the tensor-core mapping, one route for every width, at the
// DRAM floor (qwen3_8-flash-next-design.md §8.4 holds the measured floor).
bool mma_route(int rows, int columns, bool supported, detail::ProjectionRoute route) {
    if (route == detail::ProjectionRoute::Mma) {
        require(supported, "the tensor-core mapping does not serve this problem");
        return true;
    }
    return route == detail::ProjectionRoute::Automatic && supported && rows >= kTallMinRows &&
           columns <= detail::kProjectionMmaMaxColumns;
}

bool tall_route(int rows, int columns, int min_columns, int max_columns, detail::ProjectionRoute route) {
    if (route == detail::ProjectionRoute::Tall) { return true; }
    if (route == detail::ProjectionRoute::Narrow) { return false; }
    return rows >= kTallMinRows && columns >= min_columns && columns <= max_columns;
}

} // namespace

void projection_fp32(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream,
                     ProjectionFp32Route route) {
    const bool use_mma = route == ProjectionFp32Route::Fast && weight.qtype == QType::Q8_G32_FP16 &&
                         weight.n >= kTallMinRows &&
                         detail::projection_fp32_q8_mma_supported(weight.n, x.ne[0],
                                                                  weight.padded_shape[1], x.ne[1]);
    detail::projection_fp32_route(
        x, weight, out, use_mma ? detail::ProjectionRoute::Mma : detail::ProjectionRoute::Automatic,
        stream);
}

void projection_fp32(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                     cudaStream_t stream) {
    detail::projection_fp32_route(x, weights, out, detail::ProjectionRoute::Automatic, stream);
}

void detail::projection_fp32_route(const Tensor& x, const Weight& weight, Tensor& out, ProjectionRoute route,
                                   cudaStream_t stream) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    const int k = x.ne[0], columns = x.ne[1], rows = weight.n, padded_k = weight.padded_shape[1];
    require(k > 0 && k % 8 == 0 && k <= kMaxK && columns > 0, "K must be a multiple of 8 up to 3072");
    const bool q4 = weight.qtype == QType::Q4_G64_FP16;
    require((weight.qtype == QType::Q8_G32_FP16 || q4) && weight.layout == QuantLayout::RowSplit &&
                weight.qhigh == nullptr && weight.k == k && rows > 0 && padded_k >= k &&
                padded_k % (q4 ? 64 : 32) == 0 && weight.qdata != nullptr && weight.scales != nullptr &&
                aligned16(weight.qdata) && aligned16(x.data),
            "weight must be an aligned row-split q8_g32_fp16 or q4_g64_fp16 [N, K]");
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [N, T]");
    const dim3 grid((rows + kRowsPerCta - 1) / kRowsPerCta, (columns + kColumns - 1) / kColumns);
    const std::size_t staged = static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    if (!q4 && route == ProjectionRoute::Mma) {
        require(detail::projection_fp32_q8_mma_supported(rows, k, padded_k, columns),
                "the Q8 tensor-core mapping does not serve this problem");
        detail::projection_fp32_q8_mma(x, weight, out, stream);
    } else if (!q4 && tall_route(rows, columns, kTallMinColumnsQ8, std::numeric_limits<int>::max(), route)) {
        launch_tall(x, k, columns, rows,
                    TallQ8{static_cast<const std::int8_t*>(weight.qdata), static_cast<const __half*>(weight.scales),
                           padded_k},
                    out, stream);
    } else if (q4) {
        projection_q4_kernel<<<grid, kThreads, staged, stream>>>(
            static_cast<const bf16*>(x.data), k, padded_k, columns, rows,
            static_cast<const std::uint8_t*>(weight.qdata), static_cast<const __half*>(weight.scales),
            static_cast<float*>(out.data));
    } else {
        projection_q8_kernel<<<grid, kThreads, staged, stream>>>(
            static_cast<const bf16*>(x.data), k, padded_k, columns, rows,
            static_cast<const std::int8_t*>(weight.qdata), static_cast<const __half*>(weight.scales),
            static_cast<float*>(out.data));
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32 quantized: ") + cudaGetErrorString(error));
    }
}

void detail::projection_fp32_route(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                                   ProjectionRoute route, cudaStream_t stream) {
    require(x.data != nullptr && x.dtype == DType::BF16 && x.is_contiguous() && x.ne[2] == 1 && x.ne[3] == 1,
            "x must be contiguous BF16 [K, T]");
    require(out.data != nullptr && out.dtype == DType::FP32 && out.is_contiguous(), "out must be contiguous FP32");
    const int k = x.ne[0], columns = x.ne[1];
    // K past kMaxK (a 4,096-deep router or vocabulary head) takes the extended chunk
    // instantiations; an output's summation order still depends only on K, so the bits are the
    // narrow ones.
    const bool extended = k > kMaxK;
    require(k > 0 && k % 8 == 0 && k <= (extended ? kExtendedK : kMaxK) && columns > 0,
            "K must be a multiple of 8 up to 4096");
    require(!weights.empty() && weights.size() <= kMaxSegments, "between one and four weights");
    require(aligned16(x.data), "x must be 16-byte aligned");
    Segments segments{};
    segments.count = static_cast<int>(weights.size());
    int rows       = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const Tensor& w = *weights[i];
        require(w.data != nullptr && w.dtype == DType::BF16 && w.is_contiguous() && w.ne[0] == k && w.ne[1] > 0 &&
                    w.ne[2] == 1 && w.ne[3] == 1 && aligned16(w.data),
                "each weight must be contiguous, 16-byte aligned BF16 [K, N]");
        segments.data[i]  = static_cast<const bf16*>(w.data);
        segments.begin[i] = rows;
        rows += w.ne[1];
    }
    segments.begin[segments.count] = rows;
    require(out.ne[0] == rows && out.ne[1] == columns && out.ne[2] == 1 && out.ne[3] == 1,
            "out must be FP32 [sum N, T]");
    const std::size_t staged = static_cast<std::size_t>(std::min(kColumns, columns)) * k * sizeof(bf16);
    const dim3 column_groups(1, (columns + kColumns - 1) / kColumns);
    if (segments.count == 1 &&
        mma_route(rows, columns, detail::projection_fp32_bf16_mma_supported(rows, k, columns), route)) {
        detail::projection_fp32_bf16_mma(x, segments.data[0], rows, out, stream);
    } else if (columns <= kTallMaxColumnsBf16 &&
               tall_route(rows, columns, kTallMinColumnsBf16, kTallMaxColumnsBf16, route)) {
        if (extended) {
            launch_tall<TallBf16, kMaxLaneChunksExt>(x, k, columns, rows, TallBf16{segments, k},
                                                     out, stream);
        } else {
            launch_tall<TallBf16>(x, k, columns, rows, TallBf16{segments, k}, out, stream);
        }
    } else if (route != detail::ProjectionRoute::Narrow && columns >= kWideMinColumns) {
        const auto* xd = static_cast<const bf16*>(x.data);
        auto* od       = static_cast<float*>(out.data);
        if (columns < kWideLargeMinColumns) {
            launch_wide<WideSmall>(xd, k, rows, columns, segments, od, stream);
        } else {
            launch_wide<WideLarge>(xd, k, rows, columns, segments, od, stream);
        }
    } else if (route != detail::ProjectionRoute::Narrow && rows < kTallMinRows && columns <= kColumns) {
        launch_direct(static_cast<const bf16*>(x.data), k, rows, columns, segments,
                      static_cast<float*>(out.data), stream);
    } else if (columns <= kRowMappingMaxColumns) {
        constexpr int threads = 128, rows_per_warp = 1, rows_per_cta = threads / 32 * rows_per_warp;
        if (extended) {
            configure_extended_staging<threads, rows_per_warp>();
            CUDA_CHECK(pdl::launch_consumer(
                {dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups.y), dim3(threads),
                 staged, stream},
                projection_kernel<threads, rows_per_warp, kMaxLaneChunksExt>,
                static_cast<const bf16*>(x.data), k, columns, segments,
                static_cast<float*>(out.data)));
        } else {
            CUDA_CHECK(pdl::launch_consumer(
                {dim3((rows + rows_per_cta - 1) / rows_per_cta, column_groups.y), dim3(threads),
                 staged, stream},
                projection_kernel<threads, rows_per_warp>, static_cast<const bf16*>(x.data), k,
                columns, segments, static_cast<float*>(out.data)));
        }
    } else if (extended) {
        configure_extended_staging<kThreads, kRowsPerWarp>();
        CUDA_CHECK(pdl::launch_consumer(
            {dim3((rows + kRowsPerCta - 1) / kRowsPerCta, column_groups.y), dim3(kThreads), staged,
             stream},
            projection_kernel<kThreads, kRowsPerWarp, kMaxLaneChunksExt>,
            static_cast<const bf16*>(x.data), k, columns, segments, static_cast<float*>(out.data)));
    } else {
        CUDA_CHECK(pdl::launch_consumer({dim3((rows + kRowsPerCta - 1) / kRowsPerCta, column_groups.y), dim3(kThreads),
                                         staged, stream},
                                        projection_kernel<kThreads, kRowsPerWarp>, static_cast<const bf16*>(x.data), k,
                                        columns, segments, static_cast<float*>(out.data)));
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("projection_fp32: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::ops
