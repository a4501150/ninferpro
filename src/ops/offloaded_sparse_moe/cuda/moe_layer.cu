// offloaded_sparse_moe on the GPU: routing, device-side dispatch, the exact W4A4 expert kernels
// and the combine (docs/maintainer/qwen3_8-flash-next-design.md §8.4-8.5, §17.2).
//
// Expert kernels read each `nvfp4_expert_rg16_v1` record straight from wherever it lives: a device
// frame, or the pinned host bank over PCIe (zero-copy). A gate/up CTA owns two row groups of one
// expert (16 intermediates: exactly one A4 block of h) and a down CTA owns four output row groups,
// so every weight unit is read once per pass of eight columns. Products are dp4a over doubled
// E2M1 codes and the block sums are exact int64, so the outputs equal the CPU engine's bits.
// Experts with more than eight columns in a call take the tensor-core wide route instead
// (wide_expert.h); these kernels skip them. Experts stored without activation scales (W4A16,
// §17.3) take the dp4a kernels below in calls of at most kA16RowsMaxColumns columns (decode,
// verification) and the tensor-core kernels of narrow_a16_mma.cuh in wider ones; a GGUF import's
// or block-FP8 bank runs its own exact kernels (ggml_expert.cuh, fp8_expert.cuh).

#include "infernix/ops/offloaded_sparse_moe.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include "ops/common/canonical_math.h"
#include "ops/ggml/ggml_dp4a.cuh"
#include "ops/ggml/ggml_exact.h"
#include "ops/ggml/ggml_bf16_tile.cuh"
#include "ops/ggml/ggml_tile.cuh"
#include "ops/fp8_block/fp8_exact.h"
#include "ops/offloaded_sparse_moe/cuda/a16_limbs.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

namespace moe = offloaded_moe;
using bf16    = __nv_bfloat16;

constexpr int kThreads      = 256;
constexpr int kWarps        = kThreads / 32;
constexpr int kGateUpGroups = 2; // row groups per gate/up CTA: one 16-wide block of h
constexpr int kDownGroups   = 4; // row groups per down CTA: 64 output rows
constexpr int kGateUpCtas   = moe::kGateUpRowGroups / kGateUpGroups; // 40
constexpr int kDownCtas     = moe::kDownRowGroups / kDownGroups;     // 40
constexpr int kHBlocks      = moe::kHBlocks;                         // 40

static_assert(kGateUpCtas == kHBlocks, "a gate/up CTA produces one A4 block of h");

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("offloaded_sparse_moe: ") + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("offloaded_sparse_moe ") + what + ": " +
                                 cudaGetErrorString(error));
    }
}

// Runs f over the served record geometry: one host-side branch per call, never per token. A
// geometry outside offloaded_moe::kGeometries is refused.
template <class F>
decltype(auto) with_geometry(const moe::Geometry& geometry, F&& f) {
    static_assert(moe::kGeometries[0].hidden == moe::kDefaultGeometry.hidden);
    if (geometry.hidden == moe::kGeometries[0].hidden &&
        geometry.intermediate == moe::kGeometries[0].intermediate) {
        return f(
            moe::Nvfp4Geometry<moe::kGeometries[0].hidden, moe::kGeometries[0].intermediate>{});
    }
    if (geometry.hidden == moe::kGeometries[1].hidden &&
        geometry.intermediate == moe::kGeometries[1].intermediate) {
        return f(
            moe::Nvfp4Geometry<moe::kGeometries[1].hidden, moe::kGeometries[1].intermediate>{});
    }
    if (geometry.hidden == moe::kGeometries[2].hidden &&
        geometry.intermediate == moe::kGeometries[2].intermediate) {
        return f(
            moe::Nvfp4Geometry<moe::kGeometries[2].hidden, moe::kGeometries[2].intermediate>{});
    }
    throw std::invalid_argument("offloaded_sparse_moe: unsupported expert record geometry");
}

bool contiguous(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous();
}

// A CTA's weight slice is contiguous in the record. Every thread issues 16-byte asynchronous copies
// of it into shared memory, so the whole slice is in flight at once instead of one 144-byte unit
// per warp iteration; this matters most for records read zero-copy over PCIe.
__device__ __forceinline__ void stage_async(const std::uint8_t* src, std::uint8_t* dst, int bytes) {
    for (int i = static_cast<int>(threadIdx.x) * 16; i < bytes; i += static_cast<int>(blockDim.x) * 16) {
        const auto s = static_cast<unsigned>(__cvta_generic_to_shared(dst + i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src + i) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void stage_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

// The pitch of frames, staging slots and landings (MoeExpertSource::frame_stride; prefetch slots
// take prefetch_stride when it is set).
__host__ __device__ __forceinline__ std::uint64_t frame_pitch(const MoeExpertSource& source) {
    return source.frame_stride != 0 ? source.frame_stride : source.record_stride;
}

// Bytes a stage copies: a ggml bank's record, else the NVFP4 record.
__device__ __forceinline__ int record_copy_bytes(const MoeExpertSource& source) {
    return source.ggml.record_bytes != 0 ? static_cast<int>(source.ggml.record_bytes)
                                         : static_cast<int>(source.geometry.record_bytes());
}

__host__ __device__ __forceinline__ bool ggml_bank(const MoeExpertSource& source) {
    return source.ggml.gate_up_format != QType::NVFP4_MUL;
}

// A non-resident expert's host record (MoeExpertSource::host_table, else the pinned bank).
__device__ __forceinline__ const std::uint8_t* host_record(const MoeExpertSource& source, int expert) {
    return source.host_table != nullptr ? source.host_table[expert]
                                        : source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
}

// A call takes the fork route when it has a fork stream, fits one staging pass and is narrow (no
// expert can have more than eight columns); moe_experts and moe_experts_cpu_wait decide it
// identically.
bool forked(const MoeExpertSource& source, std::int32_t max_jobs, std::int32_t columns) {
    return source.fork_stream != nullptr && source.staging_slots > 0 &&
           max_jobs <= std::min(source.staging_slots, 512) && columns <= moe::kMaxColumns;
}

// Which jobs a pass launch computes: all of them, only those resident in frames (their record is
// resolved directly, so they need not wait for the stage kernel), or only the others.
enum class PassPhase : int { All = 0, Resident = 1, Staged = 2 };

__device__ __forceinline__ const std::uint8_t* pass_record(PassPhase phase, const MoeExpertSource& source,
                                                           int expert, const std::uint8_t* const* job_records,
                                                           int job) {
    if (phase == PassPhase::All) { return job_records[job]; }
    const bool resident = source.frames[expert] >= 0;
    if (resident != (phase == PassPhase::Resident)) { return nullptr; }
    return resident ? source.frame_base + static_cast<std::uint64_t>(source.frames[expert]) * frame_pitch(source)
                    : job_records[job];
}

// ------------------------------------------------------------ call bookkeeping, fetch channel

// Device bookkeeping of a call's CPU jobs, in the caller's workspace.
struct CpuCall {
    std::int32_t pending; // the published sequence, 0 when nothing was published
    std::int32_t jobs;
    std::int32_t job[offloaded_moe::kMaxCpuJobs];
};

// Device bookkeeping of a call's fetch request (MoeFetchChannel), in the caller's workspace after
// its CpuCall. Written by fetch_plan_kernel; the stage kernels of the call's passes share it.
struct FetchCall {
    std::uint32_t pending; // the published sequence, 0 when nothing was published
    std::int32_t first;    // job index of the first fetch-served job (they are the call's last jobs)
    std::int32_t count;
    std::uint32_t landed;  // device mirror of the host's landed count for `pending`
    std::uint32_t failed;  // nonzero once the request failed (host status or silent host)
    std::uint32_t poller;  // 1 while a CTA polls the mapped response
    std::uint32_t ctas;    // stage CTAs of the current pass that finished (wraps per pass)
    std::uint32_t beat;    // the host heartbeat last seen, and when (%globaltimer)
    std::uint64_t beat_ns;
};

__device__ __forceinline__ std::uint64_t global_ns() {
    std::uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// The call's error word: layer << 16 | code (MoeExpertSource::error).
__device__ __forceinline__ void report_error(const MoeExpertSource& source, std::uint32_t code) {
    if (source.error == nullptr) { return; }
    const int layer = source.fetch.request != nullptr ? source.fetch.layer : source.cpu.layer;
    *reinterpret_cast<volatile std::uint32_t*>(source.error) = (static_cast<std::uint32_t>(layer) << 16U) | (code & 0xFFFFU);
}

// The fetch index of `job` in the call's request, or -1 when the job is not fetch-served.
__device__ __forceinline__ int fetch_index(const FetchCall* call, int job) {
    if (call == nullptr || call->pending == 0 || job < call->first || job >= call->first + call->count) { return -1; }
    return job - call->first;
}

// One poll of the host's answer by the CTA holding the poller token: mirrors `landed` into the
// device word the other CTAs read in L2 (keeping PCIe reads to one poller), and fails the request
// on a host status or when the heartbeat has not changed for source.heartbeat_timeout_ns.
__device__ void poll_fetch(const MoeExpertSource& source, FetchCall* call) {
    volatile FetchCall* v = call;
    const auto* response  = reinterpret_cast<const volatile offloaded_moe::FetchResponse*>(source.fetch.response);
    if (response->sequence == v->pending) {
        __threadfence_system();
        const std::uint32_t status = response->status;
        const std::uint32_t landed = response->landed;
        if (status != 0) {
            report_error(source, status);
            v->failed = 1;
            return;
        }
        if (landed > v->landed) {
            __threadfence_system();
            v->landed = landed;
        }
    }
    const std::uint32_t beat = *reinterpret_cast<const volatile std::uint32_t*>(source.fetch.heartbeat);
    const std::uint64_t now  = global_ns();
    if (beat != v->beat) {
        v->beat    = beat;
        v->beat_ns = now;
    } else if (now - v->beat_ns > source.heartbeat_timeout_ns) {
        report_error(source, offloaded_moe::kErrorFetchSilent);
        v->failed = 1;
    }
}

// Thread 0 of a stage CTA: waits until record f of the call's request has landed and returns its
// host address, or null once the request has failed.
__device__ const std::uint8_t* fetch_wait(const MoeExpertSource& source, FetchCall* call, int f) {
    volatile FetchCall* v = call;
    for (;;) {
        if (v->failed != 0) { return nullptr; }
        if (static_cast<int>(v->landed) > f) { break; }
        if (atomicCAS(&call->poller, 0U, 1U) == 0U) {
            poll_fetch(source, call);
            __threadfence();
            atomicExch(&call->poller, 0U);
        }
        __nanosleep(256);
    }
    __threadfence_system();
    const auto* record = reinterpret_cast<const volatile std::uint64_t*>(&source.fetch.response->record[f]);
    return reinterpret_cast<const std::uint8_t*>(*record);
}

// Barrier for threads [0, kThreads): __syncthreads() in a kThreads-wide kernel, or named barrier 1
// when those threads run inside a wider CTA (such as route_dispatch_plan_kernel).
template <bool Named>
__device__ __forceinline__ void plan_barrier() {
    if constexpr (Named) {
        asm volatile("bar.sync 1, %0;" ::"n"(kThreads) : "memory");
    } else {
        __syncthreads();
    }
}

// One CTA, after the CPU plan: the call's fetch-served jobs (non-resident, no host record, not a
// CPU job, not streamed) move to the end of dispatch.jobs in a stable partition (cpu_flags and the
// CPU call's job indices move with them), and their experts are published as one request in job
// order: the payload, a system-scope fence, then the sequence (never 0).
template <bool Named>
__device__ void fetch_plan_body(MoeDispatch dispatch, MoeExpertSource source, int max_jobs,
                                std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ cpu_call,
                                FetchCall* __restrict__ call) {
    __shared__ int expert_of[offloaded_moe::kMaxFetch];
    __shared__ int flag_of[offloaded_moe::kMaxFetch];
    __shared__ short rank_of[offloaded_moe::kMaxFetch]; // fetch jobs before this one
    __shared__ unsigned char fetch_of[offloaded_moe::kMaxFetch];
    __shared__ int warp_fetch[kWarps];
    __shared__ int carry;
    const int jobs = min(*dispatch.job_count, max_jobs);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (threadIdx.x == 0) {
        call->pending = 0;
        call->count   = 0;
        carry         = 0;
    }
    plan_barrier<Named>();
    for (int base = 0; base < jobs; base += kThreads) {
        const int j = base + threadIdx.x;
        bool fetch  = false;
        if (j < jobs) {
            const int expert = dispatch.jobs[j];
            const int flag   = cpu_flags != nullptr ? cpu_flags[j] : 0;
            expert_of[j]     = expert;
            flag_of[j]       = flag;
            fetch = source.frames[expert] < 0 && source.host_table[expert] == nullptr && flag == 0 &&
                    (source.prefetched == nullptr || source.prefetched[expert] < 0);
            fetch_of[j] = fetch ? 1 : 0;
        }
        const unsigned ballot = __ballot_sync(0xFFFFFFFFU, fetch);
        if (lane == 0) { warp_fetch[warp] = __popc(ballot); }
        plan_barrier<Named>();
        if (j < jobs) {
            int rank = carry + __popc(ballot & ((1U << lane) - 1U));
            for (int w = 0; w < warp; ++w) { rank += warp_fetch[w]; }
            rank_of[j] = static_cast<short>(rank);
        }
        plan_barrier<Named>();
        if (threadIdx.x == 0) {
            for (int w = 0; w < kWarps; ++w) { carry += warp_fetch[w]; }
        }
        plan_barrier<Named>();
    }
    const int count = carry;
    if (count == 0) { return; }
    const int first = jobs - count;
    // New index: fetch jobs after every other job, each group in its old order.
    for (int j = threadIdx.x; j < jobs; j += kThreads) {
        const int to = fetch_of[j] != 0 ? first + rank_of[j] : j - rank_of[j];
        dispatch.jobs[to] = expert_of[j];
        if (cpu_flags != nullptr) { cpu_flags[to] = flag_of[j]; }
        if (fetch_of[j] != 0) { source.fetch.request->expert[rank_of[j]] = expert_of[j]; }
    }
    if (cpu_call != nullptr) {
        for (int s = threadIdx.x; s < cpu_call->jobs; s += kThreads) {
            const int j     = cpu_call->job[s]; // never a fetch job: it moves down by the fetch jobs before it
            cpu_call->job[s] = j - rank_of[j];
        }
    }
    __threadfence_system();
    plan_barrier<Named>();
    if (threadIdx.x == 0) {
        source.fetch.request->layer = source.fetch.layer;
        source.fetch.request->count = count;
        __threadfence_system();
        std::uint32_t sequence = atomicAdd(source.fetch.sequence, 1U) + 1U;
        if (sequence == 0) { sequence = atomicAdd(source.fetch.sequence, 1U) + 1U; }
        *reinterpret_cast<volatile std::uint32_t*>(&source.fetch.request->sequence) = sequence;
        __threadfence_system();
        call->first   = first;
        call->count   = count;
        call->landed  = 0;
        call->failed  = 0;
        call->poller  = 0;
        call->ctas    = 0;
        call->beat    = *reinterpret_cast<const volatile std::uint32_t*>(source.fetch.heartbeat);
        call->beat_ns = global_ns();
        call->pending = sequence;
    }
}

__global__ void __launch_bounds__(kThreads)
    fetch_plan_kernel(MoeDispatch dispatch, MoeExpertSource source, int max_jobs, std::int32_t* __restrict__ cpu_flags,
                      CpuCall* __restrict__ cpu_call, FetchCall* __restrict__ call) {
    fetch_plan_body<false>(dispatch, source, max_jobs, cpu_flags, cpu_call, call);
}

// ------------------------------------------------------------------------------------- staging

// The record a job reads where it lies: its frame, its streamed ring slot or, in a call without
// staging, its host record (an unserved one reports an error and gives nullptr). Sets `miss`, with
// nullptr, for a record the pass must stage.
// in_place_record with the expert's frames[] and prefetched[] entries already read.
__device__ __forceinline__ const std::uint8_t* in_place_record_at(const MoeExpertSource& source, int expert, int frame,
                                                                  int slot, bool& miss) {
    miss = false;
    if (frame >= 0) { return source.frame_base + static_cast<std::uint64_t>(frame) * frame_pitch(source); }
    if (slot >= 0) { // streamed by the caller (F2)
        return source.prefetch_base +
               static_cast<std::uint64_t>(slot) * (source.prefetch_stride != 0 ? source.prefetch_stride : frame_pitch(source));
    }
    if (source.staging_slots > 0) {
        miss = true;
        return nullptr;
    }
    const std::uint8_t* record = host_record(source, expert);
    // SSD-only and not a CPU job (a fetch channel needs staging): the passes skip it.
    if (record == nullptr) { report_error(source, offloaded_moe::kErrorUnservedRecord); }
    return record;
}

__device__ __forceinline__ const std::uint8_t* in_place_record(const MoeExpertSource& source, int expert, bool& miss) {
    return in_place_record_at(source, expert, source.frames[expert],
                              source.prefetched != nullptr ? source.prefetched[expert] : -1, miss);
}

constexpr int kStageCtas  = 32;    // with 32 KiB chunks, a 1 MiB window of host reads in flight
constexpr int kStageChunk = 32768;
constexpr int kMaxPassJobs = 512;

// Resolves the record of every job in [job_base, job_base + pass_jobs) and copies the pass's
// non-resident records that are not CPU-served (its misses) to their destinations: the n-th miss in
// job order lands in frame landing[n] when n < landing_slots and landing[n] >= 0 (block 0 logs
// landed[n] = its expert), else it takes the next staging slot (pass_jobs <= slots, so all fit).
// Every CTA ranks the misses with warp ballots; chunk c of the concatenated miss records is copied
// by CTA c % gridDim.x, keeping the CTAs' reads adjacent. A fetch-served miss (`fetch`, the call's
// request) is copied from the host's answer once its record has landed; after the pass's copies the
// last CTA to finish stores `consumed` for the request's records up to the pass's last one.
__global__ void __launch_bounds__(kThreads)
    stage_kernel(MoeDispatch dispatch, MoeExpertSource source, int job_base, int pass_jobs,
                 const std::int32_t* __restrict__ cpu_flags, const std::uint8_t** __restrict__ job_records,
                 FetchCall* __restrict__ fetch) {
    __shared__ int miss_jobs[kMaxPassJobs];
    __shared__ std::uint8_t* miss_dst[kMaxPassJobs];
    __shared__ int warp_misses[kWarps];
    __shared__ int landed_before[offloaded_moe::kMaxLandingSlots + 1]; // landing frames among slots [0, n)
    __shared__ int misses;
    pdl::enter(); // a programmatic dependent of the plan on the call's own stream
    const int jobs = min(*dispatch.job_count - job_base, pass_jobs);
    if (jobs <= 0) { return; }
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int landing_slots = source.landing != nullptr ? source.landing_slots : 0;
    if (threadIdx.x == 0) {
        misses           = 0;
        landed_before[0] = 0;
        for (int n = 0; n < landing_slots; ++n) { landed_before[n + 1] = landed_before[n] + (source.landing[n] >= 0 ? 1 : 0); }
    }
    __syncthreads();
    for (int base = 0; base < jobs; base += blockDim.x) {
        const int j = base + threadIdx.x;
        bool miss = false, resolved = false;
        int expert = 0;
        const std::uint8_t* record = nullptr;
        if (j < jobs && (cpu_flags == nullptr || cpu_flags[job_base + j] == 0)) { // else served by the CPU
            resolved = true;
            expert   = dispatch.jobs[job_base + j];
            record   = in_place_record(source, expert, miss);
        }
        const unsigned ballot = __ballot_sync(0xFFFFFFFFU, miss);
        if (lane == 0) { warp_misses[warp] = __popc(ballot); }
        __syncthreads();
        if (miss) {
            int n = misses + __popc(ballot & ((1U << lane) - 1U));
            for (int v = 0; v < warp; ++v) { n += warp_misses[v]; }
            std::uint8_t* destination;
            if (n < landing_slots && source.landing[n] >= 0) {
                // The frames are the caller's writable pool; frame_base is const for the read routes.
                destination = const_cast<std::uint8_t*>(source.frame_base) +
                              static_cast<std::uint64_t>(source.landing[n]) * frame_pitch(source);
                if (blockIdx.x == 0) { source.landed[n] = expert; }
            } else {
                const int slot = n - landed_before[min(n, landing_slots)];
                destination    = source.staging_base + static_cast<std::uint64_t>(slot) * frame_pitch(source);
            }
            miss_jobs[n] = job_base + j;
            miss_dst[n]  = destination;
            record       = destination;
        }
        if (resolved && blockIdx.x == 0) { job_records[job_base + j] = record; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int v = 0; v < kWarps; ++v) { misses += warp_misses[v]; }
        }
        __syncthreads();
    }
    const int record_bytes = record_copy_bytes(source);
    const int kChunks      = (record_bytes + kStageChunk - 1) / kStageChunk;
    constexpr int kVec    = kStageChunk / 16;
    const int total       = misses * kChunks;
    // Tier records live in host slots the host rewrites (RAM slots, the fetch ring): .cv loads
    // discard any L2 line of an earlier occupant. The full-mode bank never changes.
    const bool mutable_host = source.host_table != nullptr;
    __shared__ const std::uint8_t* fetched;
    for (int c = blockIdx.x; c < total; c += gridDim.x) {
        const int m = c / kChunks, offset = (c % kChunks) * kStageChunk;
        const int bytes = min(kStageChunk, record_bytes - offset);
        const int expert = dispatch.jobs[miss_jobs[m]];
        const int f      = fetch_index(fetch, miss_jobs[m]);
        const std::uint8_t* record;
        if (f >= 0) { // uniform in the CTA: one chunk per iteration
            if (threadIdx.x == 0) { fetched = fetch_wait(source, fetch, f); }
            __syncthreads();
            record = fetched;
            __syncthreads();
        } else {
            record = host_record(source, expert);
            if (record == nullptr && threadIdx.x == 0) { report_error(source, offloaded_moe::kErrorUnservedRecord); }
        }
        if (record == nullptr) { continue; } // the round fails (error word); the passes compute garbage
        const auto* src = reinterpret_cast<const uint4*>(record + offset);
        auto* dst = reinterpret_cast<uint4*>(miss_dst[m] + offset);
        const int vectors = bytes / 16;
        uint4 v[kVec / kThreads];
#pragma unroll
        for (int u = 0; u < kVec / kThreads; ++u) {
            const int i = threadIdx.x + u * kThreads;
            if (i < vectors) { v[u] = mutable_host ? __ldcv(src + i) : __ldcs(src + i); }
        }
#pragma unroll
        for (int u = 0; u < kVec / kThreads; ++u) {
            const int i = threadIdx.x + u * kThreads;
            if (i < vectors) { dst[i] = v[u]; }
        }
    }
    // The pass's fetch-served records [0, b) of the request are copied once every CTA is here.
    const int b = fetch != nullptr && fetch->pending != 0 ? min(job_base + jobs, fetch->first + fetch->count) - fetch->first : 0;
    if (b > 0) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            if (atomicInc(&fetch->ctas, gridDim.x - 1) == gridDim.x - 1) {
                const std::uint64_t word = static_cast<std::uint64_t>(fetch->pending) << 32U | static_cast<std::uint32_t>(b);
                *reinterpret_cast<volatile std::uint64_t*>(source.fetch.consumed) = word;
                __threadfence_system();
            }
        }
    }
}

// -------------------------------------------------------------------------------------- routing

// One warp routes column t: exact top-k by repeated arg-max with lower-id ties, then the weights.
// Every array index is a compile-time constant (unrolled loops), so the values stay in registers;
// the selection and softmax order are fixed. Lane k < top_k returns the k-th selected id.
// The selection order of route_column: a larger logit first, then the smaller expert id. A logit's
// key orders as the float compares (-0 as +0; NaN below every number, never selected while a number
// remains).
__device__ __forceinline__ unsigned route_key(float v) {
    if (v != v) { return 0U; }
    const unsigned u = __float_as_uint(v == 0.0F ? 0.0F : v);
    return (u & 0x80000000U) != 0U ? ~u : (u | 0x80000000U);
}
__device__ __forceinline__ float route_value(unsigned key) {
    return __uint_as_float((key & 0x80000000U) != 0U ? (key & 0x7FFFFFFFU) : ~key);
}

__device__ __forceinline__ int route_column(const float* __restrict__ logits, int experts, int top_k, int t,
                                            std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                            float* __restrict__ shared_gate) {
    const int lane      = threadIdx.x % 32;
    const float* column = logits + static_cast<std::size_t>(t) * (experts + 1);
    // 512 experts: 16 per lane (expert lane + 32 i), every load issued before any is used.
    constexpr int kPerLane = 16;
    float raw[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { raw[i] = column[min(lane + 32 * i, experts - 1)]; }
    const float score = lane == 0 ? column[experts] : 0.0F;
    unsigned key[kPerLane]; // 0 past the experts: below every key, never selected
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) { key[i] = lane + 32 * i < experts ? route_key(raw[i]) : 0U; }
    // The lane's earliest choice: the largest key, the lowest index among equal ones. A depth-4
    // tree over the 16 candidates (the 16-step compare chain it replaced took most of the fused
    // route kernel's cycles at decode widths; RESEARCH_NOTES.md, "Offloaded MoE layer: removed
    // expert-kernel forms").
    unsigned best_key = 0;
    int best_i        = 0;
    const auto lane_best = [&] {
        unsigned bk[kPerLane / 2];
        int bi[kPerLane / 2];
#pragma unroll
        for (int p = 0; p < kPerLane / 2; ++p) {
            const bool upper = key[2 * p + 1] > key[2 * p];
            bk[p]            = upper ? key[2 * p + 1] : key[2 * p];
            bi[p]            = upper ? 2 * p + 1 : 2 * p;
        }
#pragma unroll
        for (int width = kPerLane / 4; width >= 1; width /= 2) {
#pragma unroll
            for (int p = 0; p < width; ++p) {
                const bool upper = bk[2 * p + 1] > bk[2 * p];
                bk[p]            = upper ? bk[2 * p + 1] : bk[2 * p];
                bi[p]            = upper ? bi[2 * p + 1] : bi[2 * p];
            }
        }
        best_key = bk[0];
        best_i   = bi[0];
    };
    lane_best();
    // Lane k keeps the k-th selection. A selected expert stays a candidate at -inf, as it was.
    constexpr unsigned kRemoved = 0x007FFFFFU; // route_key(-inf)
    float selected = -INFINITY;
    int chosen     = 0;
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        const unsigned m = __reduce_max_sync(0xFFFFFFFFU, best_key);
        const int id     = static_cast<int>(__reduce_min_sync(
            0xFFFFFFFFU, best_key == m ? static_cast<unsigned>(lane + 32 * best_i) : 0xFFFFFFFFU));
        if (lane == k) {
            selected = route_value(m);
            chosen   = id;
        }
        if (lane == id % 32) {
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                if (i == best_i) { key[i] = kRemoved; }
            }
            lane_best();
        }
    }
    // softmax over all experts then renormalized over the selected ones equals the softmax of the
    // selected logits. Every lane computes its own term once; the sum adds them in selection order.
    const float top  = __shfl_sync(0xFFFFFFFFU, selected, 0);
    const float mine = expf(selected - top);
    float sum        = 0.0F;
    for (int k = 0; k < top_k; ++k) { sum += __shfl_sync(0xFFFFFFFFU, mine, k); }
    if (lane < top_k) {
        ids[static_cast<std::size_t>(t) * top_k + lane]     = chosen;
        weights[static_cast<std::size_t>(t) * top_k + lane] = mine / sum;
    }
    if (lane == 0) { shared_gate[t] = 1.0F / (1.0F + expf(-score)); }
    return chosen;
}

__global__ void route_kernel(const float* __restrict__ logits, int experts, int columns, int top_k,
                             std::int32_t* __restrict__ ids, float* __restrict__ weights,
                             float* __restrict__ shared_gate) {
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp < columns) { route_column(logits, experts, top_k, warp, ids, weights, shared_gate); }
}

// One warp routes column t the noaux_tc way: score_i = sigmoid(logit_i) + bias_i over FP32 [E, T]
// logits (no shared-gate row) and a FP32 [E] device bias, the top-k of the score selected by the
// same repeated arg-max (larger score first, the lower expert id on exact ties, NaN never selected
// while a number remains), and the weight w_i = routed_scale * s_i / (sum of the k selected s +
// 1e-20), the sum added in selection order. Every column's shared_gate is 1 (the shared expert
// adds ungated), so moe_combine computes y = bf16(sum_i w_i y_i + shared) unchanged.
__device__ __forceinline__ int
noaux_route_column(const float* __restrict__ logits, const float* __restrict__ bias, int experts,
                   int top_k, float routed_scale, int t, std::int32_t* __restrict__ ids,
                   float* __restrict__ weights, float* __restrict__ shared_gate) {
    const int lane         = threadIdx.x % 32;
    const float* column    = logits + static_cast<std::size_t>(t) * experts;
    constexpr int kPerLane = 16;
    float score[kPerLane]; // the selected experts' sigmoid values
    unsigned key[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        if (e < experts) {
            const float s = 1.0F / (1.0F + expf(-column[e]));
            score[i]      = s;
            key[i]        = route_key(s + __ldg(bias + e));
        } else {
            score[i] = 0.0F;
            key[i]   = 0U; // past the experts: below every key, never selected
        }
    }
    unsigned best_key = 0;
    int best_i        = 0;
    float best_s      = 0.0F;
    // The tree carries each candidate's sigmoid beside its key and index, so the lane's best s is
    // the selected one and no array is read at a runtime index (a local-memory round trip).
    const auto lane_best = [&] {
        unsigned bk[kPerLane / 2];
        int bi[kPerLane / 2];
        float bs[kPerLane / 2];
#pragma unroll
        for (int p = 0; p < kPerLane / 2; ++p) {
            const bool upper = key[2 * p + 1] > key[2 * p];
            bk[p]            = upper ? key[2 * p + 1] : key[2 * p];
            bi[p]            = upper ? 2 * p + 1 : 2 * p;
            bs[p]            = upper ? score[2 * p + 1] : score[2 * p];
        }
#pragma unroll
        for (int width = kPerLane / 4; width >= 1; width /= 2) {
#pragma unroll
            for (int p = 0; p < width; ++p) {
                const bool upper = bk[2 * p + 1] > bk[2 * p];
                bk[p]            = upper ? bk[2 * p + 1] : bk[2 * p];
                bi[p]            = upper ? bi[2 * p + 1] : bi[2 * p];
                bs[p]            = upper ? bs[2 * p + 1] : bs[2 * p];
            }
        }
        best_key = bk[0];
        best_i   = bi[0];
        best_s   = bs[0];
    };
    lane_best();
    constexpr unsigned kRemoved = 0x007FFFFFU; // route_key(-inf)
    float selected_s            = 0.0F;
    int chosen                  = 0;
#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
        const unsigned m    = __reduce_max_sync(0xFFFFFFFFU, best_key);
        const int id        = static_cast<int>(__reduce_min_sync(
            0xFFFFFFFFU, best_key == m ? static_cast<unsigned>(lane + 32 * best_i) : 0xFFFFFFFFU));
        const int owner     = id % 32;
        const float owner_s = best_s; // the owning lane's sigmoid of the selected logit
        const float sel     = __shfl_sync(0xFFFFFFFFU, owner_s, owner);
        if (lane == k) {
            chosen     = id;
            selected_s = sel;
        }
        if (lane == owner) {
#pragma unroll
            for (int i = 0; i < kPerLane; ++i) {
                if (i == best_i) { key[i] = kRemoved; }
            }
            lane_best();
        }
    }
    // The weights' sum adds the selected s in selection order (lane k holds the k-th selection's).
    float sum = 0.0F;
    for (int k = 0; k < top_k; ++k) { sum += __shfl_sync(0xFFFFFFFFU, selected_s, k); }
    if (lane < top_k) {
        ids[static_cast<std::size_t>(t) * top_k + lane] = chosen;
        weights[static_cast<std::size_t>(t) * top_k + lane] =
            routed_scale * selected_s / (sum + 1e-20F);
    }
    if (lane == 0) { shared_gate[t] = 1.0F; }
    return chosen;
}

// The noaux_tc route, one warp per column, logits FP32 [E, T] (no shared-gate row).
__global__ void noaux_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                   float routed_scale, int experts, int columns, int top_k,
                                   std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                   float* __restrict__ shared_gate) {
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp < columns) {
        noaux_route_column(logits, bias, experts, top_k, routed_scale, warp, ids, weights,
                           shared_gate);
    }
}

// ------------------------------------------------------------------------------------- dispatch

// Calls of at most this many entries are dispatched by one CTA; the dispatch serves at most this
// many experts (one scan thread each).
constexpr int kDispatchThreads = 1024;

// The dispatch scan, shared by both routes. Thread e of a 1024-thread CTA holds count c of expert e
// (0 for e >= experts). It writes offsets (exclusive scan, offsets[experts] = total), the scatter
// cursors (in global or shared memory), the job list in ascending expert id and the job count.
// Inclusive scans of the counts and of the used flags run within each warp by shuffles, then
// across the warp totals (in the caller's shared `warp_totals`); the results are integers, so any
// scan order gives the same values.
__device__ __forceinline__ int dispatch_scan(int c, int experts, std::int32_t* __restrict__ offsets,
                                              std::int32_t* cursor, std::int32_t* __restrict__ jobs,
                                              std::int32_t* __restrict__ job_count,
                                              std::int32_t (&warp_totals)[2][kDispatchThreads / 32]) {
    const int e = threadIdx.x, lane = e % 32, warp = e / 32;
    int sum = c, used = c > 0 ? 1 : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int s = __shfl_up_sync(0xFFFFFFFFU, sum, offset);
        const int u = __shfl_up_sync(0xFFFFFFFFU, used, offset);
        if (lane >= offset) {
            sum += s;
            used += u;
        }
    }
    if (lane == 31) {
        warp_totals[0][warp] = sum;
        warp_totals[1][warp] = used;
    }
    __syncthreads();
    if (warp == 0) {
        int s = warp_totals[0][lane], u = warp_totals[1][lane];
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int ps = __shfl_up_sync(0xFFFFFFFFU, s, offset);
            const int pu = __shfl_up_sync(0xFFFFFFFFU, u, offset);
            if (lane >= offset) {
                s += ps;
                u += pu;
            }
        }
        warp_totals[0][lane] = s;
        warp_totals[1][lane] = u;
    }
    __syncthreads();
    if (warp > 0) {
        sum += warp_totals[0][warp - 1];
        used += warp_totals[1][warp - 1];
    }
    if (e < experts) {
        offsets[e] = sum - c;
        cursor[e]  = sum - c;
        if (c > 0) { jobs[used - 1] = e; }
    }
    if (e == experts - 1) {
        offsets[experts] = sum;
        *job_count       = used;
    }
    return e < experts && c > 0 ? used - 1 : -1;
}

// The whole dispatch of a call of at most kDispatchThreads entries in one CTA: the count with
// shared atomics (so no array needs clearing between calls and no memset node precedes it), the
// scan, the scatter, and the optional route-log copy of the ids. Same results as the three-kernel
// route below.
// The caller has cleared `count` and synchronized; thread i < entries holds entry i's expert `id`.
// Returns the job index of expert i (thread i), or -1 when it has no entries.
__device__ __forceinline__ int dispatch_small(int id, int entries, int experts, const MoeDispatch& dispatch,
                                               std::int32_t* __restrict__ route_log,
                                               std::int32_t (&count)[kDispatchThreads],
                                               std::int32_t (&cursor)[kDispatchThreads],
                                               std::int32_t (&warp_totals)[2][kDispatchThreads / 32]) {
    const int i = threadIdx.x;
    if (i < entries) {
        atomicAdd(&count[id], 1);
        if (route_log != nullptr) { route_log[i] = id; }
    }
    __syncthreads();
    const int c = count[i];
    if (i < experts) { dispatch.counts[i] = c; }
    const int job = dispatch_scan(c, experts, dispatch.offsets, cursor, dispatch.jobs, dispatch.job_count, warp_totals);
    __syncthreads();
    if (i < entries) { dispatch.entries[atomicAdd(&cursor[id], 1)] = i; }
    return job;
}

__global__ void __launch_bounds__(kDispatchThreads)
    dispatch_small_kernel(const std::int32_t* __restrict__ ids, int entries, int experts, MoeDispatch dispatch,
                          std::int32_t* __restrict__ route_log) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    pdl::enter(); // launched as a programmatic dependent of the route
    const int i = threadIdx.x;
    count[i]    = 0;
    __syncthreads();
    (void)dispatch_small(i < entries ? ids[i] : 0, entries, experts, dispatch, route_log, count, cursor, warp_totals);
}

// Calls of at most this many columns (and kDispatchThreads entries) route and dispatch in one CTA,
// one warp per column: the dispatch reads the ids from shared memory, with no kernel boundary
// between the two. Same results as route_kernel followed by dispatch_small_kernel.
constexpr int kRouteDispatchColumns = kDispatchThreads / 32;

template <bool kNoaux>
__global__ void __launch_bounds__(kDispatchThreads)
    route_dispatch_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                          float routed_scale, int experts, int columns, int top_k,
                          std::int32_t* __restrict__ ids, float* __restrict__ weights,
                          float* __restrict__ shared_gate, MoeDispatch dispatch,
                          std::int32_t* __restrict__ route_log) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t routed[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    count[i]    = 0;
    if (warp < columns) {
        int id;
        if constexpr (kNoaux) {
            id = noaux_route_column(logits, bias, experts, top_k, routed_scale, warp, ids, weights,
                                    shared_gate);
        } else {
            id = route_column(logits, experts, top_k, warp, ids, weights, shared_gate);
        }
        if (lane < top_k) { routed[warp * top_k + lane] = id; }
    }
    __syncthreads();
    const int entries = columns * top_k;
    dispatch_small(i < entries ? routed[i] : 0, entries, experts, dispatch, route_log, count, cursor, warp_totals);
}

__global__ void count_kernel(const std::int32_t* __restrict__ ids, int entries,
                             std::int32_t* __restrict__ counts, std::int32_t* __restrict__ route_log) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < entries) {
        const int id = ids[i];
        atomicAdd(&counts[id], 1);
        if (route_log != nullptr) { route_log[i] = id; }
    }
}

// One CTA: the dispatch scan of the counts into offsets, job list and scatter cursors.
__global__ void __launch_bounds__(kDispatchThreads)
    scan_kernel(const std::int32_t* __restrict__ counts, int experts, std::int32_t* __restrict__ offsets,
                std::int32_t* __restrict__ cursor, std::int32_t* __restrict__ jobs,
                std::int32_t* __restrict__ job_count) {
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    const int e = threadIdx.x;
    (void)dispatch_scan(e < experts ? counts[e] : 0, experts, offsets, cursor, jobs, job_count, warp_totals);
}

__global__ void scatter_kernel(const std::int32_t* __restrict__ ids, int entries,
                               std::int32_t* __restrict__ cursor, std::int32_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < entries) { out[atomicAdd(&cursor[ids[i]], 1)] = i; }
}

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

// An encoded A16 block in the layout the dp4a loop reads: four elements' bytes per word.
struct A16Act {
    std::uint32_t lo[4];
    std::uint32_t mid[4];
    std::int32_t hi[4];
};

// Signed bytes of a times unsigned bytes of b, plus c (PTX dp4a.s32.u32).
__device__ __forceinline__ int dp4a_su(int a, std::uint32_t b, int c) {
    int d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// The A16 narrow passes. Every token's x is encoded once per call (encode_x_acts_kernel) instead of
// once per CTA, a gate/up CTA takes one row group, and the weights stream into registers a batch
// ahead (a16_row_sums), so loads stay in flight while the CTA computes. The int64 sums are the
// same exact sums. A job of n columns computes them one at a time against the weights its lanes hold
// in registers: at op level (frames, cold L2) that beat four-column passes at every width measured
// (RESEARCH_NOTES.md, "Offloaded MoE layer: removed expert-kernel forms").
static_assert(sizeof(A16Act) * moe::kGateUpBlocks == moe::wide::kA16XRowBytes);

constexpr int kEncodeActsThreads = moe::kGateUpBlocks; // one 16-element block per thread

// The largest BF16 magnitude bits among a block's 16 elements.
__device__ __forceinline__ unsigned a16_block_key(const unsigned (&words)[8]) {
    unsigned m = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { m = max(m, max(words[w] & 0x7FFFU, (words[w] >> 16) & 0x7FFFU)); }
    return m;
}

// A column's exponent from its largest magnitude bits.
__device__ __forceinline__ int a16_column_exponent(unsigned k) {
    return k >= 0x7F80U ? canon::kA16NonFinite : max(static_cast<int>(k >> 7), 1);
}

// Exact power-of-two scales 2^k1 * 2^k2 = 2^(147 - e) for branchless FP32 A16 encoding:
// bf16_to_f32(h) * s1 * s2 = s * m * 2^(13 - d), so __float2int_rn produces the exact round-half-to-even
// integer of canon::a16_value for every finite BF16 value with exponent <= e (verified exhaustively).
__device__ __forceinline__ void a16_encode_scales(int e, float& s1, float& s2) {
    const int k  = 147 - e;
    const int k1 = k >> 1;
    const int k2 = k - k1;
    s1           = __int_as_float((k1 + 127) << 23);
    s2           = __int_as_float((k2 + 127) << 23);
}

__device__ __forceinline__ std::uint32_t a16_value_scaled(std::uint16_t h, float s1, float s2) {
    const float f = __uint_as_float(static_cast<std::uint32_t>(h) << 16);
    return static_cast<std::uint32_t>(__float2int_rn(canon::mul_rn(canon::mul_rn(f, s1), s2)));
}

__device__ __forceinline__ A16Act a16_encode_block_scaled(const unsigned (&words)[8], float s1, float s2) {
    A16Act out;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const unsigned w0      = words[2 * q];
        const unsigned w1      = words[2 * q + 1];
        const std::uint32_t x0 = a16_value_scaled(static_cast<std::uint16_t>(w0 & 0xFFFFU), s1, s2);
        const std::uint32_t x1 = a16_value_scaled(static_cast<std::uint16_t>(w0 >> 16), s1, s2);
        const std::uint32_t x2 = a16_value_scaled(static_cast<std::uint16_t>(w1 & 0xFFFFU), s1, s2);
        const std::uint32_t x3 = a16_value_scaled(static_cast<std::uint16_t>(w1 >> 16), s1, s2);
        out.lo[q]  = __byte_perm(__byte_perm(x0, x1, 0x0040U), __byte_perm(x2, x3, 0x0040U), 0x5410U);
        out.mid[q] = __byte_perm(__byte_perm(x0, x1, 0x0051U), __byte_perm(x2, x3, 0x0051U), 0x5410U);
        out.hi[q]  = static_cast<std::int32_t>(
            __byte_perm(__byte_perm(x0, x1, 0x0062U), __byte_perm(x2, x3, 0x0062U), 0x5410U));
    }
    return out;
}

// A block's 16 elements encoded against its column's exponent e.
__device__ __forceinline__ A16Act a16_encode_block(const unsigned (&words)[8], int e) {
    if (e == canon::kA16NonFinite) { return A16Act{}; }
    float s1, s2;
    a16_encode_scales(e, s1, s2);
    return a16_encode_block_scaled(words, s1, s2);
}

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

// The dp4a rows kernels' call width. Calls of at most this many columns stay on them: the
// tensor-core kernels' down pass measured slower at every decode and verification width on the
// real model and their whole-op time slower through T = 48 at the op bench, the two level to
// T = 128. Wider calls (prefill chunks) run the tensor-core kernels for their narrow jobs, which
// measure faster from T = 160 on; the boundary sits below the first width where they win outside
// the mixed narrow/wide widths' run-to-run wobble (design §8.5 holds the measured numbers).
constexpr int kA16RowsMaxColumns = 128;

// Calls of at most this many columns release the down pass per job (wait_job_h, the gate/up
// pass's per-element counts) instead of by the grid-wide PDL wait. Through this width the earlier
// per-job start measured faster; at 12 columns the two measured level, and at 18 the grid-wide
// wait won — the down pass's earlier compute contends with the still-running gate/up CTAs for
// DRAM (design §8.5 holds the measured numbers).
constexpr int kA16PerJobWaitColumns = 8;
static_assert(kA16RowsMaxColumns >= kRouteDispatchColumns,
              "the in-place route plan's fused kernel encodes the dp4a x at its whole width");

#include "ops/offloaded_sparse_moe/cuda/ggml_expert.cuh"
#include "ops/offloaded_sparse_moe/cuda/fp8_expert.cuh"
#include "ops/offloaded_sparse_moe/cuda/narrow_a16_mma.cuh"

// One pass of the narrow kernels in the source's arithmetic. W4A4 jobs of any width take the
// one-column kernels (one pass per column over the job's weights). W4A16 jobs take the dp4a rows
// kernels in calls of at most kA16RowsMaxColumns columns and the tensor-core kernels in wider
// ones. A GGUF import's or block-FP8 bank runs its own exact kernels.
void launch_pass(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                 const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                 const moe::wide::ExpertsWorkspace& layout, int columns_out, bf16* outputs, cudaStream_t stream,
                 PassPhase phase = PassPhase::All) {
    // Wide calls (more than kMaxColumns columns) were planned by moe_experts.
    const int columns = columns_out / top_k;
    const bool wide   = columns > moe::kMaxColumns;
    if (source.ggml.gate_up_format == QType::FP8_E4M3FN_B128) {
        launch_expert_pass_fp8(dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                               wide ? columns_out : 0);
        return;
    }
    if (ggml_bank(source)) {
        launch_pass_ggml(x, dispatch, source, top_k, job_records, flags, base, jobs, layout, outputs, stream, phase,
                         wide ? columns_out : 0, columns);
        return;
    }
    if (source.activation == moe::ExpertActivation::kA16) {
        const bool rows   = columns <= kA16RowsMaxColumns;
        const auto launch = [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            if (rows) {
                launch_expert_pass_a16_rows<H, I>(dispatch, source, top_k, job_records, flags, base,
                                                  jobs, layout, columns <= kA16PerJobWaitColumns,
                                                  outputs, stream, phase);
            } else {
                launch_expert_pass_a16_nmma<H, I>(columns, dispatch, source, top_k, job_records,
                                                  flags, base, jobs, layout, outputs, stream,
                                                  phase);
            }
        };
        with_geometry(source.geometry, launch);
        return;
    }
    launch_expert_pass(x, dispatch, source, top_k, job_records, flags, base, jobs, layout.h_blocks, columns_out, outputs,
                       stream, phase);
}

// ------------------------------------------------------------------------------ CPU-served misses

// CTAs of cpu_wait_kernel: CTA c places the outputs of jobs c, c + kWaitCtas, ..., so the mapped
// reads of several jobs are in flight at once.
constexpr int kWaitCtas = offloaded_moe::kMaxCpuJobs < 8 ? offloaded_moe::kMaxCpuJobs : 8;

// One CTA picks the CPU jobs: of the call's M misses, want = min(cap, M - kept) of
// those with at most max_job_columns columns, the fewest-column ones first and, within a width, in
// job order; cap is max_jobs, or wide_jobs for calls of at least wide_from columns (prefill
// assist); the link keeps M / one_column_divisor in a one-column call (when set), else
// (M * wide_share) >> 8 in a call of at least wide_share_from columns, else (M * pcie_share) >> 8
// with a share, else M / pcie_divisor (none for 0).
// Each thread ranks its jobs among their width with warp ballots, so no thread walks the
// job list. The chosen jobs are marked in cpu_flags and listed in that order in call->job and the
// request. The x columns they read are published compacted, in column order (the request names
// them by compact index), or, by the fused route (Named), every column at its own index by the
// warps that route no column while the others route, then the request's sequence after a
// system-scope fence.
// The CPU plan of one call by the threads [0, kThreads) of a CTA: the plan kernel's whole CTA, or
// (Named) the first kThreads threads of the fused route kernel, which synchronize on a named barrier.
template <bool Named>
__device__ __forceinline__ void
cpu_plan_body(const MoeDispatch& dispatch, const MoeExpertSource& source,
              const bf16* __restrict__ x, int columns, int top_k, int max_jobs, int hidden,
              std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call,
              int* ssd_unserved_out = nullptr) {
    constexpr int kWidths    = offloaded_moe::kMaxCpuColumns;
    // A miss's category: its width w for an SSD-only expert (no host record, MoeExpertSource::
    // host_table), kWidths + w for one in host memory. SSD-only experts are chosen first (only the
    // CPU can serve them), then host-memory misses under the PCIe divisor rule; without a host table
    // every miss is in host memory and the choice is the width-ordered one alone.
    constexpr int kCats      = 2 * kWidths;
    constexpr int kMaskWords = offloaded_moe::kMaxCpuCallColumns / 32;
    __shared__ int width_misses[kCats + 1]; // eligible misses of each category
    __shared__ int warp_misses[kWarps][kCats + 1];
    __shared__ int take[kCats + 1], first_slot[kCats + 1], carry[kCats + 1];
    __shared__ unsigned used[kMaskWords];                                // x columns the chosen jobs read
    __shared__ short compact[offloaded_moe::kMaxCpuCallColumns];         // column -> compact index
    __shared__ short published[offloaded_moe::kMaxCpuXColumns];         // compact index -> column
    __shared__ int slot_first[offloaded_moe::kMaxCpuJobs];               // a chosen job's first dispatch entry
    __shared__ int misses, ssd_total, chosen, publish_count;
    const auto& channel = source.cpu;
    const int jobs      = min(*dispatch.job_count, max_jobs);
    const int max_width = channel.max_job_columns;
    const int cap = channel.wide_from > 0 && columns >= channel.wide_from ? channel.wide_jobs : channel.max_jobs;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int j = threadIdx.x; j < max_jobs; j += kThreads) { cpu_flags[j] = 0; }
    if (threadIdx.x <= kCats) {
        width_misses[threadIdx.x] = 0;
        carry[threadIdx.x]        = 0;
    }
    if (threadIdx.x < kMaskWords) { used[threadIdx.x] = 0; }
    if (threadIdx.x == 0) {
        misses    = 0;
        ssd_total = 0;
    }
    plan_barrier<Named>();
    // M counts every host-memory miss; only misses of at most max_width columns can be chosen.
    int own = 0, own_ssd = 0;
    for (int j = threadIdx.x; j < jobs; j += kThreads) {
        const int expert = dispatch.jobs[j];
        // A streamed record counts as resident: neither staged nor CPU-served.
        if (source.frames[expert] >= 0 || (source.prefetched != nullptr && source.prefetched[expert] >= 0)) { continue; }
        const int count = dispatch.offsets[expert + 1] - dispatch.offsets[expert];
        // Tail skip (MoeExpertSource::tail_skip_rank): a miss every column routes at slot >= R only is
        // flagged 2, which every route passes over like a CPU job, and is not counted as a miss. Experts
        // of more than kMaxColumns columns are kept (the wide route does not read the flags).
        if (source.tail_skip_rank > 0 && count <= moe::kMaxColumns) {
            const int first = dispatch.offsets[expert];
            bool tail       = true;
            for (int c = 0; c < count && tail; ++c) { tail = dispatch.entries[first + c] % top_k >= source.tail_skip_rank; }
            if (tail) {
                cpu_flags[j] = 2;
                continue;
            }
        }
        const bool ssd  = source.host_table != nullptr && source.host_table[expert] == nullptr;
        own += ssd ? 0 : 1;
        own_ssd += ssd ? 1 : 0;
        if (count <= max_width) { atomicAdd(&width_misses[(ssd ? 0 : kWidths) + count], 1); }
    }
    own     = __reduce_add_sync(0xFFFFFFFFU, own);
    own_ssd = __reduce_add_sync(0xFFFFFFFFU, own_ssd);
    if (lane == 0) {
        atomicAdd(&misses, own);
        atomicAdd(&ssd_total, own_ssd);
    }
    plan_barrier<Named>();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int w = 1; w <= kWidths; ++w) { // SSD-only, up to the cap
            first_slot[w] = n;
            take[w]       = min(width_misses[w], cap - n);
            n += take[w];
        }
        if (ssd_unserved_out != nullptr) { *ssd_unserved_out = ssd_total - n; }
        const int one     = channel.one_column_divisor_device != nullptr && columns == 1 ? *channel.one_column_divisor_device
                                                                                         : channel.one_column_divisor;
        // The link keeps M / one_column_divisor in a one-column call (when set), else (M * wide_share) >> 8 in a
        // call of at least wide_share_from columns, else (M * pcie_share) >> 8 with a share, else M / pcie_divisor
        // (none for 0).
        const bool by_one = columns == 1 && one > 0;
        const bool wide   = channel.wide_share_from > 0 && columns >= channel.wide_share_from;
        const int kept    = by_one                     ? misses / one
                            : wide                     ? (misses * channel.wide_share) >> 8
                            : channel.pcie_share > 0   ? (misses * channel.pcie_share) >> 8
                            : channel.pcie_divisor > 0 ? misses / channel.pcie_divisor
                                                       : 0;
        const int want    = min(cap - n, misses - kept);
        int m = 0;
        for (int w = 1; w <= kWidths; ++w) {
            first_slot[kWidths + w] = n + m;
            take[kWidths + w]       = min(width_misses[kWidths + w], want - m);
            m += take[kWidths + w];
        }
        chosen     = n + m;
        call->jobs = n + m;
    }
    plan_barrier<Named>();
    if (chosen == 0) {
        if (threadIdx.x == 0) { call->pending = 0; }
        return;
    }
    // Rank r of a width-w miss: earlier width-w misses in job order (earlier chunks, earlier warps,
    // lower lanes); it is chosen when r < take[w] and goes to slot first_slot[w] + r.
    for (int base = 0; base < jobs; base += kThreads) {
        const int j = base + threadIdx.x;
        int width = 0, cat = 0, expert = -1, first = 0;
        if (j < jobs) {
            expert = dispatch.jobs[j];
            if (source.frames[expert] < 0 && (source.prefetched == nullptr || source.prefetched[expert] < 0) &&
                cpu_flags[j] != 2) { // a skipped tail expert is not a miss to serve
                first           = dispatch.offsets[expert];
                const int count = dispatch.offsets[expert + 1] - first;
                width           = count <= max_width ? count : 0;
                const bool ssd  = source.host_table != nullptr && source.host_table[expert] == nullptr;
                cat             = width > 0 ? (ssd ? 0 : kWidths) + width : 0;
            }
        }
        int rank = 0;
#pragma unroll
        for (int c = 1; c <= kCats; ++c) {
            const unsigned ballot = __ballot_sync(0xFFFFFFFFU, cat == c);
            if (lane == 0) { warp_misses[warp][c] = __popc(ballot); }
            if (cat == c) { rank = __popc(ballot & ((1U << lane) - 1U)); }
        }
        plan_barrier<Named>();
        if (cat > 0) {
            rank += carry[cat];
            for (int v = 0; v < warp; ++v) { rank += warp_misses[v][cat]; }
            if (rank < take[cat]) {
                const int slot                = first_slot[cat] + rank;
                cpu_flags[j]                  = 1;
                call->job[slot]               = j;
                channel.request->expert[slot] = expert;
                channel.request->record[slot] =
                    source.host_table != nullptr ? reinterpret_cast<std::uint64_t>(source.host_table[expert]) : 0;
                channel.request->ncols[slot]  = width;
                slot_first[slot]              = first;
                for (int c = 0; c < width; ++c) {
                    const int column = dispatch.entries[first + c] / top_k;
                    atomicOr(&used[column / 32], 1U << (column % 32));
                }
            }
        }
        plan_barrier<Named>();
        if (threadIdx.x >= 1 && threadIdx.x <= kCats) {
            for (int v = 0; v < kWarps; ++v) { carry[threadIdx.x] += warp_misses[v][threadIdx.x]; }
        }
        plan_barrier<Named>();
    }
    if (threadIdx.x == 0) {
        int k = 0;
        for (int t = 0; t < columns; ++t) {
            if ((used[t / 32] >> (t % 32)) & 1U) {
                compact[t]     = static_cast<short>(k);
                published[k++] = static_cast<short>(t);
            }
        }
        publish_count           = k;
        channel.request->layer  = channel.layer;
        channel.request->jobs   = chosen;
        channel.request->tiered = source.host_table != nullptr ? 1 : 0;
    }
    plan_barrier<Named>();
    // Each chosen job's columns by compact index, and only the referenced columns copied to host.
    for (int i = threadIdx.x; i < chosen * offloaded_moe::kMaxCpuColumns; i += kThreads) {
        const int slot = i / offloaded_moe::kMaxCpuColumns, c = i % offloaded_moe::kMaxCpuColumns;
        if (c < channel.request->ncols[slot]) {
            channel.request->column[slot][c] = compact[dispatch.entries[slot_first[slot] + c] / top_k];
        }
    }
    const int kVectors = hidden * 2 / 16;
    const auto* src    = reinterpret_cast<const int4*>(x);
    auto* dst          = reinterpret_cast<int4*>(channel.x);
    for (int i = threadIdx.x; i < publish_count * kVectors; i += kThreads) {
        const int k = i / kVectors, v = i % kVectors;
        dst[static_cast<std::size_t>(k) * kVectors + v] = src[static_cast<std::size_t>(published[k]) * kVectors + v];
    }
    __threadfence_system();
    plan_barrier<Named>();
    if (threadIdx.x == 0) {
        // 0 means "nothing published" to the wait (CpuCall::pending): skip it when the counter wraps.
        std::uint32_t sequence = atomicAdd(channel.sequence, 1U) + 1U;
        if (sequence == 0) { sequence = atomicAdd(channel.sequence, 1U) + 1U; }
        *reinterpret_cast<volatile std::uint32_t*>(&channel.request->sequence) = sequence;
        __threadfence_system();
        call->pending = static_cast<std::int32_t>(sequence);
    }
}

__global__ void __launch_bounds__(kThreads)
    cpu_plan_kernel(MoeDispatch dispatch, MoeExpertSource source, const bf16* __restrict__ x,
                    int columns, int top_k, int max_jobs, int hidden,
                    std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call) {
    pdl::enter(); // launched as a programmatic dependent of the dispatch
    cpu_plan_body<false>(dispatch, source, x, columns, top_k, max_jobs, hidden, cpu_flags, call);
}

// route_dispatch_kernel followed by the CPU plan (and fetch plan when fetch-served) in CTA 0;
// when H > 0, CTAs 1 .. columns run x encoding in parallel (encode_x_acts for NVFP4, or
// ggml_encode_x_body when kGgml) and for NVFP4 CTA 0 clears job_ctas, so encoding, fetch fast-skip
// and host start finish in one kernel launch.
template <int H, int I, bool kNoaux, bool kGgml = false, bool kGgmlSums = false, bool kGgmlCoalesced = false>
__global__ void __launch_bounds__(kDispatchThreads)
    route_dispatch_plan_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                               float routed_scale, int experts, int columns, int top_k,
                               std::int32_t* __restrict__ ids, float* __restrict__ weights,
                               float* __restrict__ shared_gate, MoeDispatch dispatch,
                               std::int32_t* __restrict__ route_log, MoeExpertSource source,
                               const bf16* __restrict__ x, int max_jobs, int hidden,
                               std::int32_t* __restrict__ cpu_flags, CpuCall* __restrict__ call,
                               FetchCall* __restrict__ fetch_call, A16Act* __restrict__ acts,
                               std::int32_t* __restrict__ emax, std::uint32_t* __restrict__ job_ctas,
                               std::uint8_t* __restrict__ x_limbs) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t routed[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    __shared__ int ssd_unserved;
    constexpr int kEncodeThreads = H > 0 ? H / 16 : 32;
    __shared__ unsigned keys[kGgml ? kWarps : (kEncodeThreads / 32)];
    __shared__ int ggml_column_emax;
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    if constexpr (H > 0) {
        if (blockIdx.x > 0) {
            if constexpr (kGgml) {
                if (i >= kThreads) { return; }
                ggml_encode_x_body<moe::Nvfp4Geometry<H, I>, kGgmlSums, kGgmlCoalesced, true>(
                    static_cast<int>(blockIdx.x) - 1, x, x_limbs, emax, reinterpret_cast<std::int32_t*>(acts), keys,
                    ggml_column_emax);
                return;
            } else {
                if (i >= kEncodeThreads) { return; }
                const int t     = static_cast<int>(blockIdx.x) - 1, b = i;
                const auto* src = reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint16_t*>(x) +
                                                                 static_cast<std::size_t>(t) * H + 16 * b);
                const uint4 v0 = src[0], v1 = src[1];
                const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                const unsigned m        = __reduce_max_sync(0xFFFFFFFFU, a16_block_key(words));
                if (lane == 0) { keys[warp] = m; }
                asm volatile("bar.sync 1, %0;" ::"n"(kEncodeThreads) : "memory");
                unsigned k = 0;
#pragma unroll
                for (int w = 0; w < kEncodeThreads / 32; ++w) { k = max(k, keys[w]); }
                const int e = a16_column_exponent(k);
                acts[static_cast<std::size_t>(t) * kEncodeThreads + b] = a16_encode_block(words, e);
                if (b == 0) { emax[t] = e; }
                return;
            }
        }
        if constexpr (!kGgml) {
            for (int j = i; j < max_jobs; j += kDispatchThreads) { job_ctas[j] = 0U; }
        }
    }
    count[i] = 0;
    if (warp < columns) {
        int id;
        if constexpr (kNoaux) {
            id = noaux_route_column(logits, bias, experts, top_k, routed_scale, warp, ids, weights,
                                    shared_gate);
        } else {
            id = route_column(logits, experts, top_k, warp, ids, weights, shared_gate);
        }
        if (lane < top_k) { routed[warp * top_k + lane] = id; }
    }
    __syncthreads();
    const int entries = columns * top_k;
    dispatch_small(i < entries ? routed[i] : 0, entries, experts, dispatch, route_log, count, cursor, warp_totals);
    __syncthreads();
    if (i >= kThreads) { return; }
    cpu_plan_body<true>(dispatch, source, x, columns, top_k, max_jobs, hidden, cpu_flags, call, &ssd_unserved);
    if (fetch_call != nullptr) {
        if (ssd_unserved == 0) {
            if (i == 0) {
                fetch_call->pending = 0;
                fetch_call->count   = 0;
            }
        } else {
            fetch_plan_body<true>(dispatch, source, max_jobs, cpu_flags, call, fetch_call);
        }
    }
}

// A call that stages nothing (no staging slots, CPU or fetch channel, overlap or streamed ring) of
// an NVFP4 A16 bank: CTA 0 is route_dispatch_kernel followed by the stage kernel's record of every
// job (each read in place); CTA 1 + t is encode_x_acts_kernel's CTA of column t on its first
// kEncodeActsThreads threads. The same functions, so the same results, and moe_experts launches
// neither the encode nor the stage kernel.
template <int H, int I, bool kNoaux>
__global__ void __launch_bounds__(kDispatchThreads)
    route_dispatch_resolve_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                  float routed_scale, int experts, int columns, int top_k,
                                  std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                  float* __restrict__ shared_gate, MoeDispatch dispatch,
                                  std::int32_t* __restrict__ route_log, MoeExpertSource source,
                                  const bf16* __restrict__ x, int max_jobs,
                                  const std::uint8_t** __restrict__ job_records,
                                  A16Act* __restrict__ acts, std::int32_t* __restrict__ emax,
                                  std::uint32_t* __restrict__ job_ctas) {
    __shared__ std::int32_t count[kDispatchThreads];
    __shared__ std::int32_t cursor[kDispatchThreads];
    __shared__ std::int32_t routed[kDispatchThreads];
    __shared__ std::int32_t warp_totals[2][kDispatchThreads / 32];
    constexpr int kEncodeThreads = H / 16; // one 16-element block per encoding thread
    __shared__ unsigned keys[kEncodeThreads / 32];
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int i = threadIdx.x, warp = i / 32, lane = i % 32;
    if (blockIdx.x > 0) {
        if (i >= kEncodeThreads) { return; }
        const int t = static_cast<int>(blockIdx.x) - 1, b = i;
        const auto* src = reinterpret_cast<const uint4*>(reinterpret_cast<const std::uint16_t*>(x) +
                                                         static_cast<std::size_t>(t) * H + 16 * b);
        const uint4 v0 = src[0], v1 = src[1];
        const unsigned words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const unsigned m = __reduce_max_sync(0xFFFFFFFFU, a16_block_key(words));
        if (lane == 0) { keys[warp] = m; }
        asm volatile("bar.sync 1, %0;" ::"n"(kEncodeThreads) : "memory");
        unsigned k = 0;
#pragma unroll
        for (int w = 0; w < kEncodeThreads / 32; ++w) { k = max(k, keys[w]); }
        const int e = a16_column_exponent(k);
        acts[static_cast<std::size_t>(t) * kEncodeThreads + b] = a16_encode_block(words, e);
        if (b == 0) { emax[t] = e; }
        return;
    }
    count[i] = 0;
    // The dp4a pass's per-job gate/up CTA counts, cleared once per call (CTA 0, before the pass).
    for (int j = i; j < max_jobs; j += kDispatchThreads) { job_ctas[j] = 0U; }
    // Thread e reads expert e's frame and slot while the warps route.
    const int frame = i < experts ? source.frames[i] : -1;
    const int slot  = i < experts && source.prefetched != nullptr ? source.prefetched[i] : -1;
    if (warp < columns) {
        int id;
        if constexpr (kNoaux) {
            id = noaux_route_column(logits, bias, experts, top_k, routed_scale, warp, ids, weights,
                                    shared_gate);
        } else {
            id = route_column(logits, experts, top_k, warp, ids, weights, shared_gate);
        }
        if (lane < top_k) { routed[warp * top_k + lane] = id; }
    }
    __syncthreads();
    const int entries = columns * top_k;
    // The thread of each used expert records its job (job j is the j-th used expert in id order).
    const int job = dispatch_small(i < entries ? routed[i] : 0, entries, experts, dispatch, route_log, count, cursor,
                                   warp_totals);
    if (job >= 0 && job < max_jobs) {
        bool miss;
        job_records[job] = in_place_record_at(source, i, frame, slot, miss);
    }
}
static_assert(kEncodeActsThreads % 32 == 0 && kEncodeActsThreads <= kDispatchThreads);

// CTAs that warm the source's L2 spans after the waiting CTAs (design §8.6).
constexpr int kWarmCtas  = 8;
constexpr int kWarmPiece = 16384; // bytes per prefetch instruction

// CTA w of kWarmCtas: prefetches its 1/kWarmCtas share of the concatenated spans into L2, one piece
// per thread per step. Prefetches are hints: no result depends on them.
__device__ void warm_l2(const MoeL2Warm& warm, int w) {
    std::size_t total = 0;
#pragma unroll
    for (int i = 0; i < MoeL2Warm::kSpans; ++i) { total += warm.bytes[i] / 16 * 16; }
    const std::size_t share = (total / kWarmCtas + 15) / 16 * 16;
    const std::size_t begin = share * static_cast<std::size_t>(w);
    const std::size_t end   = begin + share < total ? begin + share : total;
    for (std::size_t at = begin + static_cast<std::size_t>(threadIdx.x) * kWarmPiece; at < end;
         at += static_cast<std::size_t>(blockDim.x) * kWarmPiece) {
        // Locate the span holding byte `at` of the concatenation; a piece never crosses a span.
        std::size_t offset = at;
        int span           = 0;
        while (span < MoeL2Warm::kSpans && offset >= warm.bytes[span] / 16 * 16) {
            offset -= warm.bytes[span] / 16 * 16;
            ++span;
        }
        if (span == MoeL2Warm::kSpans) { break; }
        const std::size_t left  = warm.bytes[span] / 16 * 16 - offset;
        std::size_t piece = end - at < static_cast<std::size_t>(kWarmPiece) ? end - at : static_cast<std::size_t>(kWarmPiece);
        piece             = piece < left ? piece : left;
        const auto* address = static_cast<const std::uint8_t*>(warm.ptr[span]) + offset;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(address), "r"(static_cast<unsigned>(piece))
                     : "memory");
    }
}

// Tail skip (MoeExpertSource::tail_skip_rank): no route writes a skipped expert's outputs, so they are
// zeroed for the combine. CTA b clears the entries of jobs b, b + gridDim.x, ... flagged 2.
__global__ void __launch_bounds__(kThreads)
    tail_zero_kernel(MoeDispatch dispatch, int max_jobs, const std::int32_t* __restrict__ cpu_flags, int hidden,
                     bf16* __restrict__ outputs) {
    const int jobs    = min(*dispatch.job_count, max_jobs);
    const int vectors = hidden * 2 / 16; // 16-byte vectors per column
    auto* out         = reinterpret_cast<int4*>(outputs);
    for (int j = static_cast<int>(blockIdx.x); j < jobs; j += static_cast<int>(gridDim.x)) {
        if (cpu_flags[j] != 2) { continue; }
        const int expert = dispatch.jobs[j];
        const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
        for (int i = threadIdx.x; i < count * vectors; i += blockDim.x) {
            out[static_cast<std::size_t>(dispatch.entries[first + i / vectors]) * vectors + i % vectors] =
                make_int4(0, 0, 0, 0);
        }
    }
}

// kWaitCtas (+ kWarmCtas) CTAs: each waiting CTA with jobs to place waits for the host's answer to
// this call's request, then places the outputs of jobs blockIdx.x, blockIdx.x + kWaitCtas, ...; the
// warming CTAs prefetch the source's L2 spans while the host works.
__global__ void __launch_bounds__(kThreads)
    cpu_wait_kernel(MoeDispatch dispatch, MoeExpertSource source, const CpuCall* __restrict__ call, int hidden,
                    bf16* __restrict__ outputs) {
    constexpr int kJobsPerCta = (offloaded_moe::kMaxCpuJobs + kWaitCtas - 1) / kWaitCtas;
    constexpr int kSlots      = kJobsPerCta * offloaded_moe::kMaxCpuColumns;
    __shared__ int entries[kSlots];
    const auto sequence = static_cast<std::uint32_t>(call->pending);
    const int n         = call->jobs;
    if (static_cast<int>(blockIdx.x) >= kWaitCtas) {
        if (sequence != 0) { warm_l2(source.l2_warm, static_cast<int>(blockIdx.x) - kWaitCtas); }
        return;
    }
    if (sequence == 0 || static_cast<int>(blockIdx.x) >= n) { return; }
    __shared__ bool silent;
    if (threadIdx.x == 0) {
        // The wait lasts while the host's heartbeat changes (an SSD-served job may take seconds);
        // without a heartbeat it is bounded at 2 s. A silent host fails the call through its error
        // word (unreported without one), never a trap: that would lose the context.
        const auto* done  = reinterpret_cast<const volatile std::uint32_t*>(source.cpu.done);
        const auto* beat  = reinterpret_cast<const volatile std::uint32_t*>(source.cpu.heartbeat);
        std::uint32_t seen = beat != nullptr ? *beat : 0;
        std::uint64_t since = global_ns();
        const std::uint64_t limit = beat != nullptr ? source.heartbeat_timeout_ns : 2000000000ULL;
        silent = false;
        while (*done != sequence) {
            const std::uint64_t now = global_ns();
            if (beat != nullptr && *beat != seen) {
                seen  = *beat;
                since = now;
            } else if (now - since > limit) {
                report_error(source, offloaded_moe::kErrorHostSilent);
                silent = true;
                break;
            }
            __nanosleep(200);
        }
        __threadfence_system();
        if (!silent && blockIdx.x == 0 && source.cpu.status != nullptr) {
            const std::uint32_t status = *reinterpret_cast<const volatile std::uint32_t*>(source.cpu.status);
            if (status != 0) { report_error(source, status); }
        }
    }
    __syncthreads();
    if (silent) { return; }
    // Local job k is job blockIdx.x + k * gridDim.x; local slot k * kMaxCpuColumns + c holds the
    // output entry of its column c (-1: unused), as slot i * kMaxCpuColumns + c of y does for job i.
    for (int s = threadIdx.x; s < kSlots; s += blockDim.x) { entries[s] = -1; }
    __syncthreads();
    const int mine = (n - 1 - static_cast<int>(blockIdx.x)) / kWaitCtas + 1;
    if (threadIdx.x < mine) {
        const int k      = threadIdx.x;
        const int expert = dispatch.jobs[call->job[blockIdx.x + k * kWaitCtas]];
        const int first = dispatch.offsets[expert], count = dispatch.offsets[expert + 1] - first;
        for (int c = 0; c < count; ++c) { entries[k * offloaded_moe::kMaxCpuColumns + c] = dispatch.entries[first + c]; }
    }
    __syncthreads();
    // The copy issues each thread's loads from mapped memory in batches before storing them, so a
    // batch costs one PCIe round trip rather than one per load. .cv loads: y is rewritten by every
    // layer's request.
    constexpr int kBatch = 8;
    const int vectors    = hidden * 2 / 16; // 16-byte vectors per column
    const int items      = mine * offloaded_moe::kMaxCpuColumns * vectors;
    const auto* y        = reinterpret_cast<const int4*>(source.cpu.y);
    auto* out            = reinterpret_cast<int4*>(outputs);
    const auto y_item    = [&](int item) {
        const int slot = item / vectors, k = slot / offloaded_moe::kMaxCpuColumns;
        const int job  = static_cast<int>(blockIdx.x) + k * kWaitCtas;
        return (static_cast<std::size_t>(job) * offloaded_moe::kMaxCpuColumns + slot % offloaded_moe::kMaxCpuColumns) *
                   vectors + item % vectors;
    };
    for (int base = threadIdx.x; base < items; base += kBatch * blockDim.x) {
        int4 loaded[kBatch];
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int item = base + b * blockDim.x;
            if (item < items && entries[item / vectors] >= 0) { loaded[b] = __ldcv(y + y_item(item)); }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
            const int item = base + b * blockDim.x;
            if (item >= items) { continue; }
            const int entry = entries[item / vectors];
            if (entry >= 0) { out[static_cast<std::size_t>(entry) * vectors + item % vectors] = loaded[b]; }
        }
    }
}

// --------------------------------------------------------------------------------------- combine

__global__ void combine_kernel(const bf16* __restrict__ outputs, const float* __restrict__ weights,
                               const float* __restrict__ shared_gate, const bf16* __restrict__ shared,
                               int hidden, int top_k, int columns, bf16* __restrict__ y) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    float sum = 0.0F;
    for (int k = 0; k < top_k; ++k) { // fixed rank order: placement-invariant
        sum += weights[static_cast<std::size_t>(t) * top_k + k] *
               __bfloat162float(outputs[(static_cast<std::size_t>(t) * top_k + k) * hidden + d]);
    }
    sum += shared_gate[t] * __bfloat162float(shared[static_cast<std::size_t>(t) * hidden + d]);
    y[static_cast<std::size_t>(t) * hidden + d] = __float2bfloat16_rn(sum);
}

// combine_kernel's y, kept in a register, injected into the residual streams as
// hyper_connection_inject does: residual[s*H+d,t] = bf16(residual + inject[s,t] * y[d,t]).
__global__ void combine_inject_kernel(const bf16* __restrict__ outputs, const float* __restrict__ weights,
                                      const float* __restrict__ shared_gate, const bf16* __restrict__ shared,
                                      const float* __restrict__ inject, int hidden, int top_k, int streams,
                                      int columns, bf16* __restrict__ residual) {
    // A programmatic dependent; its small grid lets the next mixer launch and fetch its weights at once.
    pdl::enter();
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= hidden || t >= columns) { return; }
    // Every load is issued before the sums use any (one L2 round trip, not one per expert).
    constexpr int kMaxTopK = 16, kMaxStreams = 4;
    float w[kMaxTopK], o[kMaxTopK];
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) {
            w[k] = weights[static_cast<std::size_t>(t) * top_k + k];
            o[k] = __bfloat162float(outputs[(static_cast<std::size_t>(t) * top_k + k) * hidden + d]);
        }
    }
    const float gate        = shared_gate[t];
    const float own         = __bfloat162float(shared[static_cast<std::size_t>(t) * hidden + d]);
    const std::size_t width = static_cast<std::size_t>(streams) * hidden;
    float a[kMaxStreams], r[kMaxStreams];
#pragma unroll
    for (int s = 0; s < kMaxStreams; ++s) {
        if (s < streams) {
            a[s] = inject[static_cast<std::size_t>(t) * streams + s];
            r[s] = __bfloat162float(residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d]);
        }
    }
    float sum = 0.0F;
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) { // fixed rank order: placement-invariant
        if (k < top_k) { sum += w[k] * o[k]; }
    }
    sum += gate * own;
    const float v = __bfloat162float(__float2bfloat16_rn(sum));
#pragma unroll
    for (int s = 0; s < kMaxStreams; ++s) {
        if (s < streams) {
            residual[static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden + d] =
                __float2bfloat16_rn(r[s] + a[s] * v);
        }
    }
}

} // namespace

void moe_route(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, cudaStream_t stream) {
    require(contiguous(logits, DType::FP32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits and I32/FP32 outputs");
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "route output shapes disagree");
    const int warps_per_block = kThreads / 32;
    CUDA_CHECK(pdl::launch_consumer({dim3((columns + warps_per_block - 1) / warps_per_block), dim3(kThreads), 0, stream},
                                    route_kernel, static_cast<const float*>(logits.data), experts, columns,
                                    static_cast<int>(top_k), static_cast<std::int32_t*>(routing.ids.data),
                                    static_cast<float*>(routing.weights.data),
                                    static_cast<float*>(routing.shared_gate.data)));
}

std::size_t moe_dispatch_bytes(std::int32_t experts, std::int32_t entries) {
    const std::size_t words = static_cast<std::size_t>(experts) * 4 + 1 + 1 + static_cast<std::size_t>(entries);
    return (words * sizeof(std::int32_t) + 255) / 256 * 256;
}

MoeDispatch carve_moe_dispatch(void* base, std::int32_t experts, std::int32_t entries) {
    auto* p = static_cast<std::int32_t*>(base);
    MoeDispatch out;
    out.counts    = p;
    out.offsets   = out.counts + experts;
    out.cursor    = out.offsets + experts + 1;
    out.jobs      = out.cursor + experts;
    out.job_count = out.jobs + experts;
    out.entries   = out.job_count + 1;
    (void)entries;
    return out;
}

void moe_dispatch(const MoeRouting& routing, std::int32_t experts, MoeDispatch& dispatch,
                  std::int32_t* route_log, cudaStream_t stream) {
    require(experts > 0 && experts <= kDispatchThreads, "dispatch supports up to 1024 experts");
    const int entries = static_cast<int>(routing.ids.numel());
    const auto* ids   = static_cast<const std::int32_t*>(routing.ids.data);
    if (entries <= kDispatchThreads) {
        // Decode and verification widths (k * T <= 1024): one kernel and no memset node.
        CUDA_CHECK(pdl::launch_consumer({dim3(1), dim3(kDispatchThreads), 0, stream}, dispatch_small_kernel, ids,
                                        entries, experts, dispatch, route_log));
        return;
    }
    require(cudaMemsetAsync(dispatch.counts, 0, sizeof(std::int32_t) * experts, stream) == cudaSuccess,
            "dispatch could not clear its counts");
    count_kernel<<<(entries + kThreads - 1) / kThreads, kThreads, 0, stream>>>(ids, entries, dispatch.counts,
                                                                                route_log);
    check_launch("count");
    scan_kernel<<<1, kDispatchThreads, 0, stream>>>(dispatch.counts, experts, dispatch.offsets, dispatch.cursor,
                                                    dispatch.jobs, dispatch.job_count);
    check_launch("scan");
    scatter_kernel<<<(entries + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        ids, entries, dispatch.cursor, dispatch.entries);
    check_launch("scatter");
}

void moe_route_dispatch(const Tensor& logits, std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                        std::int32_t* route_log, cudaStream_t stream) {
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    if (columns > kRouteDispatchColumns || static_cast<std::int64_t>(columns) * top_k > kDispatchThreads) {
        moe_route(logits, top_k, routing, stream);
        moe_dispatch(routing, experts, dispatch, route_log, stream);
        return;
    }
    require(contiguous(logits, DType::FP32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits and I32/FP32 outputs");
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "route output shapes disagree");
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(1), dim3(kDispatchThreads), 0, stream}, route_dispatch_kernel<false>,
        static_cast<const float*>(logits.data), nullptr, 0.0F, experts, columns,
        static_cast<int>(top_k), static_cast<std::int32_t*>(routing.ids.data),
        static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data),
        dispatch, route_log));
}

// The noaux_tc route's checks: FP32 [E, T] logits (no shared-gate row), FP32 [E] bias.
void require_noaux_route(const Tensor& logits, const Tensor& bias, std::int32_t top_k,
                         const MoeRouting& routing, int experts, int columns) {
    require(contiguous(logits, DType::FP32) && contiguous(bias, DType::FP32) &&
                contiguous(routing.ids, DType::I32) && contiguous(routing.weights, DType::FP32) &&
                contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits, bias and I32/FP32 outputs");
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts &&
                columns > 0,
            "route supports up to 512 experts and top-16");
    require(bias.numel() == experts, "route bias must be FP32 [E]");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns &&
                routing.weights.ne[0] == top_k && routing.weights.ne[1] == columns &&
                routing.shared_gate.numel() == columns,
            "route output shapes disagree");
}

void moe_route_noaux_tc(const Tensor& logits, const Tensor& bias, float routed_scale,
                        std::int32_t top_k, MoeRouting& routing, cudaStream_t stream) {
    const int experts = logits.ne[0], columns = logits.ne[1];
    require_noaux_route(logits, bias, top_k, routing, experts, columns);
    const int warps_per_block = kThreads / 32;
    CUDA_CHECK(pdl::launch_consumer(
        {dim3((columns + warps_per_block - 1) / warps_per_block), dim3(kThreads), 0, stream},
        noaux_route_kernel, static_cast<const float*>(logits.data),
        static_cast<const float*>(bias.data), routed_scale, experts, columns,
        static_cast<int>(top_k), static_cast<std::int32_t*>(routing.ids.data),
        static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data)));
}

void moe_route_dispatch_noaux_tc(const Tensor& logits, const Tensor& bias, float routed_scale,
                                 std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                                 std::int32_t* route_log, cudaStream_t stream) {
    const int experts = logits.ne[0], columns = logits.ne[1];
    if (columns > kRouteDispatchColumns ||
        static_cast<std::int64_t>(columns) * top_k > kDispatchThreads) {
        moe_route_noaux_tc(logits, bias, routed_scale, top_k, routing, stream);
        moe_dispatch(routing, experts, dispatch, route_log, stream);
        return;
    }
    require_noaux_route(logits, bias, top_k, routing, experts, columns);
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(1), dim3(kDispatchThreads), 0, stream}, route_dispatch_kernel<true>,
        static_cast<const float*>(logits.data), static_cast<const float*>(bias.data), routed_scale,
        experts, columns, static_cast<int>(top_k), static_cast<std::int32_t*>(routing.ids.data),
        static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data),
        dispatch, route_log));
}

std::size_t moe_experts_workspace_bytes(std::int32_t max_jobs, std::int32_t entries,
                                        std::int32_t columns, moe::ExpertActivation activation,
                                        moe::WideA16 wide_a16, const moe::Geometry& geometry) {
    return moe::wide::experts_workspace_bytes(max_jobs, entries, columns, activation, wide_a16,
                                              geometry);
}

namespace {

constexpr std::size_t kFetchCallOffset = (sizeof(CpuCall) + 63) / 64 * 64;
static_assert(kFetchCallOffset + sizeof(FetchCall) <= moe::wide::kCpuCallBytes,
              "the workspace reserves kCpuCallBytes for a call's CPU and fetch bookkeeping");

// The CPU bookkeeping of a call in its workspace.
CpuCall* cpu_call_of(void* workspace, const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                     std::int32_t entries, std::int32_t** flags) {
    const auto layout = moe::wide::carve_experts_workspace(
        workspace, max_jobs, entries, x.ne[1], source.activation, source.wide_a16, source.geometry);
    if (flags != nullptr) { *flags = layout.cpu_flags; }
    return static_cast<CpuCall*>(layout.cpu_call);
}

// The fetch bookkeeping of a call in its workspace, after the CPU's.
FetchCall* fetch_call_of(void* workspace, const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                         std::int32_t entries) {
    const auto layout = moe::wide::carve_experts_workspace(
        workspace, max_jobs, entries, x.ne[1], source.activation, source.wide_a16, source.geometry);
    return reinterpret_cast<FetchCall*>(static_cast<std::byte*>(layout.cpu_call) + kFetchCallOffset);
}

bool cpu_served(const Tensor& x, const MoeExpertSource& source) {
    return source.cpu.max_jobs > 0 && x.ne[1] <= source.cpu.max_columns;
}

void require_cpu_channel(const Tensor& x, const MoeExpertSource& source) {
    require(source.cpu.request != nullptr && source.cpu.x != nullptr && source.cpu.y != nullptr &&
                source.cpu.done != nullptr && source.cpu.sequence != nullptr &&
                source.cpu.max_jobs <= offloaded_moe::kMaxCpuJobs && source.cpu.wide_jobs >= 0 &&
                source.cpu.wide_jobs <= offloaded_moe::kMaxCpuJobs &&
                source.cpu.max_columns <= offloaded_moe::kMaxCpuCallColumns && source.cpu.max_job_columns >= 1 &&
                source.cpu.max_job_columns <= offloaded_moe::kMaxCpuColumns &&
                reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(source.cpu.x) % 16 == 0,
            "CPU channel is incomplete");
}

bool fetch_served(const MoeExpertSource& source) { return source.fetch.request != nullptr; }

// A call that stages nothing and reads every record where it lies, of an NVFP4 A16 bank (the
// in-place route plan's calls).
bool in_place_call(const Tensor& x, const MoeExpertSource& source) {
    return source.staging_slots == 0 && !cpu_served(x, source) && !fetch_served(source) &&
           source.overlap_stream == nullptr && source.prefetched == nullptr && !ggml_bank(source) &&
           source.activation == moe::ExpertActivation::kA16;
}

// A non-default ggml bank on WideA16::kGgmlBf16 runs every active non-CPU job of a wide call
// (at least kGgmlBf16AllJobsMinColumns columns) through its BF16 decode tiles directly from BF16 x
// (no limb encoding, no narrow dp4a pass, no exact-tile plan).
bool ggml_bf16_all_jobs(std::int64_t columns, const MoeExpertSource& source) {
    return ggml_bank(source) && source.geometry.hidden != moe::kDefaultGeometry.hidden &&
           columns >= kGgmlBf16AllJobsMinColumns && source.wide_a16 == moe::WideA16::kGgmlBf16;
}

// A non-default NVFP4 bank on WideA16::kA4Residual likewise routes every active non-CPU job of a
// wide call (at least kA4ResidualAllJobsMinColumns columns) through the residual A4 tiles.
bool a4_residual_all_jobs(std::int64_t columns, const MoeExpertSource& source) {
    return !ggml_bank(source) &&
           moe::wide::a4_residual_all_jobs(static_cast<std::int32_t>(columns), source.activation,
                                           source.wide_a16, source.geometry);
}

// The call's routing-independent preparation (its activation encoding), which needs neither the
// dispatch nor the CPU plan: every token's x encoded once per call - an NVFP4 A16 call of at most
// kA16RowsMaxColumns columns as the dp4a rows kernels' A16Act rows, a wider one as the wide route's
// limb rows with the jobs' gate/up CTA counts (the tensor-core narrow kernels), a ggml bank's call
// in its limb layout. Every A16 call needs one except the in-place route plan's (a call of the
// fused route's width whose source stages nothing and serves no miss: its fused kernel is the
// encoding) and non-default all-jobs wide fast paths.
bool cpu_plan_encodes_x(const Tensor& x, const MoeExpertSource& source) {
    if (source.activation != moe::ExpertActivation::kA16 || x.ne[0] != source.geometry.hidden ||
        moe::registered_geometry(source.geometry.hidden, source.geometry.intermediate, source.geometry.swiglu_limit) ==
            nullptr) {
        return false;
    }
    if (!ggml_bank(source)) { return reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0; }
    const QType gu  = source.ggml.gate_up_format;
    const bool sums = gu == QType::GGML_Q4_K || gu == QType::GGML_Q2_K;
    return x.ne[1] <= moe::kMaxColumns &&
           !(source.geometry.hidden == moe::kDefaultGeometry.hidden && sums);
}

template <bool kNoaux>
void launch_route_dispatch_plan(const float* logits, const float* bias, float routed_scale, int experts, int columns,
                                int top_k, MoeRouting& routing, MoeDispatch& dispatch, std::int32_t* route_log,
                                const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                                void* workspace, const Tensor& outputs, std::int32_t* cpu_flags, CpuCall* cpu_call,
                                FetchCall* fetch_call, cudaStream_t stream) {
    if (!cpu_plan_encodes_x(x, source)) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(1), dim3(kDispatchThreads), 0, stream}, route_dispatch_plan_kernel<0, 0, kNoaux>, logits, bias,
            routed_scale, experts, columns, top_k, static_cast<std::int32_t*>(routing.ids.data),
            static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data), dispatch,
            route_log, source, static_cast<const bf16*>(x.data), static_cast<int>(max_jobs),
            static_cast<int>(source.geometry.hidden), cpu_flags, cpu_call, fetch_call, nullptr, nullptr, nullptr,
            nullptr));
        return;
    }
    const auto layout =
        moe::wide::carve_experts_workspace(workspace, max_jobs, outputs.ne[1], x.ne[1], source.activation,
                                           source.wide_a16, source.geometry);
    if (!ggml_bank(source)) {
        with_geometry(source.geometry, [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(1 + columns), dim3(kDispatchThreads), 0, stream}, route_dispatch_plan_kernel<H, I, kNoaux>,
                logits, bias, routed_scale, experts, columns, top_k, static_cast<std::int32_t*>(routing.ids.data),
                static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data), dispatch,
                route_log, source, static_cast<const bf16*>(x.data), static_cast<int>(max_jobs),
                static_cast<int>(source.geometry.hidden), cpu_flags, cpu_call, fetch_call,
                reinterpret_cast<A16Act*>(layout.x_acts), layout.x_acts_emax, layout.job_ctas, nullptr));
        });
        return;
    }
    const QType gu         = source.ggml.gate_up_format;
    const bool sums        = gu == QType::GGML_Q4_K || gu == QType::GGML_Q2_K;
    const bool fast_kquant = gu == QType::GGML_Q3_K || gu == QType::GGML_Q2_K || gu == QType::GGML_Q4_K;
    const auto launch_ggml = [&](auto geometry, auto with_sums, auto with_coalesced) {
        constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(1 + columns), dim3(kDispatchThreads), 0, stream},
            route_dispatch_plan_kernel<H, I, kNoaux, true, decltype(with_sums)::value, decltype(with_coalesced)::value>,
            logits, bias, routed_scale, experts, columns, top_k, static_cast<std::int32_t*>(routing.ids.data),
            static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data), dispatch,
            route_log, source, static_cast<const bf16*>(x.data), static_cast<int>(max_jobs),
            static_cast<int>(source.geometry.hidden), cpu_flags, cpu_call, fetch_call,
            reinterpret_cast<A16Act*>(layout.x_acts), layout.x_emax, nullptr, layout.x_limbs));
    };
    with_geometry(source.geometry, [&](auto geometry) {
        if constexpr (decltype(geometry)::kHidden != 4096) {
            launch_ggml(geometry, std::false_type{}, std::false_type{});
        } else if (sums && fast_kquant) {
            launch_ggml(geometry, std::true_type{}, std::true_type{});
        } else if (fast_kquant) {
            launch_ggml(geometry, std::false_type{}, std::true_type{});
        } else {
            launch_ggml(geometry, std::false_type{}, std::false_type{});
        }
    });
}

bool needs_prepare(const Tensor& x, const MoeExpertSource& source, std::int32_t top_k) {
    if (source.activation != moe::ExpertActivation::kA16) { return false; }
    if (ggml_bf16_all_jobs(x.ne[1], source) || a4_residual_all_jobs(x.ne[1], source)) { return false; }
    const std::int64_t columns = x.ne[1];
    const bool fused = columns <= kRouteDispatchColumns && columns * top_k <= kDispatchThreads;
    if (fused && (in_place_call(x, source) || (cpu_served(x, source) && cpu_plan_encodes_x(x, source)))) {
        return false;
    }
    return true;
}

void prepare_x(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
               const moe::wide::ExpertsWorkspace& layout, cudaStream_t stream) {
    if (ggml_bank(source)) {
        launch_encode_x_ggml(x, source, layout, stream);
    } else if (x.ne[1] <= static_cast<std::int64_t>(kA16RowsMaxColumns)) {
        with_geometry(source.geometry, [&](auto geometry) {
            launch_encode_x_acts<decltype(geometry)::kHidden, decltype(geometry)::kIntermediate>(
                x, max_jobs, layout, stream);
        });
    } else {
        with_geometry(source.geometry, [&](auto geometry) {
            launch_prepare_a16_nmma<decltype(geometry)::kHidden, decltype(geometry)::kIntermediate>(
                x, static_cast<int>(max_jobs), layout, stream);
        });
    }
}

void require_route_outputs(const Tensor& logits, std::int32_t top_k, const MoeRouting& routing, int experts,
                           int columns) {
    require(contiguous(logits, DType::FP32) && contiguous(routing.ids, DType::I32) &&
                contiguous(routing.weights, DType::FP32) && contiguous(routing.shared_gate, DType::FP32),
            "route requires contiguous FP32 logits and I32/FP32 outputs");
    require(experts > 0 && experts <= 512 && top_k > 0 && top_k <= 16 && top_k <= experts && columns > 0,
            "route supports up to 512 experts and top-16");
    require(routing.ids.ne[0] == top_k && routing.ids.ne[1] == columns && routing.weights.ne[0] == top_k &&
                routing.weights.ne[1] == columns && routing.shared_gate.numel() == columns,
            "route output shapes disagree");
}

} // namespace

bool moe_experts_prepares(const Tensor& x, const MoeExpertSource& source, std::int32_t top_k,
                          std::int32_t max_jobs, void* workspace, const Tensor& outputs) {
    (void)max_jobs;
    (void)workspace;
    (void)outputs;
    return needs_prepare(x, source, top_k);
}

void moe_experts_prepare(const Tensor& x, const MoeExpertSource& source, std::int32_t top_k, std::int32_t max_jobs,
                         void* workspace, const Tensor& outputs, cudaStream_t stream) {
    require(contiguous(x, DType::BF16) && contiguous(outputs, DType::BF16) && max_jobs > 0,
            "experts prepare needs BF16 x and outputs and jobs");
    if (!needs_prepare(x, source, top_k)) { return; }
    const auto layout =
        moe::wide::carve_experts_workspace(workspace, max_jobs, outputs.ne[1], x.ne[1],
                                           source.activation, source.wide_a16, source.geometry);
    prepare_x(x, source, max_jobs, layout, stream);
}

MoeRoutePlan moe_route_dispatch_plan(const Tensor& logits, std::int32_t top_k, MoeRouting& routing,
                                     MoeDispatch& dispatch, std::int32_t* route_log, const Tensor& x,
                                     const MoeExpertSource& source, std::int32_t max_jobs, void* workspace,
                                     const Tensor& outputs, cudaStream_t stream) {
    const int experts = logits.ne[0] - 1, columns = logits.ne[1];
    const bool small  = columns <= kRouteDispatchColumns && static_cast<std::int64_t>(columns) * top_k <= kDispatchThreads;
    if (small && in_place_call(x, source)) {
        require_route_outputs(logits, top_k, routing, experts, columns);
        require(contiguous(x, DType::BF16) && x.ne[0] == source.geometry.hidden &&
                    x.ne[1] == columns && max_jobs > 0 && max_jobs <= 65535 &&
                    reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0,
                "route plan needs the experts' BF16 x and a job capacity");
        const auto layout =
            moe::wide::carve_experts_workspace(workspace, max_jobs, outputs.ne[1], x.ne[1],
                                               source.activation, source.wide_a16, source.geometry);
        const auto launch = [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(1 + columns), dim3(kDispatchThreads), 0, stream},
                route_dispatch_resolve_kernel<H, I, false>, static_cast<const float*>(logits.data),
                nullptr, 0.0F, experts, columns, static_cast<int>(top_k),
                static_cast<std::int32_t*>(routing.ids.data),
                static_cast<float*>(routing.weights.data),
                static_cast<float*>(routing.shared_gate.data), dispatch, route_log, source,
                static_cast<const bf16*>(x.data), static_cast<int>(max_jobs), layout.job_records,
                reinterpret_cast<A16Act*>(layout.x_acts), layout.x_acts_emax, layout.job_ctas));
        };
        with_geometry(source.geometry, launch);
        return MoeRoutePlan::InPlace;
    }
    if (!cpu_served(x, source) || !small) {
        moe_route_dispatch(logits, top_k, routing, dispatch, route_log, stream);
        return MoeRoutePlan::None;
    }
    require_route_outputs(logits, top_k, routing, experts, columns);
    require(contiguous(x, DType::BF16) && x.ne[1] == columns && max_jobs > 0 && max_jobs <= 65535,
            "route plan needs the experts' BF16 x and a job capacity");
    require_cpu_channel(x, source);
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    FetchCall* fetch_call   = fetch_served(source) && source.staging_slots > 0 && max_jobs <= offloaded_moe::kMaxFetch
                                  ? fetch_call_of(workspace, x, source, max_jobs, outputs.ne[1])
                                  : nullptr;
    launch_route_dispatch_plan<false>(static_cast<const float*>(logits.data), nullptr, 0.0F, experts, columns,
                                      static_cast<int>(top_k), routing, dispatch, route_log, x, source, max_jobs,
                                      workspace, outputs, cpu_flags, cpu_call, fetch_call, stream);
    return MoeRoutePlan::Cpu;
}

MoeRoutePlan moe_route_dispatch_plan_noaux_tc(const Tensor& logits, const Tensor& bias,
                                              float routed_scale, std::int32_t top_k,
                                              MoeRouting& routing, MoeDispatch& dispatch,
                                              std::int32_t* route_log, const Tensor& x,
                                              const MoeExpertSource& source, std::int32_t max_jobs,
                                              void* workspace, const Tensor& outputs,
                                              cudaStream_t stream) {
    const int experts = logits.ne[0], columns = logits.ne[1];
    const bool small = columns <= kRouteDispatchColumns &&
                       static_cast<std::int64_t>(columns) * top_k <= kDispatchThreads;
    if (small && in_place_call(x, source)) {
        require_noaux_route(logits, bias, top_k, routing, experts, columns);
        require(contiguous(x, DType::BF16) && x.ne[0] == source.geometry.hidden &&
                    x.ne[1] == columns && max_jobs > 0 && max_jobs <= 65535 &&
                    reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0,
                "route plan needs the experts' BF16 x and a job capacity");
        const auto layout =
            moe::wide::carve_experts_workspace(workspace, max_jobs, outputs.ne[1], x.ne[1],
                                               source.activation, source.wide_a16, source.geometry);
        const auto launch = [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(1 + columns), dim3(kDispatchThreads), 0, stream},
                route_dispatch_resolve_kernel<H, I, true>, static_cast<const float*>(logits.data),
                static_cast<const float*>(bias.data), routed_scale, experts, columns,
                static_cast<int>(top_k), static_cast<std::int32_t*>(routing.ids.data),
                static_cast<float*>(routing.weights.data),
                static_cast<float*>(routing.shared_gate.data), dispatch, route_log, source,
                static_cast<const bf16*>(x.data), static_cast<int>(max_jobs), layout.job_records,
                reinterpret_cast<A16Act*>(layout.x_acts), layout.x_acts_emax, layout.job_ctas));
        };
        with_geometry(source.geometry, launch);
        return MoeRoutePlan::InPlace;
    }
    if (!cpu_served(x, source) || !small) {
        moe_route_dispatch_noaux_tc(logits, bias, routed_scale, top_k, routing, dispatch, route_log,
                                    stream);
        return MoeRoutePlan::None;
    }
    require_noaux_route(logits, bias, top_k, routing, experts, columns);
    require(contiguous(x, DType::BF16) && x.ne[1] == columns && max_jobs > 0 && max_jobs <= 65535,
            "route plan needs the experts' BF16 x and a job capacity");
    require_cpu_channel(x, source);
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    FetchCall* fetch_call   = fetch_served(source) && source.staging_slots > 0 && max_jobs <= offloaded_moe::kMaxFetch
                                  ? fetch_call_of(workspace, x, source, max_jobs, outputs.ne[1])
                                  : nullptr;
    launch_route_dispatch_plan<true>(static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
                                     routed_scale, experts, columns, static_cast<int>(top_k), routing, dispatch,
                                     route_log, x, source, max_jobs, workspace, outputs, cpu_flags, cpu_call,
                                     fetch_call, stream);
    return MoeRoutePlan::Cpu;
}

void moe_experts_cpu_wait(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                          std::int32_t max_jobs, void* workspace, Tensor& outputs, cudaStream_t stream) {
    if (forked(source, max_jobs, x.ne[1])) { CUDA_CHECK(cudaStreamWaitEvent(stream, source.fork_events[1], 0)); }
    if (!cpu_served(x, source)) { return; }
    std::int32_t* cpu_flags = nullptr;
    CpuCall* call    = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    if (source.tail_skip_rank > 0) {
        tail_zero_kernel<<<kWaitCtas, kThreads, 0, stream>>>(
            dispatch, static_cast<int>(max_jobs), cpu_flags,
            static_cast<int>(source.geometry.hidden), static_cast<bf16*>(outputs.data));
        check_launch("tail zero");
    }
    bool warm        = false;
    for (int i = 0; i < MoeL2Warm::kSpans; ++i) {
        require(source.l2_warm.bytes[i] == 0 || reinterpret_cast<std::uintptr_t>(source.l2_warm.ptr[i]) % 16 == 0,
                "experts L2 warm spans must be 16-byte aligned");
        warm = warm || source.l2_warm.bytes[i] >= 16;
    }
    const int ctas = kWaitCtas + (warm ? kWarmCtas : 0);
    cpu_wait_kernel<<<ctas, kThreads, 0, stream>>>(dispatch, source, call,
                                                   static_cast<int>(source.geometry.hidden),
                                                   static_cast<bf16*>(outputs.data));
    check_launch("cpu wait");
}

void moe_experts(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                 std::int32_t top_k, std::int32_t max_jobs, void* workspace, Tensor& outputs,
                 cudaStream_t stream, bool wait_for_cpu, MoeRoutePlan plan, bool x_prepared) {
    require(contiguous(x, DType::BF16) && contiguous(outputs, DType::BF16), "experts need BF16 x and outputs");
    const moe::Geometry& geometry = source.geometry;
    require(moe::registered_geometry(geometry.hidden, geometry.intermediate,
                                     geometry.swiglu_limit) != nullptr,
            "experts geometry differs from the nvfp4_expert_rg16_v1 record (see "
            "offloaded_moe::kGeometries)");
    require(geometry.hidden == moe::kDefaultGeometry.hidden ||
                (source.activation == moe::ExpertActivation::kA16 && source.ggml.gate_up_format != QType::FP8_E4M3FN_B128 &&
                 (source.wide_a16 == moe::WideA16::kExact ||
                  (source.wide_a16 == moe::WideA16::kA4Residual && !ggml_bank(source)) ||
                  (source.wide_a16 == moe::WideA16::kGgmlBf16 && ggml_bank(source)))),
            "a non-default record geometry serves NVFP4 A16 (exact or residual A4) or GGUF A16 (exact or BF16) routes only");
    require(x.ne[0] == geometry.hidden && outputs.ne[0] == geometry.hidden &&
                outputs.ne[1] == x.ne[1] * top_k,
            "experts geometry differs from the x and outputs' hidden size");
    const bool ggml = ggml_bank(source);
    const std::uint64_t record_bytes = ggml ? source.ggml.record_bytes : geometry.record_bytes();
    require(max_jobs > 0 && max_jobs <= 65535 && (ggml || source.scales != nullptr) && source.frames != nullptr &&
                (source.host_records != nullptr || source.host_table != nullptr) &&
                source.record_stride >= record_bytes && frame_pitch(source) >= record_bytes &&
                source.record_stride % 16 == 0 && frame_pitch(source) % 16 == 0 && source.staging_slots >= 0 &&
                (source.staging_slots == 0 || source.staging_base != nullptr),
            "experts source is incomplete");
    require(!ggml || (source.activation == moe::ExpertActivation::kA16 && source.ggml.record_bytes % 16 == 0 &&
                      source.ggml.gate_row_bytes > 0 && source.ggml.down_row_bytes > 0),
            "a ggml bank takes the A16 workspace");
    require(source.landing_slots >= 0 && source.landing_slots <= offloaded_moe::kMaxLandingSlots &&
                (source.landing_slots == 0 || (source.landing != nullptr && source.landed != nullptr)),
            "experts landing is incomplete");
    require(source.prefetched == nullptr || source.prefetch_base != nullptr, "experts prefetch table without its base");
    const auto layout =
        moe::wide::carve_experts_workspace(workspace, max_jobs, outputs.ne[1], x.ne[1],
                                           source.activation, source.wide_a16, source.geometry);
    auto** job_records = layout.job_records;
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    const bool cpu          = cpu_served(x, source);
    const bool in_place     = plan == MoeRoutePlan::InPlace;
    require(!in_place || in_place_call(x, source), "an in-place route plan is for a call that stages nothing");
    require(plan != MoeRoutePlan::Cpu || cpu, "a CPU route plan is for a CPU-served call");
    if (cpu) {
        require_cpu_channel(x, source);
        if (plan != MoeRoutePlan::Cpu) { // else moe_route_dispatch_plan planned the call
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(1), dim3(kThreads), 0, stream}, cpu_plan_kernel, dispatch, source,
                static_cast<const bf16*>(x.data), static_cast<int>(x.ne[1]), top_k,
                static_cast<int>(max_jobs), static_cast<int>(source.geometry.hidden), cpu_flags,
                cpu_call));
        }
    }
    FetchCall* fetch = nullptr;
    if (fetch_served(source)) {
        require(source.host_table != nullptr && source.fetch.response != nullptr && source.fetch.consumed != nullptr &&
                    source.fetch.sequence != nullptr && source.fetch.heartbeat != nullptr &&
                    source.staging_slots > 0 && max_jobs <= offloaded_moe::kMaxFetch,
                "experts fetch channel is incomplete (it needs a host table, staging and at most kMaxFetch jobs)");
        fetch = fetch_call_of(workspace, x, source, max_jobs, outputs.ne[1]);
        if (plan != MoeRoutePlan::Cpu) { // else route_dispatch_plan_kernel planned fetch inline
            fetch_plan_kernel<<<1, kThreads, 0, stream>>>(dispatch, source, max_jobs, cpu ? cpu_flags : nullptr,
                                                          cpu ? cpu_call : nullptr, fetch);
            check_launch("fetch plan");
        }
    }
    const std::int32_t* flags = cpu ? cpu_flags : nullptr;
    // The call's activation encoding, once per call before any fork: here, serialized after the
    // route, or earlier beside the router on another stream (moe_experts_prepare, x_prepared), or
    // by the fused route plan kernel (in_place or CPU plan on NVFP4 A16). Any A16 call the plan
    // did not encode itself encodes here, whatever its source: a call that stages nothing and
    // serves no miss at more than the fused route's width takes no plan and is one of these.
    const bool bf16_all     = ggml_bf16_all_jobs(x.ne[1], source);
    const bool a4_all       = a4_residual_all_jobs(x.ne[1], source);
    const bool plan_encoded = plan == MoeRoutePlan::Cpu && cpu_plan_encodes_x(x, source);
    if (!x_prepared && !in_place && !plan_encoded && !bf16_all && !a4_all &&
        source.activation == moe::ExpertActivation::kA16) {
        prepare_x(x, source, max_jobs, layout, stream);
    }
    const bool x_limbs_ready = !ggml && !a4_all && source.activation == moe::ExpertActivation::kA16 &&
                               x.ne[1] > static_cast<std::int64_t>(kA16RowsMaxColumns);
    // A ggml bank's wide jobs' work tiles, planned once the dispatch is known.
    if (ggml && x.ne[1] > moe::kMaxColumns && !bf16_all) {
        launch_plan_ggml(dispatch, max_jobs, layout, stream);
    }
    // Passes of at most staging_slots jobs (one pass covering every job without staging).
    const int pass_jobs = source.staging_slots > 0 ? std::min(source.staging_slots, kMaxPassJobs) : max_jobs;
    const int half      = source.staging_slots / 2;
    // In a call of more than eight columns, experts with more than eight take the wide route, pass
    // by pass once each pass's records are resolved; it is planned and x quantized before the passes.
    const bool use_wide = !ggml && x.ne[1] > moe::kMaxColumns && !forked(source, max_jobs, x.ne[1]);
    // The staging overlap is not combined with the wide route: in the Program, overlapped calls with
    // wide experts gave run-to-run differences (prefix-cache exactness failures, varying greedy ids;
    // design §13.4, "Not with the staging overlap") that serial passes do not; the cause is not identified.
    const bool overlap  = source.overlap_stream != nullptr && half > 0 && max_jobs > half && !use_wide;
    std::optional<moe::wide::Call> wide;
    if (overlap) {
        // Double-buffered passes: stage pass p+1 on the side stream while pass p computes.
        const auto* events = source.overlap_events;
        CUDA_CHECK(cudaEventRecord(events[0], stream));
        CUDA_CHECK(cudaStreamWaitEvent(source.overlap_stream, events[0], 0));
        // Planned after the fork, so the first pass's staging overlaps the plan and quantization.
        if (use_wide) { wide = moe::wide::prepare(x, dispatch, source, top_k, max_jobs, half, layout, outputs, stream); }
        int pass = 0;
        for (int base = 0; base < max_jobs; base += half, ++pass) {
            const int jobs = std::min(half, max_jobs - base);
            const int b    = pass % 2;
            MoeExpertSource buffer = source;
            buffer.staging_base    = source.staging_base + static_cast<std::uint64_t>(b) * half * frame_pitch(source);
            buffer.staging_slots   = half;
            buffer.landing         = nullptr; // landing is for forked calls only
            buffer.landing_slots   = 0;
            if (pass >= 2) { CUDA_CHECK(cudaStreamWaitEvent(source.overlap_stream, events[3 + b], 0)); }
            stage_kernel<<<kStageCtas, kThreads, 0, source.overlap_stream>>>(dispatch, buffer, base, jobs, flags,
                                                                            job_records, fetch);
            check_launch("stage");
            CUDA_CHECK(cudaEventRecord(events[1 + b], source.overlap_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, events[1 + b], 0));
            launch_pass(static_cast<const bf16*>(x.data), dispatch, buffer, top_k, job_records, flags, base, jobs,
                        layout, outputs.ne[1], static_cast<bf16*>(outputs.data), stream);
            if (wide) { moe::wide::run_pass(*wide, pass, stream); }
            CUDA_CHECK(cudaEventRecord(events[3 + b], stream));
        }
        if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
        return;
    }
    if (forked(source, max_jobs, x.ne[1])) {
        // One pass: the misses are staged and then computed on the fork stream while this stream
        // computes the resident experts; both write disjoint outputs and h blocks, and every
        // expert's arithmetic is the same as in a serial pass.
        CUDA_CHECK(cudaEventRecord(source.fork_events[0], stream));
        CUDA_CHECK(cudaStreamWaitEvent(source.fork_stream, source.fork_events[0], 0));
        stage_kernel<<<kStageCtas, kThreads, 0, source.fork_stream>>>(dispatch, source, 0, max_jobs, flags,
                                                                      job_records, fetch);
        check_launch("stage");
        const auto* xs = static_cast<const bf16*>(x.data);
        auto* out      = static_cast<bf16*>(outputs.data);
        launch_pass(xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1], out,
                    source.fork_stream, PassPhase::Staged);
        launch_pass(xs, dispatch, source, top_k, job_records, flags, 0, max_jobs, layout, outputs.ne[1], out,
                    stream, PassPhase::Resident);
        CUDA_CHECK(cudaEventRecord(source.fork_events[1], source.fork_stream));
        // Joined here, or in moe_experts_cpu_wait so the caller's unrelated work (the shared
        // expert) also overlaps the staging.
        if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
        return;
    }
    if (use_wide) {
        wide = moe::wide::prepare(x, dispatch, source, top_k, max_jobs, pass_jobs, layout, outputs, stream, flags,
                                  x_limbs_ready);
    }
    MoeExpertSource unlanded = source; // landing is for forked calls only
    unlanded.landing         = nullptr;
    unlanded.landing_slots   = 0;
    for (int base = 0; base < max_jobs; base += pass_jobs) {
        const int jobs = std::min(pass_jobs, max_jobs - base);
        if (!in_place) { // else the in-place route plan resolved every record (one pass, nothing to stage)
            CUDA_CHECK(pdl::launch_consumer({dim3(source.staging_slots > 0 ? kStageCtas : 1), dim3(kThreads), 0, stream},
                                            stage_kernel, dispatch, unlanded, base, jobs, flags, job_records, fetch));
        }
        if (!a4_all) {
            launch_pass(static_cast<const bf16*>(x.data), dispatch, source, top_k, job_records, flags, base, jobs,
                        layout, outputs.ne[1], static_cast<bf16*>(outputs.data), stream);
        }
        if (wide) { moe::wide::run_pass(*wide, base / pass_jobs, stream); }
    }
    if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
}

void moe_combine(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared, Tensor& y,
                 cudaStream_t stream) {
    require(contiguous(outputs, DType::BF16) && contiguous(shared, DType::BF16) && contiguous(y, DType::BF16),
            "combine requires contiguous BF16 tensors");
    const int hidden = y.ne[0], columns = y.ne[1], top_k = routing.weights.ne[0];
    require(outputs.ne[0] == hidden && outputs.ne[1] == columns * top_k && shared.ne[0] == hidden &&
                shared.ne[1] == columns && routing.weights.ne[1] == columns,
            "combine shapes disagree");
    combine_kernel<<<dim3((hidden + kThreads - 1) / kThreads, columns), kThreads, 0, stream>>>(
        static_cast<const bf16*>(outputs.data), static_cast<const float*>(routing.weights.data),
        static_cast<const float*>(routing.shared_gate.data), static_cast<const bf16*>(shared.data),
        hidden, top_k, columns, static_cast<bf16*>(y.data));
    check_launch("combine");
}

void moe_combine_inject(const Tensor& outputs, const MoeRouting& routing, const Tensor& shared,
                        const Tensor& inject, Tensor& residual, cudaStream_t stream) {
    require(contiguous(outputs, DType::BF16) && contiguous(shared, DType::BF16) &&
                contiguous(residual, DType::BF16) && contiguous(inject, DType::FP32),
            "combine inject requires contiguous BF16 tensors and FP32 inject");
    const int hidden = shared.ne[0], columns = shared.ne[1], top_k = routing.weights.ne[0];
    const int streams = inject.ne[0];
    require(outputs.ne[0] == hidden && outputs.ne[1] == columns * top_k && routing.weights.ne[1] == columns &&
                inject.ne[1] == columns && streams > 0 && streams <= 4 && top_k > 0 && top_k <= 16 &&
                residual.ne[0] == streams * hidden && residual.ne[1] == columns,
            "combine inject shapes disagree (at most 4 streams and top-16)");
    CUDA_CHECK(pdl::launch_consumer({dim3((hidden + kThreads - 1) / kThreads, columns), dim3(kThreads), 0, stream},
                                    combine_inject_kernel, static_cast<const bf16*>(outputs.data),
                                    static_cast<const float*>(routing.weights.data),
                                    static_cast<const float*>(routing.shared_gate.data),
                                    static_cast<const bf16*>(shared.data), static_cast<const float*>(inject.data),
                                    hidden, top_k, streams, columns, static_cast<bf16*>(residual.data)));
}

} // namespace infernix::ops
