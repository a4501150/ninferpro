// Format-agnostic GPU core of offloaded_sparse_moe: routing, device-side dispatch, record
// staging, CPU-served miss channel, SSD fetch channel, pass orchestration (fork_stream + landing,
// double-buffered overlap_stream), and combine.
//
// Format-specific expert kernels live in four self-contained backend TUs dispatched once per layer
// call via ExpertBankKind (cuda/backend.h):
//   - cuda/nvfp4_expert.cu + cuda/wide_expert.cu (ExpertBankKind::kNvfp4)
//   - cuda/ggml_expert.cu                        (ExpertBankKind::kGgml)
//   - cuda/fp8_expert.cu                         (ExpertBankKind::kFp8Block)
//   - cuda/exl3_expert.cu                        (ExpertBankKind::kExl3)

#include "infernix/ops/offloaded_sparse_moe.h"

#include "core/device.h"
#include "core/exl3_format.h"
#include "core/pdl.cuh"

#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cuda/backend.h"
#include "ops/offloaded_sparse_moe/cuda/ggml_encode_x.cuh"
#include "ops/offloaded_sparse_moe/cuda/nvfp4_encode_x.cuh"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infernix::ops {
namespace {

namespace moe = offloaded_moe;
using moe::backend::A16Act;
using moe::backend::bf16;
using moe::backend::check_launch;
using moe::backend::frame_pitch;
using moe::backend::global_ns;
using moe::backend::kA16RowsMaxColumns;
using moe::backend::kEncodeActsThreads;
using moe::backend::kGgmlBf16AllJobsMinColumns;
using moe::backend::kThreads;
using moe::backend::kWarps;
using moe::backend::PassArgs;
using moe::backend::PassPhase;
using moe::backend::report_error;
using moe::backend::with_nvfp4_geometry;
using moe::backend::a16_block_key;
using moe::backend::a16_column_exponent;
using moe::backend::a16_encode_block;
using moe::backend::ggml_encode_x_body;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("offloaded_sparse_moe: ") + message); }
}

bool contiguous(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous();
}

// Bytes a stage copies: explicit bank.record_bytes for non-NVFP4 banks, else NVFP4 record bytes.
__device__ __forceinline__ int record_copy_bytes(const MoeExpertSource& source) {
    return source.bank.record_bytes != 0 ? static_cast<int>(source.bank.record_bytes)
                                         : static_cast<int>(source.geometry.record_bytes());
}

// A non-resident expert's host record (MoeExpertSource::host_table, else the pinned bank).
__device__ __forceinline__ const std::uint8_t* host_record(const MoeExpertSource& source, int expert) {
    return source.host_table != nullptr
               ? source.host_table[expert]
               : source.host_records + static_cast<std::uint64_t>(expert) * source.record_stride;
}

// A call takes the fork route when it has a fork stream, fits one staging pass and is narrow (no
// expert can have more than eight columns); moe_experts and moe_experts_cpu_wait decide it
// identically.
bool forked(const MoeExpertSource& source, std::int32_t max_jobs, std::int32_t columns) {
    return source.fork_stream != nullptr && source.staging_slots > 0 &&
           max_jobs <= std::min(source.staging_slots, 512) && columns <= moe::kMaxColumns;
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

// One warp routes column t the noaux_tc way: score_i = f(logit_i) + bias_i over FP32 [E, T]
// logits (no shared-gate row) and a FP32 [E] device bias, where f is sigmoid (NoauxScore::Sigmoid)
// or sqrt(max(softplus(v), 0)) (NoauxScore::SqrtSoftplus); the top-k of the score selected by the
// same repeated arg-max (larger score first, the lower expert id on exact ties, NaN never selected
// while a number remains), and the weight w_i = routed_scale * s_i / (sum of the k selected s +
// 1e-20), the sum added in selection order. Every column's shared_gate is 1 (the shared expert
// adds ungated), so moe_combine computes y = bf16(sum_i w_i y_i + shared) unchanged.
template <NoauxScore kScore = NoauxScore::Sigmoid>
__device__ __forceinline__ int
noaux_route_column(const float* __restrict__ logits, const float* __restrict__ bias, int experts,
                   int top_k, float routed_scale, int t, std::int32_t* __restrict__ ids,
                   float* __restrict__ weights, float* __restrict__ shared_gate) {
    const int lane         = threadIdx.x % 32;
    const float* column    = logits + static_cast<std::size_t>(t) * experts;
    constexpr int kPerLane = 16;
    float score[kPerLane]; // the selected experts' nonlinear score values
    unsigned key[kPerLane];
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
        const int e = lane + 32 * i;
        if (e < experts) {
            float s;
            if constexpr (kScore == NoauxScore::SqrtSoftplus) {
                const float v  = column[e];
                const float sp = v > 20.0F ? v : log1pf(expf(v));
                s              = sp > 0.0F ? sqrtf(sp) : (sp == sp ? 0.0F : sp);
            } else {
                s = 1.0F / (1.0F + expf(-column[e]));
            }
            score[i] = s;
            key[i]   = route_key(s + __ldg(bias + e));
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
template <NoauxScore kScore>
__global__ void noaux_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                   float routed_scale, int experts, int columns, int top_k,
                                   std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                   float* __restrict__ shared_gate) {
    pdl::enter(); // launched as a programmatic dependent of the router projection
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp < columns) {
        noaux_route_column<kScore>(logits, bias, experts, top_k, routed_scale, warp, ids, weights,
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

template <bool kNoaux, NoauxScore kScore = NoauxScore::Sigmoid>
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
            id = noaux_route_column<kScore>(logits, bias, experts, top_k, routed_scale, warp, ids,
                                            weights, shared_gate);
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


void launch_pass(const bf16* x, const MoeDispatch& dispatch, const MoeExpertSource& source, int top_k,
                 const std::uint8_t* const* job_records, const std::int32_t* flags, int base, int jobs,
                 const moe::wide::ExpertsWorkspace& layout, int columns_out, bf16* outputs,
                 cudaStream_t stream, PassPhase phase = PassPhase::All) {
    const PassArgs args{x, dispatch, source, top_k, job_records, flags, base, jobs, layout,
                        columns_out, outputs, stream, phase};
    switch (source.bank.kind()) {
    case moe::ExpertBankKind::kNvfp4:    moe::backend::nvfp4_launch_pass(args); return;
    case moe::ExpertBankKind::kGgml:     moe::backend::ggml_launch_pass(args); return;
    case moe::ExpertBankKind::kFp8Block: moe::backend::fp8_launch_pass(args); return;
    case moe::ExpertBankKind::kExl3:     moe::backend::exl3_launch_pass(args); return;
    }
    throw std::invalid_argument("offloaded_sparse_moe: unknown expert bank kind");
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
template <int H, int I, bool kNoaux, bool kGgml = false, bool kGgmlSums = false, bool kGgmlCoalesced = false,
          NoauxScore kScore = NoauxScore::Sigmoid>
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
            id = noaux_route_column<kScore>(logits, bias, experts, top_k, routed_scale, warp, ids,
                                            weights, shared_gate);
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
template <int H, int I, bool kNoaux, NoauxScore kScore = NoauxScore::Sigmoid>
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
            id = noaux_route_column<kScore>(logits, bias, experts, top_k, routed_scale, warp, ids,
                                            weights, shared_gate);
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
                        std::int32_t top_k, MoeRouting& routing, cudaStream_t stream,
                        NoauxScore score) {
    const int experts = logits.ne[0], columns = logits.ne[1];
    require_noaux_route(logits, bias, top_k, routing, experts, columns);
    const int warps_per_block = kThreads / 32;
    const auto launch = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3((columns + warps_per_block - 1) / warps_per_block), dim3(kThreads), 0, stream},
            kernel, static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
            routed_scale, experts, columns, static_cast<int>(top_k),
            static_cast<std::int32_t*>(routing.ids.data),
            static_cast<float*>(routing.weights.data),
            static_cast<float*>(routing.shared_gate.data)));
    };
    if (score == NoauxScore::SqrtSoftplus) {
        launch(noaux_route_kernel<NoauxScore::SqrtSoftplus>);
    } else {
        launch(noaux_route_kernel<NoauxScore::Sigmoid>);
    }
}

void moe_route_dispatch_noaux_tc(const Tensor& logits, const Tensor& bias, float routed_scale,
                                 std::int32_t top_k, MoeRouting& routing, MoeDispatch& dispatch,
                                 std::int32_t* route_log, cudaStream_t stream, NoauxScore score) {
    const int experts = logits.ne[0], columns = logits.ne[1];
    if (columns > kRouteDispatchColumns ||
        static_cast<std::int64_t>(columns) * top_k > kDispatchThreads) {
        moe_route_noaux_tc(logits, bias, routed_scale, top_k, routing, stream, score);
        moe_route_noaux_tc(logits, bias, routed_scale, top_k, routing, stream, score);
        moe_dispatch(routing, experts, dispatch, route_log, stream);
        return;
    }
    require_noaux_route(logits, bias, top_k, routing, experts, columns);
    const auto launch = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(1), dim3(kDispatchThreads), 0, stream}, kernel,
            static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
            routed_scale, experts, columns, static_cast<int>(top_k),
            static_cast<std::int32_t*>(routing.ids.data),
            static_cast<float*>(routing.weights.data),
            static_cast<float*>(routing.shared_gate.data), dispatch, route_log));
    };
    if (score == NoauxScore::SqrtSoftplus) {
        launch(route_dispatch_kernel<true, NoauxScore::SqrtSoftplus>);
    } else {
        launch(route_dispatch_kernel<true, NoauxScore::Sigmoid>);
    }
}

std::size_t moe_experts_workspace_bytes(std::int32_t max_jobs, std::int32_t entries,
                                        std::int32_t columns, moe::ExpertActivation activation,
                                        moe::WideA16 wide_a16, const moe::Geometry& geometry,
                                        moe::ExpertBankKind bank) {
    return moe::wide::experts_workspace_bytes(max_jobs, entries, columns, activation, wide_a16,
                                              geometry, bank);
}

namespace {

constexpr std::size_t kFetchCallOffset = (sizeof(CpuCall) + 63) / 64 * 64;
static_assert(kFetchCallOffset + sizeof(FetchCall) <= moe::wide::kCpuCallBytes,
              "the workspace reserves kCpuCallBytes for a call's CPU and fetch bookkeeping");

moe::wide::ExpertsWorkspace carve_for(void* workspace, const Tensor& x, const MoeExpertSource& source,
                                      std::int32_t max_jobs, std::int32_t entries) {
    return moe::wide::carve_experts_workspace(workspace, max_jobs, entries, x.ne[1], source.activation,
                                              source.wide_a16, source.geometry, source.bank.kind());
}

CpuCall* cpu_call_of(void* workspace, const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                     std::int32_t entries, std::int32_t** flags) {
    const auto layout = carve_for(workspace, x, source, max_jobs, entries);
    if (flags != nullptr) { *flags = layout.cpu_flags; }
    return static_cast<CpuCall*>(layout.cpu_call);
}

FetchCall* fetch_call_of(void* workspace, const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                         std::int32_t entries) {
    const auto layout = carve_for(workspace, x, source, max_jobs, entries);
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

// A call that stages nothing and reads every record where it lies, of an NVFP4 A16 bank.
bool in_place_call(const Tensor& x, const MoeExpertSource& source) {
    return source.bank.kind() == moe::ExpertBankKind::kNvfp4 && source.staging_slots == 0 &&
           !cpu_served(x, source) && !fetch_served(source) && source.overlap_stream == nullptr &&
           source.prefetched == nullptr && source.activation == moe::ExpertActivation::kA16;
}

bool ggml_bf16_all_jobs(std::int64_t columns, const MoeExpertSource& source) {
    return source.bank.kind() == moe::ExpertBankKind::kGgml &&
           source.geometry.hidden != moe::kDefaultGeometry.hidden &&
           columns >= kGgmlBf16AllJobsMinColumns && source.wide_a16 == moe::WideA16::kGgmlBf16;
}

bool a4_residual_all_jobs(std::int64_t columns, const MoeExpertSource& source) {
    return source.bank.kind() == moe::ExpertBankKind::kNvfp4 &&
           moe::wide::a4_residual_all_jobs(static_cast<std::int32_t>(columns), source.activation,
                                           source.wide_a16, source.geometry);
}

bool cpu_plan_encodes_x(const Tensor& x, const MoeExpertSource& source) {
    if (source.activation != moe::ExpertActivation::kA16 || x.ne[0] != source.geometry.hidden ||
        moe::registered_geometry(source.geometry.hidden, source.geometry.intermediate,
                                 source.geometry.swiglu_limit) == nullptr) {
        return false;
    }
    switch (source.bank.kind()) {
    case moe::ExpertBankKind::kNvfp4:
        return reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0;
    case moe::ExpertBankKind::kGgml:
    case moe::ExpertBankKind::kFp8Block: {
        const QType gu  = source.bank.gate_up_format;
        const bool sums = gu == QType::GGML_Q4_K || gu == QType::GGML_Q2_K;
        return x.ne[1] <= moe::kMaxColumns &&
               !(source.geometry.hidden == moe::kDefaultGeometry.hidden && sums);
    }
    case moe::ExpertBankKind::kExl3:
        return false;
    }
    return false;
}

template <bool kNoaux, NoauxScore kScore = NoauxScore::Sigmoid>
void launch_route_dispatch_plan(const float* logits, const float* bias, float routed_scale, int experts, int columns,
                                int top_k, MoeRouting& routing, MoeDispatch& dispatch, std::int32_t* route_log,
                                const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                                void* workspace, const Tensor& outputs, std::int32_t* cpu_flags, CpuCall* cpu_call,
                                FetchCall* fetch_call, cudaStream_t stream) {
    if (!cpu_plan_encodes_x(x, source)) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(1), dim3(kDispatchThreads), 0, stream},
            route_dispatch_plan_kernel<0, 0, kNoaux, false, false, false, kScore>, logits, bias,
            routed_scale, experts, columns, top_k, static_cast<std::int32_t*>(routing.ids.data),
            static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data), dispatch,
            route_log, source, static_cast<const bf16*>(x.data), static_cast<int>(max_jobs),
            static_cast<int>(source.geometry.hidden), cpu_flags, cpu_call, fetch_call, nullptr, nullptr, nullptr,
            nullptr));
        return;
    }
    const auto layout = carve_for(workspace, x, source, max_jobs, outputs.ne[1]);
    if (source.bank.kind() == moe::ExpertBankKind::kNvfp4) {
        with_nvfp4_geometry(source.geometry, [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(1 + columns), dim3(kDispatchThreads), 0, stream},
                route_dispatch_plan_kernel<H, I, kNoaux, false, false, false, kScore>, logits, bias,
                routed_scale, experts, columns, top_k, static_cast<std::int32_t*>(routing.ids.data),
                static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data), dispatch,
                route_log, source, static_cast<const bf16*>(x.data), static_cast<int>(max_jobs),
                static_cast<int>(source.geometry.hidden), cpu_flags, cpu_call, fetch_call,
                reinterpret_cast<A16Act*>(layout.x_acts), layout.x_acts_emax, layout.job_ctas, nullptr));
        });
        return;
    }
    const QType gu         = source.bank.gate_up_format;
    const bool sums        = gu == QType::GGML_Q4_K || gu == QType::GGML_Q2_K;
    const bool fast_kquant = gu == QType::GGML_Q3_K || gu == QType::GGML_Q2_K || gu == QType::GGML_Q4_K;
    const auto launch_ggml = [&](auto geometry, auto with_sums, auto with_coalesced) {
        constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(1 + columns), dim3(kDispatchThreads), 0, stream},
            route_dispatch_plan_kernel<H, I, kNoaux, true, decltype(with_sums)::value, decltype(with_coalesced)::value,
                                       kScore>,
            logits, bias, routed_scale, experts, columns, top_k, static_cast<std::int32_t*>(routing.ids.data),
            static_cast<float*>(routing.weights.data), static_cast<float*>(routing.shared_gate.data), dispatch,
            route_log, source, static_cast<const bf16*>(x.data), static_cast<int>(max_jobs),
            static_cast<int>(source.geometry.hidden), cpu_flags, cpu_call, fetch_call,
            reinterpret_cast<A16Act*>(layout.x_acts), layout.x_emax, nullptr, layout.x_limbs));
    };
    with_nvfp4_geometry(source.geometry, [&](auto geometry) {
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
    if (source.activation != moe::ExpertActivation::kA16 ||
        source.bank.kind() == moe::ExpertBankKind::kExl3) {
        return false;
    }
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
    switch (source.bank.kind()) {
    case moe::ExpertBankKind::kNvfp4:
        moe::backend::nvfp4_prepare_x(x, source, max_jobs, layout, stream);
        return;
    case moe::ExpertBankKind::kGgml:
        moe::backend::ggml_prepare_x(x, source, layout, stream);
        return;
    case moe::ExpertBankKind::kFp8Block:
        moe::backend::fp8_prepare_x(x, source, layout, stream);
        return;
    case moe::ExpertBankKind::kExl3:
        return;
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
    const auto layout = carve_for(workspace, x, source, max_jobs, outputs.ne[1]);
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
        const auto layout = carve_for(workspace, x, source, max_jobs, outputs.ne[1]);
        with_nvfp4_geometry(source.geometry, [&](auto geometry) {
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
        });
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
                                              cudaStream_t stream, NoauxScore score) {
    const int experts = logits.ne[0], columns = logits.ne[1];
    const bool small = columns <= kRouteDispatchColumns &&
                       static_cast<std::int64_t>(columns) * top_k <= kDispatchThreads;
    if (small && in_place_call(x, source)) {
        require_noaux_route(logits, bias, top_k, routing, experts, columns);
        require(contiguous(x, DType::BF16) && x.ne[0] == source.geometry.hidden &&
                    x.ne[1] == columns && max_jobs > 0 && max_jobs <= 65535 &&
                    reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0,
                "route plan needs the experts' BF16 x and a job capacity");
        const auto layout = carve_for(workspace, x, source, max_jobs, outputs.ne[1]);
        with_nvfp4_geometry(source.geometry, [&](auto geometry) {
            constexpr int H = decltype(geometry)::kHidden, I = decltype(geometry)::kIntermediate;
            const auto run = [&](auto kernel) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(1 + columns), dim3(kDispatchThreads), 0, stream}, kernel,
                    static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
                    routed_scale, experts, columns, static_cast<int>(top_k),
                    static_cast<std::int32_t*>(routing.ids.data),
                    static_cast<float*>(routing.weights.data),
                    static_cast<float*>(routing.shared_gate.data), dispatch, route_log, source,
                    static_cast<const bf16*>(x.data), static_cast<int>(max_jobs), layout.job_records,
                    reinterpret_cast<A16Act*>(layout.x_acts), layout.x_acts_emax, layout.job_ctas));
            };
            if (score == NoauxScore::SqrtSoftplus) {
                run(route_dispatch_resolve_kernel<H, I, true, NoauxScore::SqrtSoftplus>);
            } else {
                run(route_dispatch_resolve_kernel<H, I, true, NoauxScore::Sigmoid>);
            }
        });
        return MoeRoutePlan::InPlace;
    }
    if (!cpu_served(x, source) || !small) {
        moe_route_dispatch_noaux_tc(logits, bias, routed_scale, top_k, routing, dispatch, route_log,
                                    stream, score);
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
    if (score == NoauxScore::SqrtSoftplus) {
        launch_route_dispatch_plan<true, NoauxScore::SqrtSoftplus>(
            static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
            routed_scale, experts, columns, static_cast<int>(top_k), routing, dispatch, route_log,
            x, source, max_jobs, workspace, outputs, cpu_flags, cpu_call, fetch_call, stream);
    } else {
        launch_route_dispatch_plan<true, NoauxScore::Sigmoid>(
            static_cast<const float*>(logits.data), static_cast<const float*>(bias.data),
            routed_scale, experts, columns, static_cast<int>(top_k), routing, dispatch, route_log,
            x, source, max_jobs, workspace, outputs, cpu_flags, cpu_call, fetch_call, stream);
    }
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
    const moe::Geometry& geometry  = source.geometry;
    const moe::ExpertBankKind kind = source.bank.kind();
    require(moe::registered_geometry(geometry.hidden, geometry.intermediate,
                                     geometry.swiglu_limit) != nullptr,
            "experts geometry is not registered (see offloaded_moe::kGeometries)");
    require(x.ne[0] == geometry.hidden && outputs.ne[0] == geometry.hidden &&
                outputs.ne[1] == x.ne[1] * top_k,
            "experts geometry differs from the x and outputs' hidden size");

    std::uint64_t record_bytes = 0;
    switch (kind) {
    case moe::ExpertBankKind::kNvfp4:
        require(geometry.hidden == moe::kDefaultGeometry.hidden ||
                    (source.activation == moe::ExpertActivation::kA16 &&
                     (source.wide_a16 == moe::WideA16::kExact ||
                      source.wide_a16 == moe::WideA16::kA4Residual)),
                "non-default NVFP4 geometry serves A16 (exact or residual A4) routes only");
        require(source.scales != nullptr, "NVFP4 experts require per-expert scales");
        record_bytes = geometry.record_bytes();
        break;
    case moe::ExpertBankKind::kGgml:
        require(source.activation == moe::ExpertActivation::kA16 &&
                    (source.wide_a16 == moe::WideA16::kExact ||
                     source.wide_a16 == moe::WideA16::kGgmlBf16) &&
                    source.bank.record_bytes % 16 == 0 && source.bank.gate_row_bytes > 0 &&
                    source.bank.down_row_bytes > 0,
                "GGUF experts require A16 activation, exact/BF16 wide route, and row/record sizes");
        record_bytes = source.bank.record_bytes;
        break;
    case moe::ExpertBankKind::kFp8Block:
        require(geometry.hidden == moe::kDefaultGeometry.hidden &&
                    source.activation == moe::ExpertActivation::kA16 &&
                    source.bank.down_format == QType::FP8_E4M3FN_B128 &&
                    source.bank.record_bytes % 16 == 0 && source.bank.gate_row_bytes > 0 &&
                    source.bank.down_row_bytes > 0,
                "block-FP8 experts require default geometry, A16 activation, and row/record sizes");
        record_bytes = source.bank.record_bytes;
        break;
    case moe::ExpertBankKind::kExl3: {
        const auto eg = infernix::exl3::expert_geometry(
            source.bank.gate_up_format, 1, static_cast<std::uint64_t>(geometry.hidden),
            static_cast<std::uint64_t>(geometry.intermediate));
        require(source.bank.down_format == source.bank.gate_up_format &&
                    source.activation == moe::ExpertActivation::kA16 &&
                    source.bank.record_bytes >= eg.record_bytes &&
                    source.bank.record_bytes % 16 == 0 && (geometry.hidden % 128) == 0 &&
                    (geometry.intermediate % 128) == 0,
                "EXL3 experts require matching formats, A16 activation, 128-aligned geometry, and full record_bytes");
        record_bytes = source.bank.record_bytes;
        break;
    }
    }

    require(max_jobs > 0 && max_jobs <= 65535 && source.frames != nullptr &&
                (source.host_records != nullptr || source.host_table != nullptr) &&
                source.record_stride >= record_bytes && frame_pitch(source) >= record_bytes &&
                source.record_stride % 16 == 0 && frame_pitch(source) % 16 == 0 &&
                source.staging_slots >= 0 &&
                (source.staging_slots == 0 || source.staging_base != nullptr),
            "experts source is incomplete");
    require(source.landing_slots >= 0 && source.landing_slots <= offloaded_moe::kMaxLandingSlots &&
                (source.landing_slots == 0 || (source.landing != nullptr && source.landed != nullptr)),
            "experts landing is incomplete");
    require(source.prefetched == nullptr || source.prefetch_base != nullptr,
            "experts prefetch table without its base");

    const auto layout       = carve_for(workspace, x, source, max_jobs, outputs.ne[1]);
    auto** job_records      = layout.job_records;
    std::int32_t* cpu_flags = nullptr;
    CpuCall* cpu_call       = cpu_call_of(workspace, x, source, max_jobs, outputs.ne[1], &cpu_flags);
    const bool cpu          = cpu_served(x, source);
    const bool in_place     = plan == MoeRoutePlan::InPlace;
    require(!in_place || in_place_call(x, source), "an in-place route plan is for a call that stages nothing");
    require(plan != MoeRoutePlan::Cpu || cpu, "a CPU route plan is for a CPU-served call");
    if (cpu) {
        require_cpu_channel(x, source);
        if (plan != MoeRoutePlan::Cpu) {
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
        if (plan != MoeRoutePlan::Cpu) {
            fetch_plan_kernel<<<1, kThreads, 0, stream>>>(dispatch, source, max_jobs, cpu ? cpu_flags : nullptr,
                                                          cpu ? cpu_call : nullptr, fetch);
            check_launch("fetch plan");
        }
    }
    const std::int32_t* flags = cpu ? cpu_flags : nullptr;
    const bool bf16_all       = ggml_bf16_all_jobs(x.ne[1], source);
    const bool a4_all         = a4_residual_all_jobs(x.ne[1], source);
    const bool plan_encoded   = plan == MoeRoutePlan::Cpu && cpu_plan_encodes_x(x, source);
    if (!x_prepared && !in_place && !plan_encoded && !bf16_all && !a4_all &&
        source.activation == moe::ExpertActivation::kA16) {
        prepare_x(x, source, max_jobs, layout, stream);
    }
    const bool x_limbs_ready = kind == moe::ExpertBankKind::kNvfp4 && !a4_all &&
                               source.activation == moe::ExpertActivation::kA16 &&
                               x.ne[1] > static_cast<std::int64_t>(kA16RowsMaxColumns);
    if (x.ne[1] > moe::kMaxColumns) {
        if (kind == moe::ExpertBankKind::kGgml && !bf16_all) {
            moe::backend::ggml_plan_wide(dispatch, max_jobs, layout, stream);
        } else if (kind == moe::ExpertBankKind::kFp8Block) {
            moe::backend::fp8_plan_wide(dispatch, max_jobs, layout, stream);
        }
    }
    const int pass_jobs = source.staging_slots > 0 ? std::min(source.staging_slots, kMaxPassJobs) : max_jobs;
    const int half      = source.staging_slots / 2;
    const bool use_wide = kind == moe::ExpertBankKind::kNvfp4 && x.ne[1] > moe::kMaxColumns &&
                          !forked(source, max_jobs, x.ne[1]);
    const bool overlap  = source.overlap_stream != nullptr && half > 0 && max_jobs > half && !use_wide;
    std::optional<moe::wide::Call> wide;
    if (overlap) {
        const auto* events = source.overlap_events;
        CUDA_CHECK(cudaEventRecord(events[0], stream));
        CUDA_CHECK(cudaStreamWaitEvent(source.overlap_stream, events[0], 0));
        if (use_wide) { wide = moe::wide::prepare(x, dispatch, source, top_k, max_jobs, half, layout, outputs, stream); }
        int pass = 0;
        for (int base = 0; base < max_jobs; base += half, ++pass) {
            const int jobs         = std::min(half, max_jobs - base);
            const int b            = pass % 2;
            MoeExpertSource buffer = source;
            buffer.staging_base    = source.staging_base + static_cast<std::uint64_t>(b) * half * frame_pitch(source);
            buffer.staging_slots   = half;
            buffer.landing         = nullptr;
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
        if (wait_for_cpu) { moe_experts_cpu_wait(x, dispatch, source, max_jobs, workspace, outputs, stream); }
        return;
    }
    if (use_wide) {
        wide = moe::wide::prepare(x, dispatch, source, top_k, max_jobs, pass_jobs, layout, outputs, stream, flags,
                                  x_limbs_ready);
    }
    MoeExpertSource unlanded = source;
    unlanded.landing         = nullptr;
    unlanded.landing_slots   = 0;
    for (int base = 0; base < max_jobs; base += pass_jobs) {
        const int jobs = std::min(pass_jobs, max_jobs - base);
        if (!in_place) {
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
