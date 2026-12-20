// Offloaded MoE CPU (AVX-512 / AVX2) vs PCIe+GPU format benchmark & .toml advisor.
//
// Measures cold-DRAM CPU expert throughput (`CpuExpertTeam`) against cold-host PCIe staging +
// GPU compute (`ops::moe_experts`) and VRAM-resident GPU compute across supported offloaded MoE
// weight formats and geometries, using a >= 512 MiB pinned host ring to defeat large L3 caches.
//
// Prints per-format latency (us/expert), effective weight bandwidth (GB/s), the CPU/PCIe ratio,
// and concrete .toml launch settings (`cpu-expert-workers`, `cpu-expert-jobs`, `cpu-pcie-share`)
// to guide profile authoring for new MoE models and quantization formats.
//
//   infernix_moe_cpu_vs_pcie_bench [--preset all|nvfp4_4096|q4k_4096|q3k_4096|q2k_4096|
//       nvfp4_2560|iq3s_2560|fp8_2560|exl3_2_5_5120|exl3_3_5120]
//       [--workers N] [--misses N] [--cols 1,4] [--cold-mib N] [--repeat N] [--warmup N]

#include "core/arena.h"
#include "core/device.h"
#include "core/exl3_format.h"
#include "core/ggml_format.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace infernix;
namespace moe = infernix::ops::offloaded_moe;

namespace {

using Clock = std::chrono::steady_clock;

struct CaseSpec {
    const char* name;
    moe::Geometry geometry;
    moe::ExpertActivation activation;
    moe::ExpertFormat format;
    std::size_t record_bytes;
    std::size_t record_stride;
};

std::uint32_t ggml_row_bytes_for(QType q, int k) {
    const std::uint32_t elems = ggml_block_elems(q);
    const std::uint32_t bytes = ggml_block_bytes(q);
    if (elems == 0 || (k % static_cast<int>(elems)) != 0) {
        throw std::invalid_argument("invalid GGML row geometry");
    }
    return static_cast<std::uint32_t>(k / static_cast<int>(elems)) * bytes;
}

std::size_t align_up(std::size_t n, std::size_t a) { return (n + a - 1U) / a * a; }

CaseSpec make_nvfp4_case(const char* name, moe::Geometry g, moe::ExpertActivation act) {
    const std::size_t rec = g.record_bytes();
    return CaseSpec{
        .name          = name,
        .geometry      = g,
        .activation    = act,
        .format        = {.gate_up = QType::NVFP4_MUL, .down = QType::NVFP4_MUL},
        .record_bytes  = rec,
        .record_stride = align_up(rec, 4096U),
    };
}

CaseSpec make_ggml_case(const char* name, moe::Geometry g, QType gu, QType dn) {
    const std::uint32_t gu_rb = ggml_row_bytes_for(gu, g.hidden);
    const std::uint32_t dn_rb = ggml_row_bytes_for(dn, g.intermediate);
    const std::size_t rec     = 2ULL * static_cast<std::size_t>(g.intermediate) * gu_rb +
                                static_cast<std::size_t>(g.hidden) * dn_rb;
    return CaseSpec{
        .name       = name,
        .geometry   = g,
        .activation = moe::ExpertActivation::kA16,
        .format     = {.gate_up = gu, .down = dn, .gate_row_bytes = gu_rb, .down_row_bytes = dn_rb},
        .record_bytes  = rec,
        .record_stride = align_up(rec, 4096U),
    };
}

CaseSpec make_fp8_case(const char* name, moe::Geometry g) {
    const std::uint32_t gu_rb = static_cast<std::uint32_t>(g.hidden);
    const std::uint32_t dn_rb = static_cast<std::uint32_t>(g.intermediate);
    const std::size_t data    = 2ULL * static_cast<std::size_t>(g.intermediate) * gu_rb +
                                static_cast<std::size_t>(g.hidden) * dn_rb;
    const std::size_t tiles   = 3ULL * static_cast<std::size_t>(g.hidden / 128) *
                                static_cast<std::size_t>(g.intermediate / 128);
    const std::size_t rec     = data + tiles * sizeof(std::uint16_t);
    return CaseSpec{
        .name          = name,
        .geometry      = g,
        .activation    = moe::ExpertActivation::kA16,
        .format        = {.gate_up        = QType::FP8_E4M3FN_B128,
                          .down           = QType::FP8_E4M3FN_B128,
                          .gate_row_bytes = gu_rb,
                          .down_row_bytes = dn_rb},
        .record_bytes  = rec,
        .record_stride = align_up(rec, 4096U),
    };
}

CaseSpec make_exl3_case(const char* name, moe::Geometry g, QType q) {
    const auto eg = exl3::expert_geometry(q, 1, static_cast<std::uint64_t>(g.hidden),
                                          static_cast<std::uint64_t>(g.intermediate));
    return CaseSpec{
        .name          = name,
        .geometry      = g,
        .activation    = moe::ExpertActivation::kA16,
        .format        = {.gate_up = q, .down = q},
        .record_bytes  = eg.record_bytes,
        .record_stride = eg.record_stride,
    };
}

std::vector<CaseSpec> builtin_cases() {
    const moe::Geometry g2560 = moe::kGeometries[0]; // 2560 x 640
    const moe::Geometry g4096 = moe::kGeometries[1]; // 4096 x 2048
    const moe::Geometry g5120 = moe::kGeometries[3]; // 5120 x 2304
    return {
        make_nvfp4_case("nvfp4_4096", g4096, moe::ExpertActivation::kA16),
        make_ggml_case("q4k_4096", g4096, QType::GGML_Q4_K, QType::GGML_Q3_K),
        make_ggml_case("q3k_4096", g4096, QType::GGML_Q3_K, QType::GGML_Q3_K),
        make_ggml_case("q2k_4096", g4096, QType::GGML_Q2_K, QType::GGML_Q2_K),
        make_nvfp4_case("nvfp4_2560", g2560, moe::ExpertActivation::kA4),
        make_ggml_case("iq3s_2560", g2560, QType::GGML_IQ3_S, QType::GGML_IQ4_NL),
        make_fp8_case("fp8_2560", g2560),
        make_exl3_case("exl3_2_5_5120", g5120, QType::EXL3_MUL1_2_5),
        make_exl3_case("exl3_3_5120", g5120, QType::EXL3_MUL1_3),
    };
}

double median_of(std::vector<double> v) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2U;
    return (v.size() & 1U) != 0U ? v[m] : 0.5 * (v[m - 1U] + v[m]);
}

void fill_valid_record(const CaseSpec& spec, std::uint8_t* dst, std::mt19937& rng) {
    auto* words = reinterpret_cast<std::uint32_t*>(dst);
    const std::size_t nwords = spec.record_bytes / 4U;
    for (std::size_t i = 0; i < nwords; ++i) { words[i] = rng(); }
    if (spec.record_bytes < spec.record_stride) {
        std::memset(dst + spec.record_bytes, 0, spec.record_stride - spec.record_bytes);
    }
    const auto kind = spec.format.kind();
    if (kind == moe::ExpertBankKind::kNvfp4) {
        // Clamp E4M3 scale bytes (last 16 bytes of each 144-byte unit) to finite non-NaN values.
        const std::size_t units = spec.record_bytes / moe::kUnitBytes;
        for (std::size_t u = 0; u < units; ++u) {
            std::uint8_t* sc = dst + u * moe::kUnitBytes + 128U;
            for (int i = 0; i < 16; ++i) { sc[i] = static_cast<std::uint8_t>(0x38U + (sc[i] & 0x0FU)); }
        }
    } else if (kind == moe::ExpertBankKind::kFp8Block) {
        const std::size_t data =
            2ULL * static_cast<std::size_t>(spec.geometry.intermediate) * spec.format.gate_row_bytes +
            static_cast<std::size_t>(spec.geometry.hidden) * spec.format.down_row_bytes;
        for (std::size_t i = 0; i < data; ++i) {
            if ((dst[i] & 0x7FU) == 0x7FU) { dst[i] = 0x38U; }
        }
        auto* scales = reinterpret_cast<std::uint16_t*>(dst + data);
        const std::size_t nscales = (spec.record_bytes - data) / sizeof(std::uint16_t);
        for (std::size_t i = 0; i < nscales; ++i) { scales[i] = 0x3C00U; } // BF16 ~0.0078
    } else if (kind == moe::ExpertBankKind::kExl3) {
        const auto eg = exl3::expert_geometry(
            spec.format.gate_up, 1, static_cast<std::uint64_t>(spec.geometry.hidden),
            static_cast<std::uint64_t>(spec.geometry.intermediate));
        const std::uint16_t one_f16 = 0x3C00U;
        auto fill_scales = [&](std::size_t base, const exl3::DenseGeometry& dg, int k, int n) {
            auto* suh = reinterpret_cast<std::uint16_t*>(dst + base + dg.suh_offset);
            auto* svh = reinterpret_cast<std::uint16_t*>(dst + base + dg.svh_offset);
            for (int i = 0; i < k; ++i) { suh[i] = one_f16; }
            for (int i = 0; i < n; ++i) { svh[i] = one_f16; }
        };
        fill_scales(0U, eg.gate, spec.geometry.hidden, spec.geometry.intermediate);
        fill_scales(eg.up_offset, eg.gate, spec.geometry.hidden, spec.geometry.intermediate);
        fill_scales(eg.down_offset, eg.down, spec.geometry.intermediate, spec.geometry.hidden);
    } else if (kind == moe::ExpertBankKind::kGgml) {
        // Set every block's FP16 d / dmin header to a small finite value (0x3400 = 0.25) so no NaN
        // or subnormal penalty perturbs CPU/GPU execution.
        auto patch_matrix = [&](std::uint8_t* mat, int rows, std::uint32_t rb, QType q) {
            const std::uint32_t bb = ggml_block_bytes(q);
            const std::uint32_t nb = rb / bb;
            const std::uint16_t d  = 0x3400U;
            for (int r = 0; r < rows; ++r) {
                std::uint8_t* row = mat + static_cast<std::size_t>(r) * rb;
                for (std::uint32_t b = 0; b < nb; ++b) {
                    std::uint8_t* blk = row + static_cast<std::size_t>(b) * bb;
                    if (q == QType::GGML_Q4_K || q == QType::GGML_Q2_K) {
                        std::memcpy(blk, &d, 2);
                        std::memcpy(blk + 2, &d, 2);
                    } else if (q == QType::GGML_Q3_K) {
                        std::memcpy(blk + bb - 2, &d, 2);
                    } else if (q == QType::GGML_IQ3_S || q == QType::GGML_IQ4_NL ||
                               q == QType::GGML_Q8_0) {
                        std::memcpy(blk, &d, 2);
                    }
                }
            }
        };
        const std::size_t gu_bytes =
            static_cast<std::size_t>(spec.geometry.intermediate) * spec.format.gate_row_bytes;
        patch_matrix(dst, spec.geometry.intermediate, spec.format.gate_row_bytes, spec.format.gate_up);
        patch_matrix(dst + gu_bytes, spec.geometry.intermediate, spec.format.gate_row_bytes,
                     spec.format.gate_up);
        patch_matrix(dst + 2U * gu_bytes, spec.geometry.hidden, spec.format.down_row_bytes,
                     spec.format.down);
    }
}

double measure_pcie_link_gbps(cudaStream_t stream) {
    constexpr std::size_t kBytes = 128ULL << 20;
    void* host = nullptr;
    void* dev  = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host, kBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&dev, kBytes));
    std::memset(host, 0x5A, kBytes);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> gbps;
    for (int i = 0; i < 5; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        CUDA_CHECK(cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        gbps.push_back(static_cast<double>(kBytes) / (static_cast<double>(ms) * 1e6));
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(dev));
    CUDA_CHECK(cudaFreeHost(host));
    return median_of(std::move(gbps));
}

struct RowResult {
    int cols              = 1;
    double cpu_us_per_exp = 0.0;
    double cpu_gbps       = 0.0;
    double pcie_us_per_exp = 0.0;
    double pcie_gbps      = 0.0;
    double gpu_us_per_exp = 0.0;
};

struct CaseResult {
    CaseSpec spec;
    std::vector<RowResult> rows;
};

CaseResult run_case(const CaseSpec& spec, int workers, int misses, const std::vector<int>& cols_list,
                    std::size_t cold_bytes, int warmup, int repeat, DeviceContext& device) {
    const int H          = spec.geometry.hidden;
    const auto kind      = spec.format.kind();
    const int pool_count = std::max(misses * 4, static_cast<int>(align_up(cold_bytes, spec.record_stride) /
                                                                 spec.record_stride));
    const std::size_t pool_bytes = static_cast<std::size_t>(pool_count) * spec.record_stride;

    void* host_pool_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_pool_raw, pool_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    auto* host_pool = static_cast<std::uint8_t*>(host_pool_raw);

    std::mt19937 rng(20261219U);
    // Fill two template records and stamp across the rotating pool so setup stays fast (<0.15 s).
    fill_valid_record(spec, host_pool, rng);
    for (int i = 1; i < pool_count; ++i) {
        std::memcpy(host_pool + static_cast<std::size_t>(i) * spec.record_stride, host_pool,
                    spec.record_stride);
    }

    // Prepare BF16 input activations on host and device.
    const int max_cols = *std::max_element(cols_list.begin(), cols_list.end());
    std::vector<std::uint16_t> x_host(static_cast<std::size_t>(max_cols) * H);
    std::uniform_real_distribution<float> dist(-0.25F, 0.25F);
    for (auto& v : x_host) { v = __bfloat16_as_ushort(__float2bfloat16_rn(dist(rng))); }
    std::vector<std::uint16_t> y_host(static_cast<std::size_t>(misses) * max_cols * H, 0);

    // CPU team setup.
    moe::CpuExpertTeam::Options team_opt;
    team_opt.workers    = workers;
    team_opt.isa        = moe::best_cpu_isa();
    team_opt.max_jobs   = std::max(misses, 16);
    team_opt.activation = spec.activation;
    team_opt.bank_mask  = moe::bank_mask_bit(kind);
    team_opt.geometry   = spec.geometry;
    moe::CpuExpertTeam team(team_opt);

    const moe::ExpertScales unit_scales{
        .input_gate = spec.activation == moe::ExpertActivation::kA4 ? 1.0F : 0.0F,
        .input_up   = spec.activation == moe::ExpertActivation::kA4 ? 1.0F : 0.0F,
        .input_down = spec.activation == moe::ExpertActivation::kA4 ? 1.0F : 0.0F,
        .alpha_gate = 1.0F,
        .alpha_up   = 1.0F,
        .alpha_down = 1.0F,
    };

    // GPU buffers for staged (cold PCIe) and resident (VRAM) measurements.
    // We model `experts = pool_count`, `top_k = misses`, routing all `cols` columns to the same
    // `misses` distinct experts per iteration so each iteration runs exactly `misses` jobs of width `cols`.
    const int E     = pool_count;
    const int top_k = misses;

    void* dev_x_raw       = nullptr;
    void* dev_out_raw     = nullptr;
    void* dev_ids_raw     = nullptr;
    void* dev_w_raw       = nullptr;
    void* dev_sg_raw      = nullptr;
    void* dev_frames_raw  = nullptr;
    void* dev_staging_raw = nullptr;
    void* dev_res_raw     = nullptr;
    void* dev_scales_raw  = nullptr;
    void* dev_disp_raw    = nullptr;
    void* dev_ws_raw      = nullptr;

    const std::size_t disp_bytes = ops::moe_dispatch_bytes(E, top_k * max_cols);
    const std::size_t ws_bytes   = ops::moe_experts_workspace_bytes(
        misses, top_k * max_cols, max_cols, spec.activation, moe::WideA16::kExact, spec.geometry,
        kind);
    const std::size_t staging_bytes = static_cast<std::size_t>(misses) * spec.record_stride;

    CUDA_CHECK(cudaMalloc(&dev_x_raw, x_host.size() * sizeof(std::uint16_t)));
    CUDA_CHECK(cudaMalloc(&dev_out_raw, static_cast<std::size_t>(top_k) * max_cols * H * sizeof(std::uint16_t)));
    CUDA_CHECK(cudaMalloc(&dev_ids_raw, static_cast<std::size_t>(top_k) * max_cols * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&dev_w_raw, static_cast<std::size_t>(top_k) * max_cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dev_sg_raw, static_cast<std::size_t>(max_cols) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dev_frames_raw, static_cast<std::size_t>(E) * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMalloc(&dev_staging_raw, staging_bytes));
    CUDA_CHECK(cudaMalloc(&dev_res_raw, staging_bytes));
    CUDA_CHECK(cudaMalloc(&dev_scales_raw, static_cast<std::size_t>(E) * sizeof(moe::ExpertScales)));
    CUDA_CHECK(cudaMalloc(&dev_disp_raw, disp_bytes));
    CUDA_CHECK(cudaMalloc(&dev_ws_raw, std::max<std::size_t>(ws_bytes, 256U)));

    CUDA_CHECK(cudaMemcpy(dev_x_raw, x_host.data(), x_host.size() * sizeof(std::uint16_t),
                          cudaMemcpyHostToDevice));
    std::vector<moe::ExpertScales> scales_host(static_cast<std::size_t>(E), unit_scales);
    CUDA_CHECK(cudaMemcpy(dev_scales_raw, scales_host.data(),
                          scales_host.size() * sizeof(moe::ExpertScales), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev_res_raw, host_pool, staging_bytes, cudaMemcpyHostToDevice));

    // L2 flush buffer (256 MiB) for cold VRAM-resident GPU measurement.
    constexpr std::size_t kL2FlushBytes = 256ULL << 20;
    void* dev_flush_raw                 = nullptr;
    CUDA_CHECK(cudaMalloc(&dev_flush_raw, kL2FlushBytes));

    void* host_dev_ptr = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&host_dev_ptr, host_pool_raw, 0));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    CaseResult result;
    result.spec = spec;

    for (int cols : cols_list) {
        RowResult row;
        row.cols = cols;

        // ---- 1. Cold-DRAM CPU measurement (rotating through pool_count records) ----
        std::vector<moe::CpuExpertJob> jobs(static_cast<std::size_t>(misses));
        for (int j = 0; j < misses; ++j) {
            jobs[j].scales = unit_scales;
            jobs[j].format = spec.format;
            jobs[j].ncols  = cols;
            for (int c = 0; c < cols; ++c) {
                jobs[j].x[c] = x_host.data() + static_cast<std::size_t>(c) * H;
                jobs[j].y[c] = y_host.data() +
                               (static_cast<std::size_t>(j) * max_cols + static_cast<std::size_t>(c)) * H;
            }
        }
        int cursor = 0;
        std::vector<double> cpu_samples;
        for (int it = 0; it < warmup + repeat; ++it) {
            for (int j = 0; j < misses; ++j) {
                const int idx  = (cursor + j) % pool_count;
                jobs[j].record = host_pool + static_cast<std::size_t>(idx) * spec.record_stride;
            }
            cursor = (cursor + misses) % pool_count;
            const auto t0 = Clock::now();
            team.run(jobs);
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            if (it >= warmup) { cpu_samples.push_back(us / static_cast<double>(misses)); }
        }
        row.cpu_us_per_exp = median_of(std::move(cpu_samples));
        row.cpu_gbps       = static_cast<double>(spec.record_bytes) / (row.cpu_us_per_exp * 1e3);

        // ---- 2. Cold-host PCIe staging + GPU compute (frames[e] = -1) ----
        std::vector<std::int32_t> frames_staged(static_cast<std::size_t>(E), -1);
        CUDA_CHECK(cudaMemcpy(dev_frames_raw, frames_staged.data(),
                              frames_staged.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

        ops::MoeDispatch dispatch = ops::carve_moe_dispatch(dev_disp_raw, E, top_k * cols);
        Tensor x_t(dev_x_raw, DType::BF16, {H, cols});
        Tensor out_t(dev_out_raw, DType::BF16, {H, top_k * cols});
        ops::MoeRouting routing{
            .ids         = Tensor(dev_ids_raw, DType::I32, {top_k, cols}),
            .weights     = Tensor(dev_w_raw, DType::FP32, {top_k, cols}),
            .shared_gate = Tensor(dev_sg_raw, DType::FP32, {cols}),
        };

        ops::MoeExpertSource src{};
        src.frame_base    = static_cast<const std::uint8_t*>(dev_res_raw);
        src.frames        = static_cast<const std::int32_t*>(dev_frames_raw);
        src.host_records  = static_cast<const std::uint8_t*>(host_dev_ptr);
        src.record_stride = spec.record_stride;
        src.frame_stride  = spec.record_stride;
        src.scales        = kind == moe::ExpertBankKind::kNvfp4
                                ? static_cast<const moe::ExpertScales*>(dev_scales_raw)
                                : nullptr;
        src.activation    = spec.activation;
        src.wide_a16      = moe::WideA16::kExact;
        src.geometry      = spec.geometry;
        src.staging_base  = static_cast<std::uint8_t*>(dev_staging_raw);
        src.staging_slots = misses;
        src.bank          = ops::MoeWeightBank{
            .gate_up_format = spec.format.gate_up,
            .down_format    = spec.format.down,
            .gate_row_bytes = spec.format.gate_row_bytes,
            .down_row_bytes = spec.format.down_row_bytes,
            .record_bytes   = align_up(spec.record_bytes, 16U),
        };

        std::vector<std::int32_t> ids_host(static_cast<std::size_t>(top_k) * cols);
        std::vector<double> pcie_samples;
        int gpu_cursor = 0;
        for (int it = 0; it < warmup + repeat; ++it) {
            for (int c = 0; c < cols; ++c) {
                for (int j = 0; j < misses; ++j) {
                    ids_host[static_cast<std::size_t>(c) * top_k + j] = (gpu_cursor + j) % pool_count;
                }
            }
            gpu_cursor = (gpu_cursor + misses) % pool_count;
            CUDA_CHECK(cudaMemcpyAsync(dev_ids_raw, ids_host.data(),
                                       ids_host.size() * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, device.stream));
            ops::moe_dispatch(routing, E, dispatch, nullptr, device.stream);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));

            CUDA_CHECK(cudaEventRecord(ev0, device.stream));
            ops::moe_experts(x_t, dispatch, src, top_k, misses, dev_ws_raw, out_t, device.stream);
            CUDA_CHECK(cudaEventRecord(ev1, device.stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (it >= warmup) {
                pcie_samples.push_back(static_cast<double>(ms) * 1e3 / static_cast<double>(misses));
            }
        }
        row.pcie_us_per_exp = median_of(std::move(pcie_samples));
        row.pcie_gbps       = static_cast<double>(spec.record_bytes) / (row.pcie_us_per_exp * 1e3);

        // ---- 3. VRAM-resident GPU compute (frames[0..misses-1] = 0..misses-1, L2 flushed) ----
        std::vector<std::int32_t> frames_res(static_cast<std::size_t>(E), -1);
        for (int j = 0; j < misses; ++j) { frames_res[j] = j; }
        CUDA_CHECK(cudaMemcpy(dev_frames_raw, frames_res.data(),
                              frames_res.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
        for (int c = 0; c < cols; ++c) {
            for (int j = 0; j < misses; ++j) { ids_host[static_cast<std::size_t>(c) * top_k + j] = j; }
        }
        CUDA_CHECK(cudaMemcpy(dev_ids_raw, ids_host.data(), ids_host.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice));
        ops::moe_dispatch(routing, E, dispatch, nullptr, device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));

        ops::MoeExpertSource res_src = src;
        res_src.staging_slots        = 0;
        std::vector<double> gpu_samples;
        for (int it = 0; it < warmup + repeat; ++it) {
            CUDA_CHECK(cudaMemsetAsync(dev_flush_raw, it & 0xFF, kL2FlushBytes, device.stream));
            CUDA_CHECK(cudaEventRecord(ev0, device.stream));
            ops::moe_experts(x_t, dispatch, res_src, top_k, misses, dev_ws_raw, out_t, device.stream);
            CUDA_CHECK(cudaEventRecord(ev1, device.stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0F;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (it >= warmup) {
                gpu_samples.push_back(static_cast<double>(ms) * 1e3 / static_cast<double>(misses));
            }
        }
        row.gpu_us_per_exp = median_of(std::move(gpu_samples));
        result.rows.push_back(row);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(dev_flush_raw));
    CUDA_CHECK(cudaFree(dev_ws_raw));
    CUDA_CHECK(cudaFree(dev_disp_raw));
    CUDA_CHECK(cudaFree(dev_scales_raw));
    CUDA_CHECK(cudaFree(dev_res_raw));
    CUDA_CHECK(cudaFree(dev_staging_raw));
    CUDA_CHECK(cudaFree(dev_frames_raw));
    CUDA_CHECK(cudaFree(dev_sg_raw));
    CUDA_CHECK(cudaFree(dev_w_raw));
    CUDA_CHECK(cudaFree(dev_ids_raw));
    CUDA_CHECK(cudaFree(dev_out_raw));
    CUDA_CHECK(cudaFree(dev_x_raw));
    CUDA_CHECK(cudaFreeHost(host_pool_raw));
    return result;
}

std::vector<int> parse_ints(const std::string& text) {
    std::vector<int> out;
    std::size_t pos = 0;
    while (pos < text.size()) {
        const std::size_t comma = text.find(',', pos);
        const std::string item =
            text.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        const int v = std::stoi(item);
        if (v < 1 || v > moe::kMaxColumns) {
            throw std::invalid_argument("--cols values must be in [1, 8]");
        }
        out.push_back(v);
        if (comma == std::string::npos) { break; }
        pos = comma + 1U;
    }
    return out;
}

int round_to_8(double v) { return static_cast<int>(std::llround(v / 8.0) * 8.0); }

void print_toml_advice(const CaseResult& r, int workers, double link_gbps) {
    const RowResult& narrow = r.rows.front();
    const RowResult& wide   = r.rows.back();
    const double ratio      = narrow.cpu_us_per_exp / std::max(narrow.pcie_us_per_exp, 1e-9);
    const double bw_ratio   = narrow.cpu_gbps / std::max(narrow.pcie_gbps, 1e-9);

    // Hybrid CPU+PCIe helps when cold-DRAM CPU throughput is at least ~50% of PCIe+GPU staged
    // throughput (i.e. cpu_us <= 2.0 * pcie_gpu_us). Below that, waking the per-layer CPU barrier
    // stalls the GPU longer than staging the miss over PCIe.
    const bool use_cpu = ratio <= 2.0 && bw_ratio >= 0.5;
    std::printf("  -> %-13s  ratio(cpu/pcie)=%5.2fx  ", r.spec.name, ratio);
    if (!use_cpu) {
        std::printf("verdict: PURE PCIe+GPU\n");
        std::printf("     toml: cpu-expert-workers = 0 | cpu-expert-jobs = 0 | cpu-pcie-share = \"0\"\n");
        return;
    }
    const double wide_pcie_frac =
        wide.pcie_gbps / std::max(wide.pcie_gbps + wide.cpu_gbps, 1e-9);
    const int wide_share   = std::clamp(round_to_8(256.0 * wide_pcie_frac), 64, 192);
    const int narrow_share = link_gbps >= 40.0 ? std::max(128, wide_share) : wide_share;
    std::printf("verdict: HYBRID CPU+PCIe\n");
    if (narrow_share == wide_share) {
        std::printf("     toml: cpu-expert-workers = %d | cpu-expert-jobs = 16 | cpu-pcie-share = \"%d\"\n",
                    workers, narrow_share);
    } else {
        std::printf("     toml: cpu-expert-workers = %d | cpu-expert-jobs = 16 | cpu-pcie-share = \"%d,%d@4\"\n",
                    workers, narrow_share, wide_share);
    }
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string preset       = "all";
    int workers              = std::min<int>(14, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())));
    int misses               = 4;
    std::vector<int> cols    = {1, 4};
    std::size_t cold_mib     = 512U;
    int warmup               = 2;
    int repeat               = 7;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::printf(
                    "Usage: infernix_moe_cpu_vs_pcie_bench [--preset NAME|all] [--workers N]\n"
                    "       [--misses N] [--cols 1,4] [--cold-mib N] [--warmup N] [--repeat N]\n"
                    "Presets: all, nvfp4_4096, q4k_4096, q3k_4096, q2k_4096, nvfp4_2560,\n"
                    "         iq3s_2560, fp8_2560, exl3_2_5_5120, exl3_3_5120\n");
                return 0;
            }
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            const std::string val = argv[++i];
            if (arg == "--preset") {
                preset = val;
            } else if (arg == "--workers") {
                workers = std::max(1, std::stoi(val));
            } else if (arg == "--misses") {
                misses = std::clamp(std::stoi(val), 1, 16);
            } else if (arg == "--cols") {
                cols = parse_ints(val);
            } else if (arg == "--cold-mib") {
                cold_mib = std::max<std::size_t>(64U, std::stoull(val));
            } else if (arg == "--warmup") {
                warmup = std::max(0, std::stoi(val));
            } else if (arg == "--repeat") {
                repeat = std::max(1, std::stoi(val));
            } else {
                throw std::invalid_argument("unknown argument: " + arg);
            }
        }

        const auto all_cases = builtin_cases();
        std::vector<CaseSpec> selected;
        for (const auto& c : all_cases) {
            if (preset == "all" || preset == c.name) { selected.push_back(c); }
        }
        if (selected.empty()) { throw std::invalid_argument("unknown --preset: " + preset); }

        DeviceContext device(0);
        const double link_gbps = measure_pcie_link_gbps(device.stream);
        std::printf("Hardware: %s | PCIe H2D %.1f GB/s | CPU ISA %s | workers=%d | misses=%d | cold_pool=%zu MiB\n\n",
                    device.props.name, link_gbps, moe::cpu_isa_name(moe::best_cpu_isa()), workers,
                    misses, cold_mib);
        std::printf("%-13s  %9s  %6s  %4s | %9s %7s | %9s %7s | %8s | %6s\n",
                    "preset", "geometry", "MiB/e", "cols", "cpu us/e", "cpuGB/s", "pcie us/e",
                    "pciGB/s", "gpu us/e", "c/p");
        std::printf("-----------------------------------------------------------------------------------------------------\n");

        std::vector<CaseResult> results;
        for (const auto& spec : selected) {
            CaseResult res = run_case(spec, workers, misses, cols, cold_mib << 20, warmup, repeat, device);
            for (const auto& r : res.rows) {
                const double ratio = r.cpu_us_per_exp / std::max(r.pcie_us_per_exp, 1e-9);
                std::printf("%-13s  %4dx%-4d  %6.2f  %4d | %9.1f %7.1f | %9.1f %7.1f | %8.1f | %5.2fx\n",
                            spec.name, spec.geometry.hidden, spec.geometry.intermediate,
                            static_cast<double>(spec.record_bytes) / (1024.0 * 1024.0), r.cols,
                            r.cpu_us_per_exp, r.cpu_gbps, r.pcie_us_per_exp, r.pcie_gbps,
                            r.gpu_us_per_exp, ratio);
            }
            results.push_back(std::move(res));
        }

        std::printf("\nSuggested .toml CPU offload profile settings:\n");
        for (const auto& res : results) { print_toml_advice(res, workers, link_gbps); }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
