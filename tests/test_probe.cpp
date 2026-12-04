#include "probe/probe.h"
#include "probe/sizing.h"
#include "serve/serve_options.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::probe;

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << '\n';
        std::abort();
    }
}

// Writes `toml` to a temporary file and parses it through infernix-serve's strict fail-fast
// option parser so every generated profile is guaranteed to satisfy every required parameter.
serve::ServeOptions parse_generated_toml(const std::string& toml, const std::string& tag) {
    const auto path = std::filesystem::temp_directory_path() /
                      ("infernix_probe_test_" + tag + ".toml");
    {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(ofs), "open temp toml for writing");
        ofs << toml;
    }
    std::string prog = "infernix-serve";
    std::string flag = "--config";
    std::string pstr = path.string();
    char* argv[]     = {prog.data(), flag.data(), pstr.data()};
    serve::ServeOptions opts;
    try {
        opts = serve::parse_serve_options(3, argv);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        throw;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return opts;
}

HardwareProbe make_rtx_pro_6000() {
    HardwareProbe hw;
    hw.device_index         = 0;
    hw.gpu_name             = "NVIDIA RTX PRO 6000 Blackwell";
    hw.compute_major        = 12;
    hw.compute_minor        = 0;
    hw.sm_count             = 188;
    hw.vram_total           = 95ULL * kGiB;
    hw.vram_used            = 1280ULL * kMiB;
    hw.vram_free            = hw.vram_total - hw.vram_used;
    hw.display              = DisplayState::Attached;
    hw.ram_total            = 182ULL * kGiB;
    hw.ram_available        = 160ULL * kGiB;
    hw.ram_commit           = 168ULL * kGiB;
    hw.cpu_threads          = 32;
    hw.h2d_bytes_per_second = 54.0e9;
    hw.pcie_measured        = true;
    return hw;
}

ArtifactSizingInfo make_glm_nvfp4_info() {
    ArtifactSizingInfo info;
    info.summary.family               = "glm5_next";
    info.summary.model_name           = "GLM-5.3-Flash-NVFP4";
    info.summary.native_context       = 1048576;
    info.summary.moe_layers           = 42;
    info.summary.experts_per_layer    = 288;
    info.summary.total_experts        = 12096;
    info.summary.expert_frame_bytes   = 14155776; // ~13.5 MiB
    info.summary.expert_record_stride = 14155776;
    info.summary.has_vision           = true;
    info.summary.ggml_experts         = false;
    info.model_path_display           = "/models/glm.infernix";
    info.dense_weights_bytes          = 16700ULL * kMiB;
    info.expert_banks_bytes           = 12096ULL * 14155776ULL;
    info.pinned_other_bytes           = 1800ULL * kMiB;
    info.spec_resolved                = "dflash2";
    info.draft_model_resolved         = "/models/glm-dflash2.infernix";
    info.vision_enabled               = true;
    info.vision_offload               = true;
    info.supports_elastic_kv          = false;
    info.default_max_context_hi       = 524288;
    info.default_max_context_mid      = 262144;
    info.default_max_context_lo       = 131072;
    info.default_prefill_hi           = 4096;
    info.default_prefill_mid          = 4096;
    info.default_prefill_lo           = 2048;
    info.default_cpu_workers          = 14;
    info.default_cpu_jobs             = 16;
    info.pcie_share_wide              = "128,120@4";
    info.pcie_share_narrow            = "128,64@4";
    return info;
}

DevicePlanCallback make_glm_planner() {
    return [](const CandidatePlan& c) {
        DevicePlanMetrics m;
        // ~6.36 GiB per 1,048,576 tokens in INT8-G64 (~6,512 bytes/token)
        const std::uint64_t kv_bytes = static_cast<std::uint64_t>(c.kv_capacity) * 6512ULL;
        m.kv_bytes             = kv_bytes;
        m.kv_max_bytes         = kv_bytes;
        m.workspace_bytes      = 1536ULL * kMiB;
        m.staging_bytes        = 1024ULL * kMiB;
        m.state_bytes          = 512ULL * kMiB;
        m.io_bytes             = 256ULL * kMiB;
        m.draft_bytes          = 192ULL * kMiB;
        m.prefix_bytes         = 64ULL * kMiB;
        m.residency_bytes      = 32ULL * kMiB;
        m.expert_record_stride = 14155776;
        m.expert_frame_bytes   = 14155776;
        m.prefix_slab_bytes    = 416ULL * 1024ULL;
        m.prefix_image_bytes   = 181ULL * kMiB;
        m.max_frames           = 12096;
        m.graph_bound          = 42;
        m.elastic_kv           = false;
        return m;
    };
}

ArtifactSizingInfo make_qwen4_nvfp4_info() {
    ArtifactSizingInfo info;
    info.summary.family               = "qwen4";
    info.summary.model_name           = "Qwen3.8-Flash-Next-NVFP4";
    info.summary.native_context       = 262144;
    info.summary.moe_layers           = 48;
    info.summary.experts_per_layer    = 512;
    info.summary.total_experts        = 24576;
    info.summary.expert_frame_bytes   = 2764800; // ~2.64 MiB
    info.summary.expert_record_stride = 2764800;
    info.summary.has_vision           = true;
    info.summary.has_proposal_head    = true;
    info.summary.has_ngram_table      = true;
    info.model_path_display           = "/models/qwen4.infernix";
    info.resolved_ngram_volume        = "/models/qwen4.ngram";
    info.ngram_volume_found           = true;
    info.dense_weights_bytes          = 5250ULL * kMiB;
    info.expert_banks_bytes           = 24576ULL * 2764800ULL;
    info.pinned_other_bytes           = 1400ULL * kMiB;
    info.ngram_cache_bytes            = 170ULL * kMiB;
    info.ngram_resident_bytes         = 102ULL * kGiB;
    info.spec_resolved                = "dflash2";
    info.draft_model_resolved         = "/models/qwen4-dflash2.infernix";
    info.lm_head_draft                = true;
    info.vision_enabled               = true;
    info.vision_offload               = true;
    info.supports_elastic_kv          = true;
    info.default_max_context_hi       = 262144;
    info.default_max_context_mid      = 131072;
    info.default_max_context_lo       = 65536;
    info.default_prefill_hi           = 16384;
    info.default_prefill_mid          = 8192;
    info.default_prefill_lo           = 4096;
    info.default_cpu_workers          = 14;
    info.default_cpu_jobs             = 16;
    info.pcie_share_wide              = "104";
    info.pcie_share_narrow            = "85,51@8";
    return info;
}

DevicePlanCallback make_qwen4_planner() {
    return [](const CandidatePlan& c) {
        DevicePlanMetrics m;
        // ~3.29 GiB per 262,144 tokens in INT8-G64 (~13,470 bytes/token)
        const std::uint64_t kv_max  = static_cast<std::uint64_t>(c.kv_capacity) * 13470ULL;
        const std::uint64_t kv_base = std::min<std::uint64_t>(kv_max, 65536ULL * 13470ULL);
        m.kv_bytes             = c.resident_experts ? kv_max : kv_base;
        m.kv_max_bytes         = kv_max;
        m.workspace_bytes      = 1024ULL * kMiB;
        m.staging_bytes        = 256ULL * kMiB;
        m.state_bytes          = 256ULL * kMiB;
        m.io_bytes             = 128ULL * kMiB;
        m.residency_bytes      = 32ULL * kMiB;
        m.expert_record_stride = 2764800;
        m.expert_frame_bytes   = 2764800;
        m.prefix_slab_bytes    = 864ULL * 1024ULL;
        m.prefix_image_bytes   = 150ULL * kMiB;
        m.max_frames           = 24576;
        m.graph_bound          = 108;
        m.elastic_kv           = !c.resident_experts && kv_max > kv_base;
        return m;
    };
}

void test_96gb_glm_partial_offload() {
    const auto hw   = make_rtx_pro_6000();
    const auto info = make_glm_nvfp4_info();
    ProbeRequest req;
    req.artifact_path     = "/models/glm.infernix";
    req.draft_model_path  = "/models/glm-dflash2.infernix";
    req.served_model_name = "glm-5.3-flash";

    const ProbeResult res = recommend_from_sizing(hw, req, info, make_glm_planner());
    require(res.fits, "96 GB GLM fits");
    require(res.profile.max_context == 524288, "GLM max_context 524288");
    require(res.profile.kv_capacity == 1048576, "GLM kv_capacity 1048576");
    require(res.profile.max_concurrency == 6, "GLM max_concurrency 6");
    require(res.profile.vram_headroom_mib == 1024, "display + fixed KV headroom 1024");
    require(res.profile.cpu_pcie_share == "128,120@4", "wide PCIe share for GLM NVFP4");
    require(res.memory.vram_percent >= 35 && res.memory.vram_percent <= 42, "GLM VRAM share ~38-39%");
    require(res.memory.ram_percent + res.memory.vram_percent == 100, "all remaining GLM experts in RAM");
    require(res.memory.ssd_percent == 0, "no SSD spill on 182 GiB host");
    require(res.memory.projected_vram_bytes <= res.memory.vram_cap_bytes, "within VRAM cap");

    const auto parsed = parse_generated_toml(res.toml, "glm96");
    require(parsed.kv_cache == KvCacheStorage::Int8Group64, "parsed int8 kv");
    require(parsed.max_context == 524288, "parsed max_context");
    require(parsed.kv_capacity == 1048576, "parsed kv_capacity");
    require(parsed.max_concurrency == 6, "parsed max_concurrency");
    require(parsed.speculative.backend == SpeculativeBackend::DFlash2, "parsed dflash2");
    require(parsed.speculative.draft_tokens_auto, "parsed draft-tokens auto");
    require(parsed.enable_vision && parsed.vision_offload, "parsed vision offload");
    require(parsed.served_model_names.size() == 1 && parsed.served_model_names[0] == "glm-5.3-flash",
            "parsed served-model-name");
}

void test_96gb_qwen4_full_vram_resident() {
    const auto hw   = make_rtx_pro_6000();
    const auto info = make_qwen4_nvfp4_info();
    ProbeRequest req;
    req.artifact_path     = "/models/qwen4.infernix";
    req.draft_model_path  = "/models/qwen4-dflash2.infernix";
    req.ngram_volume_path = "/models/qwen4.ngram";

    const ProbeResult res = recommend_from_sizing(hw, req, info, make_qwen4_planner());
    require(res.fits, "96 GB Qwen4 fits");
    require(res.profile.experts == "vram=100%", "Qwen4 100% VRAM resident");
    require(res.profile.max_context == 262144, "Qwen4 max_context 262144");
    require(res.profile.kv_capacity >= 5U * 262144U, "Qwen4 maximizes resident KV multiple (5x-6x)");
    require(res.profile.prefill_chunk == 16384, "Qwen4 prefill_chunk 16384");
    require(res.profile.lm_head_draft, "Qwen4 proposal head enabled");
    require(res.profile.ngram_residency == "volume", "Qwen4 volume ngram residency");
    require(res.profile.cpu_pcie_share == "104", "wide PCIe share for Qwen4 NVFP4");
    require(res.memory.ram_experts == 0 && res.memory.ssd_experts == 0, "0 RAM/SSD experts when 100% VRAM");

    const auto parsed = parse_generated_toml(res.toml, "qwen96");
    require(parsed.experts == "vram=100%", "parsed vram=100%");
    require(parsed.ngram_residency == NgramResidency::Volume, "parsed ngram volume");
    require(parsed.speculative.proposal_head == ProposalHead::Optimized, "parsed lm-head-draft");
}

void test_32gb_narrow_pcie_tight_ram_ssd_tier() {
    HardwareProbe hw;
    hw.device_index         = 0;
    hw.gpu_name             = "NVIDIA GeForce RTX 5090";
    hw.compute_major        = 12;
    hw.compute_minor        = 0;
    hw.sm_count             = 170;
    hw.vram_total           = 32ULL * kGiB;
    hw.vram_used            = 1024ULL * kMiB;
    hw.vram_free            = hw.vram_total - hw.vram_used;
    hw.display              = DisplayState::Attached;
    hw.ram_total            = 64ULL * kGiB;
    hw.ram_available        = 48ULL * kGiB;
    hw.ram_commit           = 56ULL * kGiB;
    hw.cpu_threads          = 16;
    hw.h2d_bytes_per_second = 27.5e9; // PCIe x8 (< 40 GB/s)
    hw.pcie_measured        = true;

    const auto info = make_qwen4_nvfp4_info();
    ProbeRequest req;
    req.artifact_path     = "/models/qwen4.infernix";
    req.draft_model_path  = "/models/qwen4-dflash2.infernix";
    req.ngram_volume_path = "/models/qwen4.ngram";

    const ProbeResult res = recommend_from_sizing(hw, req, info, make_qwen4_planner());
    require(res.fits, "32 GB Qwen4 fits via 3-tier offload");
    require(res.profile.max_concurrency == 2, "32 GB card scales concurrency to 2");
    require(res.profile.prefill_chunk == 8192, "32 GB Qwen4 scales prefill chunk to 8192");
    require(res.profile.vram_headroom_mib == 512, "display + elastic KV headroom 512");
    require(res.profile.cpu_pcie_share == "85,51@8", "narrow PCIe share (< 40 GB/s)");
    require(res.memory.vram_percent > 0 && res.memory.vram_percent < 50, "partial VRAM share on 32 GB");
    require(res.memory.ram_percent > 0 && res.memory.ssd_percent > 0, "tight RAM triggers SSD tier");
    require(res.memory.vram_percent + res.memory.ram_percent + res.memory.ssd_percent == 100,
            "3-tier percentages sum to 100%");

    const auto parsed = parse_generated_toml(res.toml, "qwen32");
    require(parsed.max_concurrency == 2, "parsed concurrency 2");
    require(parsed.cpu_pcie_share == "85,51@8", "parsed narrow pcie share");
}

void test_reserve_gaming_and_headless() {
    auto hw = make_rtx_pro_6000();
    hw.display = DisplayState::Headless;
    const auto info = make_qwen4_nvfp4_info();
    ProbeRequest req;
    req.artifact_path     = "/models/qwen4.infernix";
    req.draft_model_path  = "/models/qwen4-dflash2.infernix";
    req.ngram_volume_path = "/models/qwen4.ngram";
    req.reserve_vram_gib  = 32.0;
    req.reserve_ram_gib   = 24.0;

    const ProbeResult res = recommend_from_sizing(hw, req, info, make_qwen4_planner());
    require(res.fits, "96 GB card with 32 GB VRAM reserve fits");
    require(res.profile.vram_headroom_mib == 256, "headless GPU uses 256 MiB headroom");
    require(res.memory.vram_percent < 100 && res.memory.vram_percent >= 55,
            "32 GB reserve trims Qwen4 VRAM share cleanly");
    require(res.memory.projected_vram_bytes <= res.memory.vram_cap_bytes, "respects reserve cap");

    const auto parsed = parse_generated_toml(res.toml, "gaming_headless");
    require(parsed.vram_headroom_bytes == 256ULL * kMiB, "parsed headless 256 MiB headroom");
}

void test_unfit_impossible_vram() {
    auto hw = make_rtx_pro_6000();
    hw.vram_total = 16ULL * kGiB;
    hw.vram_used  = 1ULL * kGiB;
    hw.vram_free  = 15ULL * kGiB;

    const auto info = make_glm_nvfp4_info(); // 16.7 GiB dense weights alone exceed 15 GiB free
    ProbeRequest req;
    req.artifact_path    = "/models/glm.infernix";
    req.draft_model_path = "/models/glm-dflash2.infernix";

    const ProbeResult res = recommend_from_sizing(hw, req, info, make_glm_planner());
    require(!res.fits, "16 GB card cannot fit 16.7 GiB dense weights");
    require(!res.warnings.empty(), "unfit result populates actionable warning");
    const auto j = to_json(res);
    require(j.at("fits").get<bool>() == false, "JSON reflects fits=false");
    require(!j.at("toml").get<std::string>().empty(), "JSON still includes TOML");
    const std::string human = format_human_report(res);
    require(human.find("DOES NOT FIT") != std::string::npos, "human report flags DOES NOT FIT");
}

void test_cli_out_refuses_overwrite_without_force() {
    const auto existing = std::filesystem::temp_directory_path() / "infernix_probe_existing_test.toml";
    {
        std::ofstream ofs(existing, std::ios::binary | std::ios::trunc);
        ofs << "sentinel = true\n";
    }
    std::string model_arg = "/nonexistent/model.infernix";
    std::string out_flag  = "--out";
    std::string out_val   = existing.string();
    char* argv[]          = {model_arg.data(), out_flag.data(), out_val.data()};
    const int rc          = run_probe_cli(3, argv, "infernix probe");
    require(rc == 1, "--out refuses overwrite of existing file without --force before probing");

    // Verify original file contents were untouched.
    {
        std::ifstream ifs(existing);
        std::string line;
        std::getline(ifs, line);
        require(line == "sentinel = true", "existing file preserved");
    }
    std::error_code ec;
    std::filesystem::remove(existing, ec);
}

void test_cap_explanations_and_uncapped_values() {
    // 1. Tighter spare host RAM triggers the 50% host-context-mib cap with explicit uncapped target.
    auto hw_glm          = make_rtx_pro_6000();
    hw_glm.ram_available = 148ULL * kGiB;
    hw_glm.ram_commit    = 156ULL * kGiB;
    ProbeRequest glm_req;
    glm_req.artifact_path    = "/models/glm.infernix";
    glm_req.draft_model_path = "/models/glm-dflash2.infernix";

    const ProbeResult glm_res =
        recommend_from_sizing(hw_glm, glm_req, make_glm_nvfp4_info(), make_glm_planner());
    require(glm_res.fits, "GLM with tighter RAM fits");
    require(!glm_res.memory.vram_cap_reason.empty(), "VRAM cap reason populated");
    require(glm_res.memory.host_prefix_uncapped_bytes > glm_res.memory.host_prefix_bytes,
            "uncapped host prefix exceeds capped value");
    require(!glm_res.memory.host_prefix_cap_reason.empty(), "host prefix cap reason populated");
    require(glm_res.toml.find("# Capped from ") != std::string::npos,
            "TOML comments explain host-context-mib cap");
    const std::string human = format_human_report(glm_res);
    require(human.find("capped from ") != std::string::npos,
            "human report displays uncapped host prefix target and reason");
    const auto j = to_json(glm_res);
    require(j["memory"]["host_prefix_uncapped_bytes"].get<std::uint64_t>() ==
                glm_res.memory.host_prefix_uncapped_bytes,
            "JSON exposes host_prefix_uncapped_bytes");
    require(!j["memory"]["host_prefix_cap_reason"].get<std::string>().empty(),
            "JSON exposes host_prefix_cap_reason");
    (void)parse_generated_toml(glm_res.toml, "glm_capped_note");

    // 2. Resident Qwen4 stepping down from 6x to 5x explains the uncapped uncontested KV target.
    const auto hw_q4 = make_rtx_pro_6000();
    ProbeRequest q4_req;
    q4_req.artifact_path     = "/models/qwen4.infernix";
    q4_req.draft_model_path  = "/models/qwen4-dflash2.infernix";
    q4_req.ngram_volume_path = "/models/qwen4.ngram";
    const ProbeResult q4_res =
        recommend_from_sizing(hw_q4, q4_req, make_qwen4_nvfp4_info(), make_qwen4_planner());
    require(q4_res.profile.kv_capacity == 5U * 262144U, "Qwen4 stepped down to 5x under 95% cap");
    require(q4_res.memory.kv_capacity_uncapped == 6U * 262144U,
            "Qwen4 records uncapped 6x uncontested KV target");
    require(!q4_res.memory.kv_capacity_cap_reason.empty(), "Qwen4 records KV step-down reason");
    require(q4_res.toml.find("# Stepped down from 1572864 to 1310720") != std::string::npos,
            "TOML comments explain KV step-down");
    (void)parse_generated_toml(q4_res.toml, "q4_stepped_note");
}

void test_device_busy_message_formatting() {
    const std::vector<ActiveGpuProcess> procs = {
        ActiveGpuProcess{
            .pid             = 4242,
            .name            = "infernix-serve",
            .used_vram_bytes = 89ULL * kGiB + 400ULL * kMiB,
            .vram_known      = true,
        },
        ActiveGpuProcess{
            .pid             = 5151,
            .name            = "python3",
            .used_vram_bytes = 512ULL * kMiB,
            .vram_known      = true,
        },
        ActiveGpuProcess{
            .pid             = 6161,
            .name            = "",
            .used_vram_bytes = 0,
            .vram_known      = false,
        },
    };
    const std::string msg = format_device_busy_message(0, procs);
    require(msg.find("GPU 0 already has active compute workload(s)") != std::string::npos,
            "busy message names GPU");
    require(msg.find("infernix-serve (PID 4242, 89.39 GiB VRAM)") != std::string::npos,
            "busy message formats GiB process");
    require(msg.find("python3 (PID 5151, 512 MiB VRAM)") != std::string::npos,
            "busy message formats MiB process");
    require(msg.find("unknown (PID 6161, VRAM unknown)") != std::string::npos,
            "busy message handles empty name and unknown VRAM");
    require(msg.find("infernix-monitor unload") != std::string::npos,
            "busy message guides user to unload");
    require(msg.find("--allow-busy") != std::string::npos,
            "busy message mentions --allow-busy override");

    // Lightweight C+G desktop GUI apps (< 1 GiB) are filtered out; pure C and heavy C+G stay.
    const std::vector<ActiveGpuProcess> mixed = {
        ActiveGpuProcess{.pid = 100, .name = "chrome", .used_vram_bytes = 140ULL * kMiB,
                         .vram_known = true, .has_graphics = true},
        ActiveGpuProcess{.pid = 101, .name = "ptyxis", .used_vram_bytes = 48ULL * kMiB,
                         .vram_known = true, .has_graphics = true},
        ActiveGpuProcess{.pid = 102, .name = "game", .used_vram_bytes = 6ULL * kGiB,
                         .vram_known = true, .has_graphics = true},
        ActiveGpuProcess{.pid = 103, .name = "infernix-serve", .used_vram_bytes = 90ULL * kGiB,
                         .vram_known = true, .has_graphics = false},
        ActiveGpuProcess{.pid = 104, .name = "cuda-init", .used_vram_bytes = 300ULL * kMiB,
                         .vram_known = true, .has_graphics = false},
    };
    const auto filtered = filter_blocking_compute_processes(mixed);
    require(filtered.size() == 3, "filters out lightweight C+G desktop apps");
    require(filtered[0].pid == 102 && filtered[1].pid == 103 && filtered[2].pid == 104,
            "retains heavy C+G and all pure C processes");
}

} // namespace

int main() {
    test_96gb_glm_partial_offload();
    test_96gb_qwen4_full_vram_resident();
    test_32gb_narrow_pcie_tight_ram_ssd_tier();
    test_reserve_gaming_and_headless();
    test_unfit_impossible_vram();
    test_cli_out_refuses_overwrite_without_force();
    test_cap_explanations_and_uncapped_values();
    test_device_busy_message_formatting();
    std::cout << "all probe tests passed\n";
    return 0;
}
