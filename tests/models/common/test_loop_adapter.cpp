// Unit tests for centralized model-agnostic loop infrastructure (src/models/common/loop/):
//   - build_loop_schedule: identity (T=1), looped (T=2, T=3), per-kind sequential state slots, flags.
//   - probe_loop_adapter + load_loop_adapter: synthetic alesha-v3 and looped-v1 safetensors + json
//     checkpoints, norm weight centering, pass-gate pre-folding, horizon clamping, B transpose,
//     split_interleaved de-interleaving, device_bytes accounting, dflash_bridges ignore, and error checks.

#include "models/common/loop/gated_workspace_adapter.h"
#include "models/common/loop/safetensors.h"
#include "models/common/loop/schedule.h"

#include "core/device.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::common::loop;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void check_near(float got, float want, float tol, const char* msg) {
    if (!std::isfinite(got) || std::fabs(got - want) > tol) {
        std::fprintf(stderr, "FAIL: %s (got=%.6g want=%.6g)\n", msg, got, want);
        ++g_failures;
    }
}

struct TensorSpec {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> data;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<TensorSpec>& tensors) {
    nlohmann::json hdr = nlohmann::json::object();
    std::uint64_t off  = 0;
    for (const auto& t : tensors) {
        const std::uint64_t nbytes = t.data.size() * sizeof(float);
        hdr[t.name] = {{"dtype", "F32"}, {"shape", t.shape}, {"data_offsets", {off, off + nbytes}}};
        off += nbytes;
    }
    const std::string hdr_str = hdr.dump();
    const std::uint64_t hlen  = hdr_str.size();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
    if (!out) { throw std::runtime_error("failed writing synthetic safetensors"); }
}

std::vector<float> download_f32(const Tensor& t) {
    std::vector<float> host(static_cast<std::size_t>(t.numel()));
    CUDA_CHECK(cudaMemcpy(host.data(), t.data, host.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
}

void test_schedule() {
    // 48 physical layers: pattern GDN(1), GDN(1), GDN(1), Attn(0) repeated 12 times.
    std::vector<std::uint8_t> kinds(48, 1);
    for (std::uint32_t i = 3; i < 48; i += 4) { kinds[i] = 0; }

    // T = 1 identity.
    const LoopSchedule s1 = build_loop_schedule(48, kinds, {16, 32, 1});
    check(!s1.looped(), "T=1 must not be looped");
    check(s1.virtual_layers() == 48, "T=1 virtual layers");
    check(s1.state_count(1) == 36 && s1.state_count(0) == 12, "T=1 state counts");

    // T = 2: 48 + 16 = 64 virtual layers (48 GDN, 16 Attn).
    const LoopSchedule s2 = build_loop_schedule(48, kinds, {16, 32, 2});
    check(s2.looped(), "T=2 must be looped");
    check(s2.virtual_layers() == 64, "T=2 virtual layers");
    check(s2.state_count(1) == 48 && s2.state_count(0) == 16, "T=2 state counts");
    check(s2.steps[15].save_anchor_after, "L15 saves anchor");
    check(!s2.steps[16].run_workspace_entry, "core pass 0 does not run workspace entry");
    check(s2.steps[31].save_mprev_after && !s2.steps[31].is_final_core_pass,
          "L31 pass 0 saves m_prev and is not final core pass");
    check(s2.steps[32].physical_layer == 16 && s2.steps[32].pass == 1 &&
              s2.steps[32].core_step == 0 && s2.steps[32].run_workspace_entry,
          "v32 starts core pass 1 with workspace entry");
    check(!s2.steps[25].is_final_pass_for_layer && s2.steps[25 + 16].is_final_pass_for_layer,
          "L25 final pass tap only on pass 1");
    check(s2.steps[47].physical_layer == 31 && s2.steps[47].save_mprev_after &&
              s2.steps[47].is_final_core_pass,
          "v47 ends final core pass");
    check(s2.steps[48].physical_layer == 32 && s2.steps[48].pass == 0 &&
              s2.steps[48].core_step == -1 && s2.steps[48].is_final_pass_for_layer,
          "v48 begins coda on pass 0");

    // Verify sequential state slots for both kinds.
    std::uint32_t next_attn = 0, next_gdn = 0;
    for (std::uint32_t v = 0; v < s2.virtual_layers(); ++v) {
        const auto& st = s2.steps[v];
        check(st.virtual_layer == v, "virtual_layer sequential");
        check(st.kind == s2.state_layer_kinds[v], "state_layer_kinds matches step.kind");
        if (st.kind == 0) {
            check(st.state_slot == next_attn++, "attn state_slot sequential");
        } else {
            check(st.state_slot == next_gdn++, "gdn state_slot sequential");
        }
    }

    // T = 3: 48 + 32 = 80 virtual layers (60 GDN, 20 Attn).
    const LoopSchedule s3 = build_loop_schedule(48, kinds, {16, 32, 3});
    check(s3.virtual_layers() == 80, "T=3 virtual layers");
    check(s3.state_count(1) == 60 && s3.state_count(0) == 20, "T=3 state counts");
}

void test_v3_and_v1_adapters(const std::filesystem::path& tmpdir) {
    // Small synthetic geometry: L=6, H=8, S=2 (hc_dim=16), core=[2, 4), coda_lora_layers=1 (L4).
    const LoopModelGeometry geom{.num_layers = 6, .hidden_size = 8, .streams = 2};
    constexpr int hc_dim = 16;
    constexpr int R_we   = 4;
    constexpr int R_mx   = 4;
    constexpr int R_lora = 2;
    constexpr int n_slots = 3;

    // Targets: slot 0 = plain [8, 8], slot 1 = split_interleaved (G=2, D=4 -> out=16 -> two [8, R]).
    const std::array<LoraTargetSpec, 2> targets{{
        {0, "self_attn.k_proj"},
        {1, "self_attn.q_proj", true, 2, 4},
    }};

    // ---- 1. Synthetic alesha-v3 checkpoint ----
    {
        const auto st_path   = tmpdir / "synth_v3.safetensors";
        const auto json_path = tmpdir / "synth_v3.json";

        std::vector<TensorSpec> ts;
        ts.push_back({"workspace_entry.norm_s.weight", {hc_dim}, std::vector<float>(hc_dim, 1.25F)});
        ts.push_back({"workspace_entry.norm_a.weight", {hc_dim}, std::vector<float>(hc_dim, 0.75F)});
        ts.push_back({"workspace_entry.entry_a", {R_we, 2 * hc_dim}, std::vector<float>(R_we * 2 * hc_dim, 0.1F)});
        ts.push_back({"workspace_entry.entry_b", {hc_dim, R_we}, std::vector<float>(hc_dim * R_we, 0.2F)});
        ts.push_back({"workspace_entry.g_state_base", {hc_dim}, std::vector<float>(hc_dim, 0.3F)});
        ts.push_back({"workspace_entry.g_mix_base", {hc_dim}, std::vector<float>(hc_dim, 0.4F)});
        std::vector<float> gsp(n_slots * hc_dim, 0.0F), gsr(n_slots * hc_dim, 0.0F);
        std::vector<float> gmp(n_slots * hc_dim, 0.0F), gmr(n_slots * hc_dim, 0.0F);
        for (int sl = 0; sl < n_slots; ++sl) {
            for (int j = 0; j < hc_dim; ++j) {
                gsp[sl * hc_dim + j] = 0.1F * static_cast<float>(sl + 1);
                gsr[sl * hc_dim + j] = 0.05F * static_cast<float>(sl + 1);
                gmp[sl * hc_dim + j] = 0.2F * static_cast<float>(sl);
                gmr[sl * hc_dim + j] = 0.01F * static_cast<float>(sl);
            }
        }
        ts.push_back({"workspace_entry.g_state_pass", {n_slots, hc_dim}, gsp});
        ts.push_back({"workspace_entry.g_state_rem", {n_slots, hc_dim}, gsr});
        ts.push_back({"workspace_entry.g_mix_pass", {n_slots, hc_dim}, gmp});
        ts.push_back({"workspace_entry.g_mix_rem", {n_slots, hc_dim}, gmr});

        // Core step 0 (L2) mixer + split q_proj LoRA; Core step 1 (L3) mixer + plain k_proj LoRA.
        for (int step = 0; step < 2; ++step) {
            const std::string p = "core_steps." + std::to_string(step) + ".mixer.";
            ts.push_back({p + "norm.weight", {hc_dim}, std::vector<float>(hc_dim, 1.1F)});
            ts.push_back({p + "mix_a", {R_mx, hc_dim}, std::vector<float>(R_mx * hc_dim, 0.1F)});
            ts.push_back({p + "mix_b", {hc_dim, R_mx}, std::vector<float>(hc_dim * R_mx, 0.2F)});
            ts.push_back({p + "gamma", {hc_dim}, std::vector<float>(hc_dim, 0.5F)});
            ts.push_back({p + "delta_kappa", {hc_dim}, std::vector<float>(hc_dim, -0.1F)});
            ts.push_back({p + "gamma_pass", {n_slots, hc_dim}, std::vector<float>(n_slots * hc_dim, 0.05F)});
            ts.push_back({p + "gamma_rem", {n_slots, hc_dim}, std::vector<float>(n_slots * hc_dim, 0.02F)});
            ts.push_back({p + "dkappa_pass", {n_slots, hc_dim}, std::vector<float>(n_slots * hc_dim, 0.01F)});
            ts.push_back({p + "dkappa_rem", {n_slots, hc_dim}, std::vector<float>(n_slots * hc_dim, 0.03F)});
        }

        // L2 split q_proj: raw_b [16, 2] where row o has value (o + 1) * (r + 1).
        {
            const std::string p = "core_steps.0.layer.self_attn.q_proj.";
            ts.push_back({p + "lora_a", {R_lora, 8}, std::vector<float>(R_lora * 8, 1.0F)});
            std::vector<float> raw_b(16 * R_lora);
            for (int o = 0; o < 16; ++o) {
                for (int r = 0; r < R_lora; ++r) {
                    raw_b[o * R_lora + r] = static_cast<float>((o + 1) * (r + 1));
                }
            }
            ts.push_back({p + "lora_b", {16, R_lora}, raw_b});
            std::vector<float> pd(n_slots * R_lora, 0.0F), rd(n_slots * R_lora, 0.0F);
            // Slot 0: pd=[0.5, 0.25], rd=[0.25, 0.5]; Slot 1: pd=[1.0, 0.0], rd=[0.0, 1.0].
            pd[0] = 0.5F; pd[1] = 0.25F; rd[0] = 0.25F; rd[1] = 0.5F;
            pd[2] = 1.0F; pd[3] = 0.0F;  rd[2] = 0.0F;  rd[3] = 1.0F;
            ts.push_back({p + "pass_delta", {n_slots, R_lora}, pd});
            ts.push_back({p + "rem_delta", {n_slots, R_lora}, rd});
        }
        // Coda L4 k_proj static LoRA + ignored dflash_bridges tensor.
        {
            const std::string p = "coda.0.self_attn.k_proj.";
            ts.push_back({p + "lora_a", {R_lora, 8}, std::vector<float>(R_lora * 8, 0.5F)});
            ts.push_back({p + "lora_b", {8, R_lora}, std::vector<float>(8 * R_lora, 2.0F)});
            ts.push_back({"dflash_bridges.layer_3.norm.weight", {8}, std::vector<float>(8, 1.0F)});
        }
        write_safetensors(st_path, ts);

        nlohmann::json meta = {
            {"version", 3},
            {"T_max", 4},
            {"sha256", "deadbeef"},
            {"loop_config", {
                {"mode", "gated_workspace"},
                {"core_start", 2},
                {"core_end", 4},
                {"num_passes", 3},
                {"max_passes", 8},
                {"hc_count", 2},
                {"hidden_size", 8},
                {"lora_alpha", 4.0},
                {"coda_lora_layers", 1},
                {"per_pass_conditioning", true},
                {"loop_cd_omega", 0.0},
                {"loop_cd_ref", "prev"},
            }},
        };
        std::ofstream(json_path) << meta.dump(2);

        const LoopAdapterConfig cfg = probe_loop_adapter(st_path, 0U, std::nullopt, geom, targets);
        check(cfg.is_v3_schema && cfg.mul_ref_rms && cfg.mixer_core_exit && cfg.cd_global_rms,
              "v3 schema defaults");
        check(cfg.num_passes == 3U && cfg.extra_passes() == 2U, "v3 num_passes=3");
        check(cfg.fingerprint_id == "deadbeef", "v3 json sha256 fingerprint");
        check(cfg.device_bytes > 0U, "v3 device_bytes nonzero");

        const LoopAdapterWeights w = load_loop_adapter(st_path, cfg, geom, targets, 2);
        check(w.device_bytes() == cfg.device_bytes, "v3 planned == actual device_bytes");

        // Verify v3 norm weights stay 1.0-centered (not +1 shifted).
        const auto ns_w = download_f32(w.workspace_entry(0).norm_s_w);
        check_near(ns_w[0], 1.25F, 1e-6F, "v3 norm_s_w unshifted");

        // Verify workspace_entry gs_eff for T=3, p=1 (p_idx=0, rem_idx=1): tanh(0.3 + 0.1 + 0.1) = tanh(0.5).
        const auto gs_p1 = download_f32(w.workspace_entry(0).gs_eff);
        check_near(gs_p1[0], std::tanh(0.5F), 1e-6F, "v3 gs_eff pass 1");
        // p=2 (p_idx=1, rem_idx=0): tanh(0.3 + 0.2 + 0.05) = tanh(0.55).
        const auto gs_p2 = download_f32(w.workspace_entry(1).gs_eff);
        check_near(gs_p2[0], std::tanh(0.55F), 1e-6F, "v3 gs_eff pass 2");

        // Verify split_interleaved on L2 pass 1 (p_idx=0, rem_idx=1):
        // alpha/rank = 4/2 = 2.0; r=0 scale = 2*(1 + 0.5 + 0.0) = 3.0; r=1 scale = 2*(1 + 0.25 + 1.0) = 4.5.
        // Group 0: q rows [0..3] from raw rows [0..3]; gate rows [0..3] from raw rows [4..7].
        // Group 1: q rows [4..7] from raw rows [8..11]; gate rows [4..7] from raw rows [12..15].
        const LoraPairView* q_p1 = w.lora(1, 2, 1);
        check(q_p1 != nullptr && q_p1->is_split(), "L2 q_proj split present on pass 1");
        if (q_p1 != nullptr && q_p1->is_split()) {
            const auto b_q    = download_f32(q_p1->b_eff);
            const auto b_gate = download_f32(q_p1->b_eff_split);
            // Column-major [8, 2]: element (row, r) is at [r * 8 + row].
            // Group 1, d=1 -> row=5: q came from raw o=9 (val 10*(r+1)), gate came from raw o=13 (val 14*(r+1)).
            check_near(b_q[0 * 8 + 5], 10.0F * 3.0F, 1e-5F, "split q r=0 row=5");
            check_near(b_q[1 * 8 + 5], 20.0F * 4.5F, 1e-5F, "split q r=1 row=5");
            check_near(b_gate[0 * 8 + 5], 14.0F * 3.0F, 1e-5F, "split gate r=0 row=5");
            check_near(b_gate[1 * 8 + 5], 28.0F * 4.5F, 1e-5F, "split gate r=1 row=5");
        }
        // Core pass 0 must have NO LoRA; Coda L4 pass 0 has static k_proj LoRA; L5 has none.
        check(w.lora(0, 2, 1) == nullptr, "core pass 0 has no LoRA");
        const LoraPairView* coda_k = w.lora(0, 4, 0);
        check(coda_k != nullptr && !coda_k->is_split(), "coda L4 k_proj present");
        if (coda_k != nullptr) {
            const auto cb = download_f32(coda_k->b_eff);
            check_near(cb[0], 2.0F * (4.0F / 2.0F), 1e-5F, "coda static scale");
        }
        check(w.lora(0, 5, 0) == nullptr, "L5 outside coda_lora_layers has no LoRA");
    }

    // ---- 2. Synthetic v1 checkpoint (0-centered norms + layer_tap + rms_match) ----
    {
        const auto st_path   = tmpdir / "synth_v1.safetensors";
        const auto json_path = tmpdir / "synth_v1.json";

        std::vector<TensorSpec> ts;
        ts.push_back({"workspace_entry.norm_s.weight", {hc_dim}, std::vector<float>(hc_dim, 0.25F)});
        ts.push_back({"workspace_entry.norm_a.weight", {hc_dim}, std::vector<float>(hc_dim, -0.25F)});
        ts.push_back({"workspace_entry.entry_a", {R_we, 2 * hc_dim}, std::vector<float>(R_we * 2 * hc_dim, 0.1F)});
        ts.push_back({"workspace_entry.entry_b", {hc_dim, R_we}, std::vector<float>(hc_dim * R_we, 0.1F)});
        ts.push_back({"workspace_entry.g_state_base", {hc_dim}, std::vector<float>(hc_dim, 0.0F)});
        ts.push_back({"workspace_entry.g_mix_base", {hc_dim}, std::vector<float>(hc_dim, 0.1F)});
        ts.push_back({"cross_pass_mixers.2.norm.weight", {hc_dim}, std::vector<float>(hc_dim, 0.5F)});
        ts.push_back({"cross_pass_mixers.2.mix_a", {R_mx, hc_dim}, std::vector<float>(R_mx * hc_dim, 0.1F)});
        ts.push_back({"cross_pass_mixers.2.mix_b", {hc_dim, R_mx}, std::vector<float>(hc_dim * R_mx, 0.1F)});
        ts.push_back({"cross_pass_mixers.2.gamma", {hc_dim}, std::vector<float>(hc_dim, 0.2F)});
        ts.push_back({"cross_pass_mixers.2.delta_kappa", {hc_dim}, std::vector<float>(hc_dim, 0.0F)});
        write_safetensors(st_path, ts);

        nlohmann::json meta = {
            {"mode", "gated_workspace"},
            {"core_start", 2},
            {"core_end", 4},
            {"num_passes", 2},
            {"hc_count", 2},
            {"hidden_size", 8},
            {"s_hat_mode", "rms_match"},
            {"mixer_source", "layer_tap"},
            {"loop_cd_omega", 0.2},
            {"loop_cd_ref", "first"},
            {"loop_cd_rms_mode", "per_stream"},
        };
        std::ofstream(json_path) << meta.dump(2);

        const LoopAdapterConfig cfg = probe_loop_adapter(st_path, 0U, std::nullopt, geom, targets);
        check(!cfg.is_v3_schema && !cfg.mul_ref_rms && !cfg.mixer_core_exit &&
                  cfg.cd_ref_first && !cfg.cd_global_rms,
              "v1 schema config flags");
        check(cfg.fingerprint_id.size() == 64U, "v1 fallback file sha256 hex length");
        const LoopAdapterWeights w = load_loop_adapter(st_path, cfg, geom, targets, 2);
        const auto ns_w = download_f32(w.workspace_entry(0).norm_s_w);
        check_near(ns_w[0], 1.25F, 1e-6F, "v1 norm_s_w +1.0 shifted");
        const auto* mx = w.cross_pass_mixer(0, 2);
        check(mx != nullptr, "v1 mixer discovered at L2");
        if (mx != nullptr) {
            const auto mnw = download_f32(mx->norm_w);
            check_near(mnw[0], 1.5F, 1e-6F, "v1 mixer norm_w +1.0 shifted");
        }
        check(w.cross_pass_mixer(0, 3) == nullptr, "v1 absent mixer at L3 returns nullptr");

        // delta_rms_match=true must be rejected.
        meta["delta_rms_match"] = true;
        std::ofstream(json_path) << meta.dump(2);
        bool rejected = false;
        try {
            (void)probe_loop_adapter(st_path, 0U, std::nullopt, geom, targets);
        } catch (const std::runtime_error&) { rejected = true; }
        check(rejected, "delta_rms_match=true must be rejected");
    }
}

} // namespace

int main() {
    test_schedule();

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        std::printf("SKIP GPU portion: no CUDA device\n");
        return g_failures == 0 ? 77 : 1;
    }

    const char* tmp_env = std::getenv("TMPDIR");
    const std::filesystem::path tmpdir =
        (tmp_env != nullptr && *tmp_env != '\0' ? std::filesystem::path(tmp_env)
                                                : std::filesystem::temp_directory_path()) /
        "infernix_test_loop_adapter";
    std::filesystem::create_directories(tmpdir);
    try {
        test_v3_and_v1_adapters(tmpdir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL uncaught exception: %s\n", e.what());
        ++g_failures;
    }
    std::error_code ec;
    std::filesystem::remove_all(tmpdir, ec);

    std::printf("%s loop_adapter (failures=%d)\n", g_failures == 0 ? "OK" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
