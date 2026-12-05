#pragma once

// Model-agnostic gated-workspace recurrent-depth adapter loader, pre-folder, and GPU store.
//
// Supports both `alesha-v3` (`core_steps.*`, `coda.*`, 1.0-centered RMSNorm weights) and
// `looped-*-v1` (`cross_pass_mixers.*`, `layers.*`, 0.0-centered RMSNorm weights) safetensors
// checkpoints with optional sibling `.json` metadata.
//
// Family composition: each model family describes its LoRA projection sites at load time via a
// plain `std::span<const LoraTargetSpec>` table (mapping safetensors key suffixes to the family's
// dense slot enum, with optional head-interleaved row splitting for fused Q+Gate projections).
// At runtime, `LoopAdapterWeights` exposes flat O(1) POD Tensor views with zero virtual dispatch
// and zero string lookups.

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::models::common::loop {

struct LoopModelGeometry {
    std::uint32_t num_layers  = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t streams     = 0;

    [[nodiscard]] std::uint32_t stream_dim() const noexcept { return streams * hidden_size; }
};

struct LoraTargetSpec {
    std::uint16_t slot             = 0;     // family-defined dense slot index in [0, slot_count)
    std::string_view suffix;                // safetensors key suffix (e.g. "self_attn.q_proj")
    bool split_interleaved         = false; // split B_eff [2*G*D, R] interleaved per group into 2 [G*D, R]
    std::uint32_t split_groups     = 0;     // G (e.g. attention heads)
    std::uint32_t split_group_rows = 0;     // D (e.g. head_dim)
};

struct LoopAdapterConfig {
    std::filesystem::path path;
    std::string format;
    std::string mode = "gated_workspace";
    std::string fingerprint_id; // sha256 from json or file digest

    std::uint32_t core_start         = 16;
    std::uint32_t core_end           = 32;
    std::uint32_t num_passes         = 2;
    std::uint32_t max_passes         = 8;
    std::uint32_t max_trained_passes = 9;
    std::uint32_t coda_lora_layers   = 8;
    std::uint32_t streams            = 4;
    std::uint32_t hidden_size        = 2560;
    std::uint32_t entry_rank         = 128;
    std::uint32_t mixer_rank         = 128;
    std::uint32_t max_lora_rank      = 16;
    float lora_alpha                 = 32.0F;
    bool per_pass_conditioning       = true;
    bool is_v3_schema                = true;
    bool mul_ref_rms                 = true;  // true: ns * rms(anchor); false: rms_match(ns, anchor)
    bool mixer_core_exit             = true;  // true: core-exit m_prev; false: pre-layer tap
    float cd_omega                   = 0.0F;
    bool cd_ref_first                = false; // false: s_{T-2} ("prev"); true: s_0 ("first")
    bool cd_global_rms               = true;  // true: global S*H RMS (v3); false: per-stream H RMS
    std::vector<std::uint32_t> mixer_layers;

    std::uint64_t device_bytes       = 0;
    std::uint32_t total_lora_hooks   = 0;

    [[nodiscard]] std::uint32_t core_len() const noexcept { return core_end - core_start; }
    [[nodiscard]] std::uint32_t extra_passes() const noexcept { return num_passes > 1 ? num_passes - 1U : 0U; }
    [[nodiscard]] std::int32_t max_trained_slot() const noexcept {
        return max_trained_passes >= 2 ? static_cast<std::int32_t>(max_trained_passes - 2U) : 0;
    }
};

struct WorkspaceEntryView {
    Tensor norm_s_w; // FP32 [S*H]
    Tensor norm_a_w; // FP32 [S*H]
    Tensor entry_a;  // FP32 [2*S*H, R]
    Tensor entry_b;  // FP32 [S*H, R]
    Tensor gs_eff;   // FP32 [S*H] (tanh pre-folded)
    Tensor gm_eff;   // FP32 [S*H]
};

struct CrossPassMixerView {
    Tensor norm_w; // FP32 [S*H]
    Tensor mix_a;  // FP32 [S*H, R]
    Tensor mix_b;  // FP32 [S*H, R]
    Tensor g_eff;  // FP32 [S*H]
    Tensor dk_eff; // FP32 [S*H]
    bool present = false;
};

struct LoraPairView {
    Tensor a;           // FP32 [in_dim, rank]
    Tensor b_eff;       // FP32 [out_dim, rank] (or first split half)
    Tensor b_eff_split; // FP32 [out_dim, rank] when split_interleaved, else empty
    [[nodiscard]] bool valid() const noexcept { return a.data != nullptr && b_eff.data != nullptr; }
    [[nodiscard]] bool is_split() const noexcept { return b_eff_split.data != nullptr; }
};

class LoopAdapterWeights {
public:
    LoopAdapterWeights() = default;
    LoopAdapterWeights(LoopAdapterWeights&&) noexcept            = default;
    LoopAdapterWeights& operator=(LoopAdapterWeights&&) noexcept = default;
    LoopAdapterWeights(const LoopAdapterWeights&)                = delete;
    LoopAdapterWeights& operator=(const LoopAdapterWeights&)     = delete;

    [[nodiscard]] const LoopAdapterConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return backing_.bytes; }

    [[nodiscard]] WorkspaceEntryView workspace_entry(std::uint32_t pass_idx) const noexcept;
    [[nodiscard]] const CrossPassMixerView* cross_pass_mixer(std::uint32_t pass_idx,
                                                             std::uint32_t physical_layer) const noexcept;
    /// O(1) LoRA lookup for `(pass, physical_layer, slot)`.
    /// `pass >= 1` queries core LoRAs in `[core_start, core_end)`; `pass == 0` queries coda LoRAs
    /// in `[core_end, core_end + coda_lora_layers)`. Returns nullptr when no LoRA is attached.
    [[nodiscard]] const LoraPairView* lora(std::uint32_t pass, std::uint32_t physical_layer,
                                           std::uint16_t slot) const noexcept;
    [[nodiscard]] bool has_lora(std::uint32_t pass, std::uint32_t physical_layer,
                                std::uint16_t slot) const noexcept {
        return lora(pass, physical_layer, slot) != nullptr;
    }

private:
    friend LoopAdapterWeights load_loop_adapter(const std::filesystem::path& path,
                                                const LoopAdapterConfig& config,
                                                const LoopModelGeometry& geometry,
                                                std::span<const LoraTargetSpec> targets,
                                                std::uint16_t slot_count);

    LoopAdapterConfig config_;
    DeviceBuffer backing_;

    Tensor we_norm_s_w_;
    Tensor we_norm_a_w_;
    Tensor we_entry_a_;
    Tensor we_entry_b_;
    std::vector<Tensor> we_gs_eff_; // [extra_passes]
    std::vector<Tensor> we_gm_eff_; // [extra_passes]

    // CrossPassMixer indexed by [pass_idx * core_len + (physical_layer - core_start)].
    std::vector<CrossPassMixerView> mixers_;

    // Core LoRAs indexed by [(pass_idx * core_len + (physical_layer - core_start)) * slot_count + slot].
    // Coda LoRAs indexed by [(physical_layer - core_end) * slot_count + slot].
    std::uint16_t slot_count_ = 0;
    std::vector<LoraPairView> core_loras_;
    std::vector<LoraPairView> coda_loras_;
};

/// Fast header + sibling JSON probe during plan_load (does not read weight payloads).
/// Validates shapes against `geometry` and calculates exact `device_bytes` for VRAM budgeting.
[[nodiscard]] LoopAdapterConfig probe_loop_adapter(const std::filesystem::path& path,
                                                   std::uint32_t passes_override,
                                                   std::optional<float> cd_omega_override,
                                                   const LoopModelGeometry& geometry,
                                                   std::span<const LoraTargetSpec> targets);

/// Read the safetensors checkpoint, pre-fold all pass gates and split transforms on host, and
/// upload into one contiguous GPU DeviceBuffer.
[[nodiscard]] LoopAdapterWeights load_loop_adapter(const std::filesystem::path& path,
                                                   const LoopAdapterConfig& config,
                                                   const LoopModelGeometry& geometry,
                                                   std::span<const LoraTargetSpec> targets,
                                                   std::uint16_t slot_count);

} // namespace infernix::models::common::loop
