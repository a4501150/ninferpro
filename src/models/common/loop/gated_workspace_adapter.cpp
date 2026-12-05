#include "models/common/loop/gated_workspace_adapter.h"

#include "models/common/loop/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

namespace infernix::models::common::loop {
namespace {

constexpr std::size_t kAlignBytes = 256U;

std::size_t align_up(std::size_t bytes) noexcept {
    return (bytes + kAlignBytes - 1U) / kAlignBytes * kAlignBytes;
}

int clamp_slot(int idx, int n_slots, int max_slot) noexcept {
    if (n_slots <= 0) { return 0; }
    int cap = n_slots - 1;
    if (max_slot >= 0) { cap = std::min(cap, max_slot); }
    return std::max(0, std::min(idx, cap));
}

bool starts_with(std::string_view s, std::string_view pfx) noexcept {
    return s.size() >= pfx.size() && s.substr(0, pfx.size()) == pfx;
}

bool ends_with(std::string_view s, std::string_view sfx) noexcept {
    return s.size() >= sfx.size() && s.substr(s.size() - sfx.size()) == sfx;
}

std::filesystem::path sibling_json_path(const std::filesystem::path& st_path) {
    std::filesystem::path jp = st_path;
    jp.replace_extension(".json");
    return jp;
}

const SafetensorsEntry* find_entry(const SafetensorsHeader& hdr, const std::string& key) noexcept {
    const auto it = hdr.tensors.find(key);
    return it == hdr.tensors.end() ? nullptr : &it->second;
}

const SafetensorsEntry* require_entry(const SafetensorsHeader& hdr, std::string_view key) {
    const auto it = hdr.tensors.find(std::string(key));
    if (it == hdr.tensors.end()) {
        throw std::runtime_error("loop adapter: missing tensor '" + std::string(key) + "'");
    }
    return &it->second;
}

// Resolve a LoRA key prefix for core or coda, handling both v3 (`core_steps.i.layer.<suffix>`,
// `coda.j.<suffix>`) and v1 (`layers.<lid>.<suffix>`, plus `.lora_proj` wrapper on router).
std::string resolve_lora_prefix(const SafetensorsHeader& hdr, bool is_v3, bool is_core,
                                std::uint32_t core_start, std::uint32_t core_end,
                                std::uint32_t physical_layer, std::string_view suffix) {
    std::string pfx;
    if (is_v3) {
        if (is_core) {
            pfx = "core_steps." + std::to_string(physical_layer - core_start) + ".layer." +
                  std::string(suffix);
        } else {
            pfx = "coda." + std::to_string(physical_layer - core_end) + "." + std::string(suffix);
        }
        if (find_entry(hdr, pfx + ".lora_a") != nullptr) { return pfx; }
        return {};
    }
    pfx = "layers." + std::to_string(physical_layer) + "." + std::string(suffix);
    if (find_entry(hdr, pfx + ".lora_a") != nullptr) { return pfx; }
    const std::string alt = pfx + ".lora_proj";
    if (find_entry(hdr, alt + ".lora_a") != nullptr) { return alt; }
    return {};
}

std::string mixer_prefix(bool is_v3, std::uint32_t core_start, std::uint32_t physical_layer) {
    if (is_v3) {
        return "core_steps." + std::to_string(physical_layer - core_start) + ".mixer.";
    }
    return "cross_pass_mixers." + std::to_string(physical_layer) + ".";
}

// Compute aligned byte footprint of every uploaded FP32 buffer for VRAM planning and single-buffer carving.
std::pair<std::uint64_t, std::uint32_t>
plan_device_layout(const SafetensorsHeader& hdr, const LoopAdapterConfig& cfg,
                   const LoopModelGeometry& geom, std::span<const LoraTargetSpec> targets) {
    const std::size_t hc_dim  = geom.stream_dim();
    const std::size_t extra_p = cfg.extra_passes();
    std::uint64_t total       = 0;
    auto add_f32              = [&](std::size_t elems) { total += align_up(elems * sizeof(float)); };

    // 1. WorkspaceEntry: norm_s_w, norm_a_w, entry_a [2*hc_dim, R], entry_b [hc_dim, R],
    //    plus extra_p * (gs_eff, gm_eff).
    add_f32(hc_dim);
    add_f32(hc_dim);
    add_f32(2U * hc_dim * cfg.entry_rank);
    add_f32(hc_dim * cfg.entry_rank);
    for (std::size_t p = 0; p < extra_p; ++p) {
        add_f32(hc_dim);
        add_f32(hc_dim);
    }

    // 2. CrossPassMixers: one shared (norm_w, mix_a, mix_b) + extra_p * (g_eff, dk_eff) per mixer layer.
    for (const std::uint32_t lid : cfg.mixer_layers) {
        const std::string pfx   = mixer_prefix(cfg.is_v3_schema, cfg.core_start, lid);
        const auto& ma          = *require_entry(hdr, pfx + "mix_a");
        const auto& mb          = *require_entry(hdr, pfx + "mix_b");
        const auto& nw          = *require_entry(hdr, pfx + "norm.weight");
        (void)require_entry(hdr, pfx + "gamma");
        (void)require_entry(hdr, pfx + "delta_kappa");
        if (nw.numel() != hc_dim || ma.shape.size() != 2U ||
            static_cast<std::uint64_t>(ma.shape[1]) != hc_dim || mb.shape.size() != 2U ||
            static_cast<std::uint64_t>(mb.shape[0]) != hc_dim || mb.shape[1] != ma.shape[0] ||
            ma.shape[0] <= 0) {
            throw std::runtime_error("loop adapter: CrossPassMixer shape mismatch at layer " +
                                     std::to_string(lid));
        }
        const std::size_t r = static_cast<std::size_t>(ma.shape[0]);
        add_f32(hc_dim);
        add_f32(hc_dim * r);
        add_f32(hc_dim * r);
        for (std::size_t p = 0; p < extra_p; ++p) {
            add_f32(hc_dim);
            add_f32(hc_dim);
        }
    }

    // 3. Core LoRAs: shared A per (layer, target), pre-folded B_eff per (pass_idx, layer, target).
    std::uint32_t hooks = 0;
    for (std::uint32_t lid = cfg.core_start; lid < cfg.core_end; ++lid) {
        for (const LoraTargetSpec& spec : targets) {
            const std::string pfx = resolve_lora_prefix(hdr, cfg.is_v3_schema, true, cfg.core_start,
                                                        cfg.core_end, lid, spec.suffix);
            if (pfx.empty()) { continue; }
            const auto& ta = *require_entry(hdr, pfx + ".lora_a");
            const auto& tb = *require_entry(hdr, pfx + ".lora_b");
            if (ta.shape.size() != 2U || tb.shape.size() != 2U || ta.shape[0] != tb.shape[1] ||
                ta.shape[0] <= 0 || ta.shape[1] <= 0 || tb.shape[0] <= 0) {
                throw std::runtime_error("loop adapter: invalid LoRA shapes for '" + pfx + "'");
            }
            const std::size_t rank    = static_cast<std::size_t>(ta.shape[0]);
            const std::size_t in_dim  = static_cast<std::size_t>(ta.shape[1]);
            const std::size_t out_dim = static_cast<std::size_t>(tb.shape[0]);
            add_f32(in_dim * rank); // shared A across extra passes
            if (spec.split_interleaved) {
                const std::size_t half =
                    static_cast<std::size_t>(spec.split_groups) * static_cast<std::size_t>(spec.split_group_rows);
                if (half == 0 || out_dim != 2U * half) {
                    throw std::runtime_error("loop adapter: split target '" + pfx +
                                             "' out_dim mismatch (got " + std::to_string(out_dim) +
                                             ", expected " + std::to_string(2U * half) + ")");
                }
                for (std::size_t p = 0; p < extra_p; ++p) {
                    add_f32(half * rank);
                    add_f32(half * rank);
                }
            } else {
                for (std::size_t p = 0; p < extra_p; ++p) { add_f32(out_dim * rank); }
            }
            hooks += static_cast<std::uint32_t>(extra_p);
        }
    }

    // 4. Coda LoRAs: static (pass 0) on [core_end, min(num_layers, core_end + coda_lora_layers)).
    const std::uint32_t coda_end = std::min(geom.num_layers, cfg.core_end + cfg.coda_lora_layers);
    for (std::uint32_t lid = cfg.core_end; lid < coda_end; ++lid) {
        for (const LoraTargetSpec& spec : targets) {
            const std::string pfx = resolve_lora_prefix(hdr, cfg.is_v3_schema, false, cfg.core_start,
                                                        cfg.core_end, lid, spec.suffix);
            if (pfx.empty()) { continue; }
            const auto& ta = *require_entry(hdr, pfx + ".lora_a");
            const auto& tb = *require_entry(hdr, pfx + ".lora_b");
            if (ta.shape.size() != 2U || tb.shape.size() != 2U || ta.shape[0] != tb.shape[1] ||
                ta.shape[0] <= 0 || ta.shape[1] <= 0 || tb.shape[0] <= 0) {
                throw std::runtime_error("loop adapter: invalid Coda LoRA shapes for '" + pfx + "'");
            }
            const std::size_t rank    = static_cast<std::size_t>(ta.shape[0]);
            const std::size_t in_dim  = static_cast<std::size_t>(ta.shape[1]);
            const std::size_t out_dim = static_cast<std::size_t>(tb.shape[0]);
            add_f32(in_dim * rank);
            if (spec.split_interleaved) {
                const std::size_t half =
                    static_cast<std::size_t>(spec.split_groups) * static_cast<std::size_t>(spec.split_group_rows);
                if (half == 0 || out_dim != 2U * half) {
                    throw std::runtime_error("loop adapter: split Coda target '" + pfx +
                                             "' out_dim mismatch");
                }
                add_f32(half * rank);
                add_f32(half * rank);
            } else {
                add_f32(out_dim * rank);
            }
            ++hooks;
        }
    }

    return {total, hooks};
}

} // namespace

WorkspaceEntryView LoopAdapterWeights::workspace_entry(std::uint32_t pass_idx) const noexcept {
    return WorkspaceEntryView{.norm_s_w = we_norm_s_w_,
                              .norm_a_w = we_norm_a_w_,
                              .entry_a  = we_entry_a_,
                              .entry_b  = we_entry_b_,
                              .gs_eff   = we_gs_eff_[pass_idx],
                              .gm_eff   = we_gm_eff_[pass_idx]};
}

const CrossPassMixerView*
LoopAdapterWeights::cross_pass_mixer(std::uint32_t pass_idx,
                                     std::uint32_t physical_layer) const noexcept {
    if (physical_layer < config_.core_start || physical_layer >= config_.core_end) { return nullptr; }
    const std::size_t idx =
        static_cast<std::size_t>(pass_idx) * config_.core_len() + (physical_layer - config_.core_start);
    if (idx >= mixers_.size() || !mixers_[idx].present) { return nullptr; }
    return &mixers_[idx];
}

const LoraPairView* LoopAdapterWeights::lora(std::uint32_t pass, std::uint32_t physical_layer,
                                             std::uint16_t slot) const noexcept {
    if (slot >= slot_count_) { return nullptr; }
    if (pass >= 1U && pass < config_.num_passes && physical_layer >= config_.core_start &&
        physical_layer < config_.core_end) {
        const std::size_t idx =
            (static_cast<std::size_t>(pass - 1U) * config_.core_len() +
             (physical_layer - config_.core_start)) *
                slot_count_ +
            slot;
        if (idx < core_loras_.size() && core_loras_[idx].valid()) { return &core_loras_[idx]; }
        return nullptr;
    }
    if (pass == 0U && physical_layer >= config_.core_end &&
        physical_layer < config_.core_end + config_.coda_lora_layers) {
        const std::size_t idx =
            static_cast<std::size_t>(physical_layer - config_.core_end) * slot_count_ + slot;
        if (idx < coda_loras_.size() && coda_loras_[idx].valid()) { return &coda_loras_[idx]; }
        return nullptr;
    }
    return nullptr;
}

LoopAdapterConfig probe_loop_adapter(const std::filesystem::path& path,
                                     std::uint32_t passes_override,
                                     std::optional<float> cd_omega_override,
                                     const LoopModelGeometry& geometry,
                                     std::span<const LoraTargetSpec> targets) {
    if (geometry.num_layers == 0 || geometry.hidden_size == 0 || geometry.streams == 0) {
        throw std::invalid_argument("loop adapter: invalid model geometry");
    }

    const SafetensorsHeader hdr = probe_safetensors(path);
    LoopAdapterConfig cfg;
    cfg.path        = path;
    cfg.streams     = geometry.streams;
    cfg.hidden_size = geometry.hidden_size;

    // Detect alesha-v3 vs v1 tensor naming directly from safetensors keys.
    bool has_v3_keys = false;
    for (const auto& [k, _] : hdr.tensors) {
        if (starts_with(k, "core_steps.") || starts_with(k, "coda.")) {
            has_v3_keys = true;
            break;
        }
    }
    cfg.is_v3_schema = has_v3_keys;
    cfg.format       = has_v3_keys ? "alesha-v3" : "looped-v1";
    if (has_v3_keys) {
        cfg.mul_ref_rms     = true;
        cfg.mixer_core_exit = true;
        cfg.cd_global_rms   = true;
        cfg.cd_ref_first    = false;
        cfg.cd_omega        = 0.0F;
        cfg.num_passes      = 2U;
        cfg.coda_lora_layers = 8U;
    } else {
        cfg.mul_ref_rms     = false;
        cfg.mixer_core_exit = false;
        cfg.cd_global_rms   = false;
        cfg.cd_ref_first    = true;
        cfg.cd_omega        = 0.15F;
        cfg.num_passes      = 3U;
        cfg.coda_lora_layers = 16U;
    }

    // Parse optional sibling `.json` metadata (supports nested `loop_config` or flat JSON).
    const std::filesystem::path jp = sibling_json_path(path);
    std::error_code ec;
    if (std::filesystem::is_regular_file(jp, ec) && !ec) {
        std::ifstream jf(jp);
        if (!jf) { throw std::runtime_error("loop adapter: cannot open metadata '" + jp.string() + "'"); }
        nlohmann::json root;
        try {
            jf >> root;
        } catch (const std::exception& e) {
            throw std::runtime_error("loop adapter: failed parsing '" + jp.string() + "': " + e.what());
        }
        if (!root.is_object()) {
            throw std::runtime_error("loop adapter: metadata root must be a JSON object");
        }
        const nlohmann::json& lc =
            (root.contains("loop_config") && root["loop_config"].is_object()) ? root["loop_config"] : root;

        auto get_u32 = [&](const nlohmann::json& obj, const char* key, std::uint32_t& dst) {
            if (obj.contains(key) && obj[key].is_number_integer()) {
                const auto v = obj[key].get<std::int64_t>();
                if (v < 0 || v > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error(std::string("loop adapter: invalid u32 field '") + key + "'");
                }
                dst = static_cast<std::uint32_t>(v);
            }
        };
        auto get_f32 = [&](const nlohmann::json& obj, const char* key, float& dst) {
            if (obj.contains(key) && obj[key].is_number()) { dst = obj[key].get<float>(); }
        };
        auto get_bool = [&](const nlohmann::json& obj, const char* key, bool& dst) {
            if (obj.contains(key) && obj[key].is_boolean()) { dst = obj[key].get<bool>(); }
        };
        auto get_str = [&](const nlohmann::json& obj, const char* key, std::string& dst) {
            if (obj.contains(key) && obj[key].is_string()) { dst = obj[key].get<std::string>(); }
        };

        get_str(root, "sha256", cfg.fingerprint_id);
        get_str(lc, "mode", cfg.mode);
        get_u32(lc, "core_start", cfg.core_start);
        get_u32(lc, "core_end", cfg.core_end);
        get_u32(lc, "num_passes", cfg.num_passes);
        get_u32(lc, "max_passes", cfg.max_passes);
        get_u32(lc, "coda_lora_layers", cfg.coda_lora_layers);
        get_u32(lc, "hc_count", cfg.streams);
        get_u32(lc, "hidden_size", cfg.hidden_size);
        get_f32(lc, "lora_alpha", cfg.lora_alpha);
        get_bool(lc, "per_pass_conditioning", cfg.per_pass_conditioning);
        get_f32(lc, "loop_cd_omega", cfg.cd_omega);

        bool delta_rms = false;
        get_bool(lc, "delta_rms_match", delta_rms);
        if (delta_rms) {
            throw std::runtime_error("loop adapter: delta_rms_match=true checkpoints are not supported");
        }

        if (lc.contains("max_trained_passes")) {
            get_u32(lc, "max_trained_passes", cfg.max_trained_passes);
        } else if (root.contains("T_max")) {
            get_u32(root, "T_max", cfg.max_trained_passes);
        } else if (root.contains("t_max")) {
            get_u32(root, "t_max", cfg.max_trained_passes);
        } else if (lc.contains("T_max")) {
            get_u32(lc, "T_max", cfg.max_trained_passes);
        } else if (lc.contains("t_max")) {
            get_u32(lc, "t_max", cfg.max_trained_passes);
        } else {
            cfg.max_trained_passes = cfg.max_passes + 1U;
        }

        std::string s_hat_mode;
        get_str(lc, "s_hat_mode", s_hat_mode);
        if (!s_hat_mode.empty()) {
            if (s_hat_mode == "mul_ref_rms") {
                cfg.mul_ref_rms = true;
            } else if (s_hat_mode == "rms_match") {
                cfg.mul_ref_rms = false;
            } else {
                throw std::runtime_error("loop adapter: unsupported s_hat_mode '" + s_hat_mode + "'");
            }
        }

        std::string mixer_src;
        get_str(lc, "mixer_source", mixer_src);
        if (!mixer_src.empty()) {
            if (mixer_src == "core_exit") {
                cfg.mixer_core_exit = true;
            } else if (mixer_src == "layer_tap") {
                cfg.mixer_core_exit = false;
            } else {
                throw std::runtime_error("loop adapter: unsupported mixer_source '" + mixer_src + "'");
            }
        }

        std::string cd_ref;
        get_str(lc, "loop_cd_ref", cd_ref);
        if (!cd_ref.empty()) {
            if (cd_ref == "first") {
                cfg.cd_ref_first = true;
            } else if (cd_ref == "prev") {
                cfg.cd_ref_first = false;
            } else {
                throw std::runtime_error("loop adapter: unsupported loop_cd_ref '" + cd_ref + "'");
            }
        }

        std::string cd_rms;
        get_str(lc, "loop_cd_rms_mode", cd_rms);
        if (!cd_rms.empty()) {
            if (cd_rms == "global") {
                cfg.cd_global_rms = true;
            } else if (cd_rms == "per_stream") {
                cfg.cd_global_rms = false;
            } else {
                throw std::runtime_error("loop adapter: unsupported loop_cd_rms_mode '" + cd_rms + "'");
            }
        }

        if (lc.contains("mixer_layers") && lc["mixer_layers"].is_array()) {
            cfg.mixer_layers.clear();
            for (const auto& v : lc["mixer_layers"]) {
                cfg.mixer_layers.push_back(v.get<std::uint32_t>());
            }
        }
    }

    // Apply CLI / EngineOptions overrides.
    if (passes_override != 0U) { cfg.num_passes = passes_override; }
    if (cd_omega_override.has_value()) { cfg.cd_omega = *cd_omega_override; }

    if (cfg.mode != "gated_workspace") {
        throw std::runtime_error("loop adapter: unsupported mode '" + cfg.mode +
                                 "' (expected 'gated_workspace')");
    }
    if (cfg.num_passes < 2U || cfg.num_passes > 8U) {
        throw std::runtime_error("loop adapter: num_passes must be in [2, 8] (got " +
                                 std::to_string(cfg.num_passes) + ")");
    }
    if (!std::isfinite(cfg.cd_omega)) {
        throw std::runtime_error("loop adapter: cd_omega must be finite");
    }
    if (cfg.streams != geometry.streams || cfg.hidden_size != geometry.hidden_size) {
        throw std::runtime_error("loop adapter: geometry mismatch (adapter streams=" +
                                 std::to_string(cfg.streams) + " hidden=" +
                                 std::to_string(cfg.hidden_size) + " vs model streams=" +
                                 std::to_string(geometry.streams) + " hidden=" +
                                 std::to_string(geometry.hidden_size) + ")");
    }
    if (cfg.core_start == 0U || cfg.core_end <= cfg.core_start || cfg.core_end > geometry.num_layers) {
        throw std::runtime_error("loop adapter: invalid core range [" +
                                 std::to_string(cfg.core_start) + ", " +
                                 std::to_string(cfg.core_end) + ") for " +
                                 std::to_string(geometry.num_layers) + " layers");
    }
    cfg.coda_lora_layers = std::min(cfg.coda_lora_layers, geometry.num_layers - cfg.core_end);

    // Discover mixer layers from safetensors if metadata did not list them explicitly.
    if (cfg.mixer_layers.empty()) {
        std::set<std::uint32_t> discovered;
        for (const auto& [k, _] : hdr.tensors) {
            if (cfg.is_v3_schema && starts_with(k, "core_steps.") && ends_with(k, ".mixer.mix_a")) {
                const std::size_t dot1 = k.find('.', 11U);
                if (dot1 != std::string::npos) {
                    const auto step = static_cast<std::uint32_t>(std::stoul(k.substr(11U, dot1 - 11U)));
                    discovered.insert(cfg.core_start + step);
                }
            } else if (!cfg.is_v3_schema && starts_with(k, "cross_pass_mixers.") &&
                       ends_with(k, ".mix_a")) {
                const std::size_t dot1 = k.find('.', 18U);
                if (dot1 != std::string::npos) {
                    discovered.insert(static_cast<std::uint32_t>(std::stoul(k.substr(18U, dot1 - 18U))));
                }
            }
        }
        cfg.mixer_layers.assign(discovered.begin(), discovered.end());
    }
    for (const std::uint32_t lid : cfg.mixer_layers) {
        if (lid < cfg.core_start || lid >= cfg.core_end) {
            throw std::runtime_error("loop adapter: mixer layer " + std::to_string(lid) +
                                     " outside core [" + std::to_string(cfg.core_start) + ", " +
                                     std::to_string(cfg.core_end) + ")");
        }
    }

    // Validate workspace_entry shapes and extract entry_rank / mixer_rank / max_lora_rank.
    const std::uint64_t hc_dim = geometry.stream_dim();
    const auto& ns_w           = *require_entry(hdr, "workspace_entry.norm_s.weight");
    const auto& na_w           = *require_entry(hdr, "workspace_entry.norm_a.weight");
    const auto& ea             = *require_entry(hdr, "workspace_entry.entry_a");
    const auto& eb             = *require_entry(hdr, "workspace_entry.entry_b");
    const auto& gsb            = *require_entry(hdr, "workspace_entry.g_state_base");
    const auto& gmb            = *require_entry(hdr, "workspace_entry.g_mix_base");
    if (ns_w.numel() != hc_dim || na_w.numel() != hc_dim || gsb.numel() != hc_dim ||
        gmb.numel() != hc_dim || ea.shape.size() != 2U ||
        static_cast<std::uint64_t>(ea.shape[1]) != 2U * hc_dim || eb.shape.size() != 2U ||
        static_cast<std::uint64_t>(eb.shape[0]) != hc_dim || eb.shape[1] != ea.shape[0] ||
        ea.shape[0] <= 0) {
        throw std::runtime_error("loop adapter: workspace_entry tensor shape mismatch");
    }
    cfg.entry_rank = static_cast<std::uint32_t>(ea.shape[0]);

    cfg.mixer_rank = 0U;
    for (const std::uint32_t lid : cfg.mixer_layers) {
        const auto& ma = *require_entry(hdr, mixer_prefix(cfg.is_v3_schema, cfg.core_start, lid) + "mix_a");
        if (ma.shape.size() == 2U && ma.shape[0] > 0) {
            cfg.mixer_rank = std::max(cfg.mixer_rank, static_cast<std::uint32_t>(ma.shape[0]));
        }
    }

    cfg.max_lora_rank = 0U;
    for (const auto& [k, e] : hdr.tensors) {
        if (ends_with(k, ".lora_a") && e.shape.size() == 2U && e.shape[0] > 0) {
            cfg.max_lora_rank = std::max(cfg.max_lora_rank, static_cast<std::uint32_t>(e.shape[0]));
        }
    }

    const auto [dev_bytes, hooks] = plan_device_layout(hdr, cfg, geometry, targets);
    cfg.device_bytes              = dev_bytes;
    cfg.total_lora_hooks          = hooks;
    if (cfg.fingerprint_id.empty()) {
        cfg.fingerprint_id = file_sha256_hex(path);
    }
    return cfg;
}

LoopAdapterWeights load_loop_adapter(const std::filesystem::path& path,
                                     const LoopAdapterConfig& config,
                                     const LoopModelGeometry& geometry,
                                     std::span<const LoraTargetSpec> targets,
                                     std::uint16_t slot_count) {
    const SafetensorsHeader hdr = probe_safetensors(path);
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("loop adapter: cannot open '" + path.string() + "'"); }

    const auto [planned_bytes, planned_hooks] = plan_device_layout(hdr, config, geometry, targets);
    (void)planned_hooks;

    LoopAdapterWeights out;
    out.config_     = config;
    out.slot_count_ = slot_count;
    out.backing_    = DeviceBuffer(planned_bytes);

    std::vector<std::byte> host_staging(planned_bytes, std::byte{0});
    std::size_t cursor = 0;
    auto stage_tensor = [&](std::span<const float> data,
                            std::initializer_list<std::int32_t> shape) -> Tensor {
        const std::size_t bytes = data.size() * sizeof(float);
        if (cursor + bytes > host_staging.size()) {
            throw std::logic_error("loop adapter: staging overflow during upload");
        }
        std::memcpy(host_staging.data() + cursor, data.data(), bytes);
        Tensor t(static_cast<std::byte*>(out.backing_.p) + cursor, DType::FP32, shape);
        cursor += align_up(bytes);
        return t;
    };

    auto read_req = [&](const std::string& key) -> std::vector<float> {
        return read_safetensors_f32(in, hdr, *require_entry(hdr, key), key);
    };
    auto read_opt = [&](const std::string& key) -> std::optional<std::vector<float>> {
        const SafetensorsEntry* e = find_entry(hdr, key);
        if (e == nullptr) { return std::nullopt; }
        return read_safetensors_f32(in, hdr, *e, key);
    };
    auto norm_weights = [&](const std::string& key) -> std::vector<float> {
        std::vector<float> w = read_req(key);
        if (!config.is_v3_schema) {
            for (float& v : w) { v += 1.0F; }
        }
        return w;
    };
    // Transpose row-major [out_dim, rank] -> column-major [out_dim, rank] (contiguous along out_dim).
    auto transpose_b = [](const std::vector<float>& raw, std::size_t out_dim, std::size_t rank) {
        std::vector<float> col(out_dim * rank);
        for (std::size_t o = 0; o < out_dim; ++o) {
            for (std::size_t r = 0; r < rank; ++r) { col[r * out_dim + o] = raw[o * rank + r]; }
        }
        return col;
    };

    const std::size_t hc_dim  = geometry.stream_dim();
    const std::int32_t hc_i32 = static_cast<std::int32_t>(hc_dim);
    const std::uint32_t T     = config.num_passes;
    const std::uint32_t ep    = config.extra_passes();
    const int max_slot        = config.max_trained_slot();

    // 1. WorkspaceEntry.
    {
        const std::vector<float> ns_w = norm_weights("workspace_entry.norm_s.weight");
        const std::vector<float> na_w = norm_weights("workspace_entry.norm_a.weight");
        const std::vector<float> ea   = read_req("workspace_entry.entry_a");
        const std::vector<float> eb   =
            transpose_b(read_req("workspace_entry.entry_b"), hc_dim, config.entry_rank);
        const std::int32_t r_i32 = static_cast<std::int32_t>(config.entry_rank);

        out.we_norm_s_w_ = stage_tensor(ns_w, {hc_i32});
        out.we_norm_a_w_ = stage_tensor(na_w, {hc_i32});
        out.we_entry_a_  = stage_tensor(ea, {2 * hc_i32, r_i32});
        out.we_entry_b_  = stage_tensor(eb, {hc_i32, r_i32});

        const std::vector<float> gsb = read_req("workspace_entry.g_state_base");
        const std::vector<float> gmb = read_req("workspace_entry.g_mix_base");
        const auto gsp               = read_opt("workspace_entry.g_state_pass");
        const auto gsr               = read_opt("workspace_entry.g_state_rem");
        const auto gmp               = read_opt("workspace_entry.g_mix_pass");
        const auto gmr               = read_opt("workspace_entry.g_mix_rem");
        const int n_slots =
            gsp ? static_cast<int>(find_entry(hdr, "workspace_entry.g_state_pass")->shape[0]) : 0;

        out.we_gs_eff_.resize(ep);
        out.we_gm_eff_.resize(ep);
        for (std::uint32_t p = 1U; p < T; ++p) {
            const int p_idx   = static_cast<int>(p - 1U);
            const int rem_idx = static_cast<int>(T - 1U - p);
            std::vector<float> gs = gsb;
            std::vector<float> gm = gmb;
            if (config.per_pass_conditioning && gsp && gsr && gmp && gmr && n_slots > 0) {
                const std::size_t pi = static_cast<std::size_t>(clamp_slot(p_idx, n_slots, max_slot));
                const std::size_t ri = static_cast<std::size_t>(clamp_slot(rem_idx, n_slots, max_slot));
                for (std::size_t j = 0; j < hc_dim; ++j) {
                    gs[j] += (*gsp)[pi * hc_dim + j] + (*gsr)[ri * hc_dim + j];
                    gm[j] += (*gmp)[pi * hc_dim + j] + (*gmr)[ri * hc_dim + j];
                }
            }
            for (float& v : gs) { v = std::tanh(v); }
            out.we_gs_eff_[p - 1U] = stage_tensor(gs, {hc_i32});
            out.we_gm_eff_[p - 1U] = stage_tensor(gm, {hc_i32});
        }
    }

    // 2. CrossPassMixers.
    out.mixers_.resize(static_cast<std::size_t>(ep) * config.core_len());
    for (const std::uint32_t lid : config.mixer_layers) {
        const std::string pfx   = mixer_prefix(config.is_v3_schema, config.core_start, lid);
        const auto& ma_e        = *require_entry(hdr, pfx + "mix_a");
        const std::size_t r     = static_cast<std::size_t>(ma_e.shape[0]);
        const std::int32_t r32  = static_cast<std::int32_t>(r);
        const Tensor nw_t       = stage_tensor(norm_weights(pfx + "norm.weight"), {hc_i32});
        const Tensor ma_t       = stage_tensor(read_req(pfx + "mix_a"), {hc_i32, r32});
        const Tensor mb_t       = stage_tensor(transpose_b(read_req(pfx + "mix_b"), hc_dim, r), {hc_i32, r32});
        const std::vector<float> gamma = read_req(pfx + "gamma");
        const std::vector<float> dk    = read_req(pfx + "delta_kappa");
        const auto gp                  = read_opt(pfx + "gamma_pass");
        const auto gr                  = read_opt(pfx + "gamma_rem");
        const auto dp                  = read_opt(pfx + "dkappa_pass");
        const auto dr                  = read_opt(pfx + "dkappa_rem");
        const int n_slots = gp ? static_cast<int>(find_entry(hdr, pfx + "gamma_pass")->shape[0]) : 0;

        for (std::uint32_t p = 1U; p < T; ++p) {
            const int p_idx   = static_cast<int>(p - 1U);
            const int rem_idx = static_cast<int>(T - 1U - p);
            std::vector<float> gv = gamma;
            std::vector<float> dv = dk;
            if (config.per_pass_conditioning && gp && gr && dp && dr && n_slots > 0) {
                const std::size_t pi = static_cast<std::size_t>(clamp_slot(p_idx, n_slots, max_slot));
                const std::size_t ri = static_cast<std::size_t>(clamp_slot(rem_idx, n_slots, max_slot));
                for (std::size_t j = 0; j < hc_dim; ++j) {
                    gv[j] += (*gp)[pi * hc_dim + j] + (*gr)[ri * hc_dim + j];
                    dv[j] += (*dp)[pi * hc_dim + j] + (*dr)[ri * hc_dim + j];
                }
            }
            CrossPassMixerView& dst =
                out.mixers_[static_cast<std::size_t>(p - 1U) * config.core_len() +
                            (lid - config.core_start)];
            dst.norm_w  = nw_t;
            dst.mix_a   = ma_t;
            dst.mix_b   = mb_t;
            dst.g_eff   = stage_tensor(gv, {hc_i32});
            dst.dk_eff  = stage_tensor(dv, {hc_i32});
            dst.present = true;
        }
    }

    auto fold_and_stage_b = [&](const std::vector<float>& raw_b, std::size_t out_dim,
                                std::size_t rank, const std::vector<float>& scales,
                                const LoraTargetSpec& spec, LoraPairView& dst) {
        const std::int32_t r32 = static_cast<std::int32_t>(rank);
        if (spec.split_interleaved) {
            const std::size_t G    = spec.split_groups;
            const std::size_t D    = spec.split_group_rows;
            const std::size_t half = G * D;
            std::vector<float> b0(half * rank);
            std::vector<float> b1(half * rank);
            for (std::size_t g = 0; g < G; ++g) {
                for (std::size_t d = 0; d < D; ++d) {
                    const std::size_t src0 = (g * 2U * D + d) * rank;
                    const std::size_t src1 = (g * 2U * D + D + d) * rank;
                    const std::size_t row  = g * D + d;
                    for (std::size_t r = 0; r < rank; ++r) {
                        b0[r * half + row] = raw_b[src0 + r] * scales[r];
                        b1[r * half + row] = raw_b[src1 + r] * scales[r];
                    }
                }
            }
            const std::int32_t h32 = static_cast<std::int32_t>(half);
            dst.b_eff              = stage_tensor(b0, {h32, r32});
            dst.b_eff_split        = stage_tensor(b1, {h32, r32});
        } else {
            std::vector<float> b_col(out_dim * rank);
            for (std::size_t o = 0; o < out_dim; ++o) {
                for (std::size_t r = 0; r < rank; ++r) {
                    b_col[r * out_dim + o] = raw_b[o * rank + r] * scales[r];
                }
            }
            dst.b_eff = stage_tensor(b_col, {static_cast<std::int32_t>(out_dim), r32});
        }
    };

    // 3. Core LoRAs (shared A across passes, pre-folded B_eff per extra pass).
    out.core_loras_.resize(static_cast<std::size_t>(ep) * config.core_len() * slot_count);
    for (std::uint32_t lid = config.core_start; lid < config.core_end; ++lid) {
        for (const LoraTargetSpec& spec : targets) {
            const std::string pfx = resolve_lora_prefix(hdr, config.is_v3_schema, true,
                                                        config.core_start, config.core_end, lid,
                                                        spec.suffix);
            if (pfx.empty()) { continue; }
            const auto& ta_e        = *require_entry(hdr, pfx + ".lora_a");
            const auto& tb_e        = *require_entry(hdr, pfx + ".lora_b");
            const std::size_t rank  = static_cast<std::size_t>(ta_e.shape[0]);
            const std::size_t in_d  = static_cast<std::size_t>(ta_e.shape[1]);
            const std::size_t out_d = static_cast<std::size_t>(tb_e.shape[0]);
            const float base_scale  = config.lora_alpha > 0.0F ? (config.lora_alpha / static_cast<float>(rank)) : 1.0F;

            const Tensor a_t =
                stage_tensor(read_req(pfx + ".lora_a"),
                             {static_cast<std::int32_t>(in_d), static_cast<std::int32_t>(rank)});
            const std::vector<float> raw_b = read_req(pfx + ".lora_b");
            const auto pd                  = read_opt(pfx + ".pass_delta");
            const auto rd                  = read_opt(pfx + ".rem_delta");
            const int n_slots = pd ? static_cast<int>(find_entry(hdr, pfx + ".pass_delta")->shape[0]) : 0;

            for (std::uint32_t p = 1U; p < T; ++p) {
                const int p_idx   = static_cast<int>(p - 1U);
                const int rem_idx = static_cast<int>(T - 1U - p);
                std::vector<float> scales(rank, base_scale);
                if (config.per_pass_conditioning && pd && rd && n_slots > 0) {
                    const std::size_t pi = static_cast<std::size_t>(clamp_slot(p_idx, n_slots, max_slot));
                    const std::size_t ri = static_cast<std::size_t>(clamp_slot(rem_idx, n_slots, max_slot));
                    for (std::size_t r = 0; r < rank; ++r) {
                        scales[r] = (1.0F + (*pd)[pi * rank + r] + (*rd)[ri * rank + r]) * base_scale;
                    }
                }
                LoraPairView& dst =
                    out.core_loras_[(static_cast<std::size_t>(p - 1U) * config.core_len() +
                                     (lid - config.core_start)) *
                                        slot_count +
                                    spec.slot];
                dst.a = a_t;
                fold_and_stage_b(raw_b, out_d, rank, scales, spec, dst);
            }
        }
    }

    // 4. Coda LoRAs (static pass 0).
    out.coda_loras_.resize(static_cast<std::size_t>(config.coda_lora_layers) * slot_count);
    const std::uint32_t coda_end = std::min(geometry.num_layers, config.core_end + config.coda_lora_layers);
    for (std::uint32_t lid = config.core_end; lid < coda_end; ++lid) {
        for (const LoraTargetSpec& spec : targets) {
            const std::string pfx = resolve_lora_prefix(hdr, config.is_v3_schema, false,
                                                        config.core_start, config.core_end, lid,
                                                        spec.suffix);
            if (pfx.empty()) { continue; }
            const auto& ta_e        = *require_entry(hdr, pfx + ".lora_a");
            const auto& tb_e        = *require_entry(hdr, pfx + ".lora_b");
            const std::size_t rank  = static_cast<std::size_t>(ta_e.shape[0]);
            const std::size_t in_d  = static_cast<std::size_t>(ta_e.shape[1]);
            const std::size_t out_d = static_cast<std::size_t>(tb_e.shape[0]);
            const float base_scale  = config.lora_alpha > 0.0F ? (config.lora_alpha / static_cast<float>(rank)) : 1.0F;

            LoraPairView& dst =
                out.coda_loras_[static_cast<std::size_t>(lid - config.core_end) * slot_count +
                                spec.slot];
            dst.a = stage_tensor(read_req(pfx + ".lora_a"),
                                 {static_cast<std::int32_t>(in_d), static_cast<std::int32_t>(rank)});
            const std::vector<float> raw_b = read_req(pfx + ".lora_b");
            const std::vector<float> scales(rank, base_scale);
            fold_and_stage_b(raw_b, out_d, rank, scales, spec, dst);
        }
    }

    if (cursor != planned_bytes) {
        throw std::logic_error("loop adapter: planned byte count (" + std::to_string(planned_bytes) +
                               ") disagrees with staged bytes (" + std::to_string(cursor) + ")");
    }
    if (planned_bytes > 0U) {
        out.backing_.copy_from_host(host_staging.data(), planned_bytes, 0);
    }
    return out;
}

} // namespace infernix::models::common::loop
