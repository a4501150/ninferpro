#pragma once

// Qwen4 LoRA projection slot mapping and loop geometry descriptors for
// `models::common::loop::{probe_loop_adapter, load_loop_adapter, build_loop_schedule}`.

#include "models/common/loop/gated_workspace_adapter.h"
#include "models/qwen4/config.h"

#include <array>
#include <cstdint>
#include <vector>

namespace infernix::models::qwen4 {

enum class LoopLoraSlot : std::uint16_t {
    GdnQkv = 0,
    GdnZ,
    GdnA,
    GdnB,
    GdnOut,
    AttnQ, // head-interleaved [q, gate] split into (b_eff -> q, b_eff_split -> gate)
    AttnK,
    AttnV,
    AttnO,
    MoeRouter,
    SharedGate,
    SharedUp,
    SharedDown,
    Count,
};

inline constexpr std::uint16_t kLoopLoraSlotCount = static_cast<std::uint16_t>(LoopLoraSlot::Count);

[[nodiscard]] inline common::loop::LoopModelGeometry qwen4_loop_geometry(const TextConfig& c) noexcept {
    return {.num_layers = c.num_hidden_layers, .hidden_size = c.hidden_size, .streams = c.hc.streams};
}

[[nodiscard]] inline std::vector<std::uint8_t> qwen4_layer_kind_tags(const TextConfig& c) {
    std::vector<std::uint8_t> tags;
    tags.reserve(c.layer_types.size());
    for (const MixerKind kind : c.layer_types) {
        tags.push_back(static_cast<std::uint8_t>(kind));
    }
    return tags;
}

[[nodiscard]] inline std::array<common::loop::LoraTargetSpec, kLoopLoraSlotCount>
qwen4_loop_targets(const TextConfig& c) noexcept {
    using S = LoopLoraSlot;
    return {{
        {static_cast<std::uint16_t>(S::GdnQkv), "linear_attn.in_proj_qkv"},
        {static_cast<std::uint16_t>(S::GdnZ), "linear_attn.in_proj_z"},
        {static_cast<std::uint16_t>(S::GdnA), "linear_attn.in_proj_a"},
        {static_cast<std::uint16_t>(S::GdnB), "linear_attn.in_proj_b"},
        {static_cast<std::uint16_t>(S::GdnOut), "linear_attn.out_proj"},
        {static_cast<std::uint16_t>(S::AttnQ), "self_attn.q_proj", true, c.attention.heads,
         c.attention.head_dim},
        {static_cast<std::uint16_t>(S::AttnK), "self_attn.k_proj"},
        {static_cast<std::uint16_t>(S::AttnV), "self_attn.v_proj"},
        {static_cast<std::uint16_t>(S::AttnO), "self_attn.o_proj"},
        {static_cast<std::uint16_t>(S::MoeRouter), "mlp.gate"},
        {static_cast<std::uint16_t>(S::SharedGate), "mlp.shared_expert.gate_proj"},
        {static_cast<std::uint16_t>(S::SharedUp), "mlp.shared_expert.up_proj"},
        {static_cast<std::uint16_t>(S::SharedDown), "mlp.shared_expert.down_proj"},
    }};
}

} // namespace infernix::models::qwen4
