#pragma once

// DeepSeek-V4.1-Flash DSpark drafter: 3-layer semi-autoregressive parallel block drafter
// conditioned on a 128-slot per-layer sliding-window KV ring materialized from tapped target
// features ([37, 38, 39] attention-input stream means), with all 3 x 128 EXL3 3.0-bpw routed
// experts resident in VRAM, followed by the frozen target LM head, sequential rank-256 Markov
// transition head, and FP32 confidence head. The Program owns the ring, identity frame table, and
// every IO buffer; this class owns no mutable state or device allocations.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/sparse_latent_attention.h"
#include "models/deepseek_v41/config.h"
#include "models/deepseek_v41/execution/parameters.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::models::deepseek_v41::execution {

// Materializes committed target features [0, counts[b]) of each row into the 3-layer sliding-window
// ring at slot positions[b * width + w] % window of lane table_rows[b].
struct DSparkContextCall {
    Tensor features;   // BF16 [taps * H, batch * width]
    Tensor positions;  // I32 [batch * width]
    Tensor table_rows; // I32 [batch]
    Tensor counts;     // I32 [batch], 0 <= counts[b] <= width
    std::int32_t batch = 0;
    std::int32_t width = 0;
};

// Runs one parallel block proposal of width = block_size (= 5) tokens [anchor, noise x 4] per row
// across all 3 DSpark layers, then samples K = width sequential drafts, top-16 candidate laws, and
// FP32 acceptance confidences. 100% device-side and CUDA-Graphable.
struct DSparkProposalCall {
    Tensor anchors;       // I32 [batch]
    Tensor frontiers;     // I32 [batch]: committed context length before anchor
    Tensor valid_columns; // I32 [batch]: every entry == width
    Tensor table_rows;    // I32 [batch]
    const ops::SamplingConfig* configs = nullptr; // device SamplingConfig[batch]
    std::int32_t batch                 = 0;
    std::int32_t width                 = 0; // block_size (= 5)
    Tensor ids;                             // I32 [width, batch] scratch
    Tensor positions;                       // I32 [width, batch] scratch
    Tensor drafts;                          // I32 [width, batch]
    Tensor candidates;                      // I32 [16, width, batch]
    Tensor proposal_q;                      // FP32 [16, width, batch]
    Tensor confidence;                      // FP32 [width, batch]
};

class DSpark {
public:
    DSpark(const Parameters& parameters, DeviceContext& device, WorkspaceArena& work,
           std::vector<ops::WindowRingView> ring, const std::int32_t* identity_frames,
           std::int32_t token_domain, std::uint32_t* error);
    DSpark(const DSpark&)            = delete;
    DSpark& operator=(const DSpark&) = delete;

    void materialize(const DSparkContextCall& call);
    void propose(const DSparkProposalCall& call);

    [[nodiscard]] static std::size_t workspace_bytes(const Config& config, std::int32_t max_batch,
                                                     std::int32_t context_columns);

private:
    const Parameters& parameters_;
    const DSparkParameters& p_;
    const DSparkConfig& config_;
    DeviceContext& device_;
    WorkspaceArena& work_;
    std::vector<ops::WindowRingView> ring_;
    const std::int32_t* identity_frames_ = nullptr; // device I32 [experts] = {0, 1, ..., E-1}
    std::int32_t token_domain_           = 0;
    std::uint32_t* error_                = nullptr;
};

} // namespace infernix::models::deepseek_v41::execution
