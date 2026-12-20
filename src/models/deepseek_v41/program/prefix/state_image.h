#pragma once

// Packed state image of one DeepSeek-V4.1 lane at a frontier: every byte of mutable lane state
// outside its DeviceKVPagePool pages — every layer's BF16 sliding-window ring [512, 128], every
// ratio>1 KV-source layer's FP32 compressor pooling state [512, ratio] (kv + score), and the
// prompt-end capture's final collapsed hidden vector BF16 [5120] for zero-token resume.
//
// Parts follow decoder layer order so per-layer restores land in forward order:
//   header | layer 0 .. L-1: WindowRing (+ CompressorKv, CompressorScore on ratio>1 KV sources)
//          | group L: HeadSaved
//
// Engram hashes depend solely on the sequence's token ids (restored from prompt history), so
// Engram carries no mutable device state in the image.

#include "core/paged_kv_cache.h"
#include "models/common/prefix/state_image_adapter.h"
#include "models/deepseek_v41/config.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::deepseek_v41::prefix {

inline constexpr std::size_t kStateImageHeaderBytes = 256;
inline constexpr std::size_t kStateImageAlignment   = 256;

struct StateImageSpec {
    std::uint32_t layers         = 0;
    std::uint32_t dspark_layers  = 0; // optional DSpark sliding-window ring layers (0 when disabled)
    std::size_t head_dim         = 0;
    std::size_t window_bytes     = 0; // BF16 [head_dim, window_size] per layer
    std::size_t head_saved_bytes = 0; // BF16 [hidden_size] collapsed hidden for zero-token resume
    // Per decoder layer: compress ratio (>1) if the layer owns compressor pooling state, else 0.
    std::vector<std::uint32_t> compressor_state_ratios;
};

[[nodiscard]] StateImageSpec state_image_spec(const TextConfig& config,
                                              std::size_t head_saved_bytes,
                                              std::uint32_t dspark_layers = 0);

struct StateImagePart {
    enum class Kind : std::uint8_t {
        Header,
        WindowRing,
        CompressorKv,
        CompressorScore,
        HeadSaved,
        DSparkWindowRing,
    };

    Kind kind           = Kind::Header;
    // Decoder layer for WindowRing; compact compressor-state index for Compressor*; 0 otherwise.
    std::uint32_t index = 0;
    std::size_t offset  = 0;
    std::size_t bytes   = 0;
};

// Group g < layers is decoder layer g; group `layers` is the final head-saved group.
struct StateImageLayout {
    StateImageSpec spec;
    std::vector<StateImagePart> parts;
    std::vector<std::uint32_t> group_begin;
    std::size_t image_bytes   = 0;
    std::uint64_t fingerprint = 0;

    [[nodiscard]] std::uint32_t groups() const noexcept {
        return static_cast<std::uint32_t>(group_begin.size()) - 1U;
    }
};

[[nodiscard]] StateImageLayout plan_state_image(const StateImageSpec& spec);

struct StateImageHeader {
    std::uint32_t frontier = 0;
    bool opener            = false;
    bool head_residual     = false;
};

void write_state_image_header(const StateImageLayout& layout, const StateImageHeader& header,
                              std::byte* image_begin);
[[nodiscard]] std::optional<StateImageHeader> read_state_image_header(const StateImageLayout& layout,
                                                                      const std::byte* image_begin);
[[nodiscard]] common::prefix::PackedStateHeader
pack_state_image_header(const StateImageLayout& layout, const StateImageHeader& header);
[[nodiscard]] std::optional<StateImageHeader>
unpack_state_image_header(const StateImageLayout& layout,
                          const common::prefix::PackedStateHeader& packed);

// Where the Program keeps every lane's mutable non-paged state.
struct LaneStateBuffers {
    std::uint32_t lanes = 0;
    // Contiguous per layer: window_rings[l] is BF16 [head_dim, window, lanes] -> lane l starts at
    // window_rings[l] + lane * spec.window_bytes.
    std::vector<std::byte*> window_rings;
    // Contiguous per ratio>1 KV source: FP32 [head_dim, ratio, lanes] -> lane l starts at
    // base + lane * bytes_per_lane.
    std::vector<std::byte*> compressor_kv;
    std::vector<std::byte*> compressor_score;
    std::vector<std::size_t> compressor_lane_bytes;
    // Head-saved collapsed hidden: lane l at head_saved + lane * head_saved_stride.
    std::byte* head_saved         = nullptr;
    std::size_t head_saved_stride = 0;
    // Optional DSpark per-layer window rings (same window_bytes per lane as decoder layers).
    std::vector<std::byte*> dspark_window_rings;
};

using common::prefix::HostImage;
using common::prefix::HostImageConst;

class LaneStateImage {
public:
    LaneStateImage(const StateImageLayout& layout, const LaneStateBuffers& buffers);

    [[nodiscard]] const StateImageLayout& layout() const noexcept { return *layout_; }
    [[nodiscard]] std::uint32_t lanes() const noexcept { return buffers_.lanes; }
    [[nodiscard]] std::byte* device_part(const StateImagePart& part, std::uint32_t lane) const;

    void copy_lane_to_host(std::uint32_t lane, const HostImage& image, cudaStream_t stream) const;
    void copy_group_to_host(std::uint32_t group, std::uint32_t lane, const HostImage& image,
                            cudaStream_t stream) const;
    void copy_lane_to_packed(std::uint32_t lane, std::byte* packed, cudaStream_t stream) const;
    void copy_packed_to_host(const std::byte* packed, const HostImage& image,
                             cudaStream_t stream) const;

    void copy_group_from_host(std::uint32_t group, const HostImageConst& image, std::uint32_t lane,
                              cudaStream_t stream) const;
    void copy_group_from_packed(std::uint32_t group, const std::byte* packed, std::uint32_t lane,
                                cudaStream_t stream) const;

    void copy_lane_to_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                           cudaStream_t stream) const;
    void copy_group_lane_to_lane(std::uint32_t group, std::uint32_t src_lane,
                                 std::uint32_t dst_lane, cudaStream_t stream) const;

private:
    void check_lane(std::uint32_t lane) const;
    void check_image(std::size_t segments, std::size_t segment_bytes) const;

    const StateImageLayout* layout_ = nullptr;
    LaneStateBuffers buffers_;
};

struct PlaneRange {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

// Native-FP4 paged KV pool geometry: for each KV-source layer l (ratio r in {1, 2}):
//   compressed_kv: data U8 [256/r, 64, 1, P], scale U8 [32/r, 64, 1, P]
//   index_k (if owns_index_key): data U8 [64/r, 64, 1, P], scale U8 [4/r, 64, 1, P]
struct KvPageGeometry {
    KVPageGeometry geometry;
    std::uint32_t kv_layers = 0;
    std::vector<std::uint32_t> source_layers;
    std::vector<PlaneRange> layer_planes;
};

[[nodiscard]] KvPageGeometry kv_page_geometry(const TextConfig& config);

class DeepSeekStateImageAdapter final : public common::prefix::StateImageAdapter {
public:
    DeepSeekStateImageAdapter(const LaneStateImage& lanes, const KvPageGeometry& kv);

    [[nodiscard]] std::size_t image_bytes() const noexcept override {
        return lanes_->layout().image_bytes;
    }
    [[nodiscard]] std::uint64_t image_fingerprint() const noexcept override {
        return lanes_->layout().fingerprint;
    }
    [[nodiscard]] std::uint32_t groups() const noexcept override {
        return lanes_->layout().groups();
    }
    [[nodiscard]] std::uint32_t lanes() const noexcept override { return lanes_->lanes(); }
    [[nodiscard]] common::prefix::KvPlaneRange
    group_kv_planes(std::uint32_t group) const noexcept override;
    [[nodiscard]] std::uint32_t kv_layers() const noexcept override { return kv_.kv_layers; }
    [[nodiscard]] common::prefix::KvPlaneRange
    kv_layer_planes(std::uint32_t kv_layer) const noexcept override;

    void copy_group_to_host(std::uint32_t group, std::uint32_t lane, const HostImage& destination,
                            cudaStream_t stream) const override {
        lanes_->copy_group_to_host(group, lane, destination, stream);
    }
    void copy_group_from_host(std::uint32_t group, const HostImageConst& source, std::uint32_t lane,
                              cudaStream_t stream) const override {
        lanes_->copy_group_from_host(group, source, lane, stream);
    }
    void copy_group_from_packed(std::uint32_t group, const std::byte* device_packed,
                                std::uint32_t lane, cudaStream_t stream) const override {
        lanes_->copy_group_from_packed(group, device_packed, lane, stream);
    }
    void copy_lane_to_packed(std::uint32_t lane, std::byte* device_packed,
                             cudaStream_t stream) const override {
        lanes_->copy_lane_to_packed(lane, device_packed, stream);
    }
    void copy_packed_to_host(const std::byte* device_packed, const HostImage& destination,
                             cudaStream_t stream) const override {
        lanes_->copy_packed_to_host(device_packed, destination, stream);
    }
    void copy_lane_to_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                           cudaStream_t stream) const override {
        lanes_->copy_lane_to_lane(src_lane, dst_lane, stream);
    }
    void copy_group_lane_to_lane(std::uint32_t group, std::uint32_t src_lane,
                                 std::uint32_t dst_lane, cudaStream_t stream) const override {
        lanes_->copy_group_lane_to_lane(group, src_lane, dst_lane, stream);
    }
    [[nodiscard]] bool
    verify_packed_header(const std::byte* image_begin,
                         const common::prefix::PackedStateHeader& expected) const noexcept override;

private:
    const LaneStateImage* lanes_ = nullptr;
    KvPageGeometry kv_;
    std::vector<std::int32_t> group_kv_layer_;
};

} // namespace infernix::models::deepseek_v41::prefix
