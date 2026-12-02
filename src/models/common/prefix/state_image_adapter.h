#pragma once

// Model-neutral adapter between a family's lane state buffers (e.g. recurrent states, indexer/QSA
// rings, drafter state, saved head residual) and the centralized 3-tier prefix cache
// (src/models/common/prefix/tiered_cache.h).
//
// Each model family implements this interface once over its own StateImageLayout / LaneStateImage.
// Calls happen only at snapshot capture, restore, and Disk header validation — never inside a
// layer's forward or decode hot path.

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::common::prefix {

inline constexpr std::size_t kStateHeaderBytes = 256;
using PackedStateHeader                        = std::array<std::byte, kStateHeaderBytes>;

// Segmented Host placement (or contiguous Device staging) of one packed state image.
struct HostImage {
    std::span<std::byte* const> segments;
    std::size_t segment_bytes = 0;
};

struct HostImageConst {
    std::span<const std::byte* const> segments;
    std::size_t segment_bytes = 0;
};

// Half-open KV plane range [begin, end) belonging to one decoder group or KV layer.
struct KvPlaneRange {
    std::size_t begin = 0;
    std::size_t end   = 0;

    [[nodiscard]] bool empty() const noexcept { return begin >= end; }
};

class StateImageAdapter {
public:
    virtual ~StateImageAdapter() = default;

    [[nodiscard]] virtual std::size_t image_bytes() const noexcept       = 0;
    [[nodiscard]] virtual std::uint64_t image_fingerprint() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t groups() const noexcept          = 0;
    [[nodiscard]] virtual std::uint32_t lanes() const noexcept           = 0;

    // KV planes read/written by decoder group `group` (empty if `group` touches no KV planes).
    [[nodiscard]] virtual KvPlaneRange group_kv_planes(std::uint32_t group) const noexcept = 0;
    // All KV layers in page order (used when copying a full tail page at once).
    [[nodiscard]] virtual std::uint32_t kv_layers() const noexcept                       = 0;
    [[nodiscard]] virtual KvPlaneRange kv_layer_planes(std::uint32_t kv_layer) const noexcept = 0;

    // Group copies between a lane's live Device buffers and segmented Host (or Device) buffers.
    virtual void copy_group_to_host(std::uint32_t group, std::uint32_t lane,
                                    const HostImage& destination, cudaStream_t stream) const = 0;
    virtual void copy_group_from_host(std::uint32_t group, const HostImageConst& source,
                                      std::uint32_t lane, cudaStream_t stream) const = 0;
    virtual void copy_group_from_packed(std::uint32_t group, const std::byte* device_packed,
                                        std::uint32_t lane, cudaStream_t stream) const = 0;

    // Whole-image copies between a lane's live Device buffers, packed Device staging, and Host.
    virtual void copy_lane_to_packed(std::uint32_t lane, std::byte* device_packed,
                                     cudaStream_t stream) const = 0;
    virtual void copy_packed_to_host(const std::byte* device_packed, const HostImage& destination,
                                     cudaStream_t stream) const = 0;

    // Direct GPU-to-GPU copies between two execution lanes (idle-lane GPU snapshot slots).
    virtual void copy_lane_to_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                                   cudaStream_t stream) const = 0;
    virtual void copy_group_lane_to_lane(std::uint32_t group, std::uint32_t src_lane,
                                         std::uint32_t dst_lane, cudaStream_t stream) const = 0;

    // Validates that `image_begin` holds a valid packed header for this layout and matches
    // `expected` (used to verify Disk-fetched images against the journaled header).
    [[nodiscard]] virtual bool verify_packed_header(const std::byte* image_begin,
                                                    const PackedStateHeader& expected) const noexcept = 0;
};

} // namespace infernix::models::common::prefix
