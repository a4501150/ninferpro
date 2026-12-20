#pragma once

// EXL3 trellis ("mul1") stored-format geometry shared by the artifact reader, the loader and the
// EXL3 linear/expert kernels (tools/artifact/codecs/exl3.py mirrors it). A dense matrix of logical
// shape [n, k] (output rows, input columns) stores its native trellis tiles [k/16, n/16, 8 *
// bits_x2] uint16, then the FP16 input scales suh [k] and output scales svh [n], each plane
// 256-byte aligned. An expert bank [experts, hidden, intermediate] holds per expert three dense
// payloads (gate/w1 and up/w3 as [intermediate, hidden], down/w2 as [hidden, intermediate]), 256-byte
// aligned within the record, records padded to 4 KiB.

#include "core/weight.h"

#include <cstdint>

namespace infernix::exl3 {

inline constexpr std::uint64_t kPlaneAlignment = 256;
inline constexpr std::uint64_t kRecordAlignment = 4096;
inline constexpr std::uint32_t kTileSide = 16;
inline constexpr std::uint32_t kTileElements = 256;

[[nodiscard]] constexpr bool is_exl3(QType format) noexcept {
    return format == QType::EXL3_MUL1_2_5 || format == QType::EXL3_MUL1_3 ||
           format == QType::EXL3_MUL1_5 || format == QType::EXL3_MUL1_6;
}

// Twice the bitrate per weight (2.5 bpw -> 5, 3 -> 6, 5 -> 10, 6 -> 12).
[[nodiscard]] constexpr std::uint32_t bits_x2(QType format) noexcept {
    switch (format) {
    case QType::EXL3_MUL1_2_5:
        return 5;
    case QType::EXL3_MUL1_3:
        return 6;
    case QType::EXL3_MUL1_5:
        return 10;
    case QType::EXL3_MUL1_6:
        return 12;
    default:
        return 0;
    }
}

[[nodiscard]] constexpr std::uint32_t tile_u16_words(QType format) noexcept {
    return 8 * bits_x2(format);
}

constexpr std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
    return (value + alignment - 1) / alignment * alignment;
}

struct DenseGeometry {
    std::uint64_t n             = 0;
    std::uint64_t k             = 0;
    std::uint64_t trellis_bytes = 0;
    std::uint64_t suh_offset    = 0;
    std::uint64_t suh_bytes     = 0;
    std::uint64_t svh_offset    = 0;
    std::uint64_t svh_bytes     = 0;
    std::uint64_t payload_bytes = 0;
};

[[nodiscard]] constexpr DenseGeometry dense_geometry(QType format, std::uint64_t n,
                                                     std::uint64_t k) noexcept {
    DenseGeometry g;
    g.n              = n;
    g.k              = k;
    g.trellis_bytes  = (k / kTileSide) * (n / kTileSide) * tile_u16_words(format) * 2;
    g.suh_offset     = align_up(g.trellis_bytes, kPlaneAlignment);
    g.suh_bytes      = 2 * k;
    g.svh_offset     = align_up(g.suh_offset + g.suh_bytes, kPlaneAlignment);
    g.svh_bytes      = 2 * n;
    g.payload_bytes  = g.svh_offset + g.svh_bytes;
    return g;
}

struct ExpertGeometry {
    std::uint64_t experts          = 0;
    std::uint64_t hidden           = 0;
    std::uint64_t intermediate     = 0;
    std::uint64_t up_offset        = 0;
    std::uint64_t down_offset      = 0;
    std::uint64_t record_bytes     = 0;
    std::uint64_t record_stride    = 0;
    DenseGeometry gate;
    DenseGeometry down;
};

[[nodiscard]] constexpr ExpertGeometry expert_geometry(QType format, std::uint64_t experts,
                                                       std::uint64_t hidden,
                                                       std::uint64_t intermediate) noexcept {
    ExpertGeometry g;
    g.experts      = experts;
    g.hidden       = hidden;
    g.intermediate = intermediate;
    g.gate         = dense_geometry(format, intermediate, hidden);
    g.down         = dense_geometry(format, hidden, intermediate);
    g.up_offset    = align_up(g.gate.payload_bytes, kPlaneAlignment);
    g.down_offset  = align_up(g.up_offset + g.gate.payload_bytes, kPlaneAlignment);
    g.record_bytes = g.down_offset + g.down.payload_bytes;
    g.record_stride = align_up(g.record_bytes, kRecordAlignment);
    return g;
}

} // namespace infernix::exl3
