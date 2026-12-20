#include "models/deepseek_v41/program/prefix/state_image.h"

#include "core/device.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41::prefix {
namespace {

constexpr std::uint64_t kHeaderMagic   = 0x31584D4934565344ULL; // "DSV4IMX1"
constexpr std::uint32_t kHeaderVersion = 1;

struct PackedHeader {
    std::uint64_t magic       = 0;
    std::uint32_t version     = 0;
    std::uint32_t flags       = 0; // bit 0 opener, bit 1 head_residual
    std::uint64_t fingerprint = 0;
    std::uint64_t image_bytes = 0;
    std::uint32_t frontier    = 0;
    std::uint32_t reserved    = 0;
};
static_assert(sizeof(PackedHeader) <= kStateImageHeaderBytes);

std::size_t align_up(std::size_t bytes) noexcept {
    return (bytes + kStateImageAlignment - 1U) / kStateImageAlignment * kStateImageAlignment;
}

std::uint64_t fnv1a(std::uint64_t hash, std::uint64_t value) noexcept {
    for (int i = 0; i < 8; ++i) {
        hash ^= (value >> (8 * i)) & 0xFFU;
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

template <class Copy>
void for_each_segment_run(std::size_t offset, std::size_t bytes, std::size_t segment_bytes,
                          Copy&& copy) {
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t at      = offset + done;
        const std::size_t segment = at / segment_bytes;
        const std::size_t within  = at % segment_bytes;
        const std::size_t run     = std::min(bytes - done, segment_bytes - within);
        copy(segment, within, done, run);
        done += run;
    }
}

} // namespace

StateImageSpec state_image_spec(const TextConfig& c, std::size_t head_saved_bytes,
                                std::uint32_t dspark_layers) {
    StateImageSpec spec;
    spec.layers           = c.num_hidden_layers;
    spec.dspark_layers    = dspark_layers;
    spec.head_dim         = c.head_dim;
    spec.window_bytes     = 2ULL * c.head_dim * c.window_size;
    spec.head_saved_bytes = head_saved_bytes;
    spec.compressor_state_ratios.assign(c.num_hidden_layers, 0U);
    for (const std::uint32_t l : c.kv_source_layers) {
        if (c.compress_ratios[l] > 1) { spec.compressor_state_ratios[l] = c.compress_ratios[l]; }
    }
    if (spec.layers == 0 || spec.window_bytes == 0) {
        throw std::invalid_argument("DeepSeek-V4.1 state image: invalid model geometry");
    }
    return spec;
}

StateImageLayout plan_state_image(const StateImageSpec& spec) {
    if (spec.layers == 0 || spec.compressor_state_ratios.size() != spec.layers) {
        throw std::invalid_argument("DeepSeek-V4.1 state image: invalid layer specification");
    }
    StateImageLayout layout;
    layout.spec        = spec;
    std::size_t offset = 0;
    const auto add_part = [&](StateImagePart::Kind kind, std::uint32_t index, std::size_t bytes) {
        if (bytes == 0) { throw std::invalid_argument("DeepSeek-V4.1 state image: zero-byte part"); }
        layout.parts.push_back(StateImagePart{kind, index, offset, bytes});
        offset = align_up(offset + bytes);
    };
    add_part(StateImagePart::Kind::Header, 0, kStateImageHeaderBytes);
    std::uint32_t cs_index = 0;
    for (std::uint32_t l = 0; l < spec.layers; ++l) {
        layout.group_begin.push_back(static_cast<std::uint32_t>(layout.parts.size()));
        add_part(StateImagePart::Kind::WindowRing, l, spec.window_bytes);
        const std::uint32_t ratio = spec.compressor_state_ratios[l];
        if (ratio > 1) {
            const std::size_t state_bytes = sizeof(float) * spec.head_dim * ratio;
            add_part(StateImagePart::Kind::CompressorKv, cs_index, state_bytes);
            add_part(StateImagePart::Kind::CompressorScore, cs_index, state_bytes);
            ++cs_index;
        }
    }
    layout.group_begin.push_back(static_cast<std::uint32_t>(layout.parts.size()));
    if (spec.head_saved_bytes != 0) {
        add_part(StateImagePart::Kind::HeadSaved, 0, spec.head_saved_bytes);
    }
    for (std::uint32_t dl = 0; dl < spec.dspark_layers; ++dl) {
        add_part(StateImagePart::Kind::DSparkWindowRing, dl, spec.window_bytes);
    }
    layout.group_begin.push_back(static_cast<std::uint32_t>(layout.parts.size()));
    layout.image_bytes = offset;
    std::uint64_t hash = 0xCBF29CE484222325ULL;
    for (const StateImagePart& part : layout.parts) {
        hash = fnv1a(hash, static_cast<std::uint64_t>(part.kind));
        hash = fnv1a(hash, part.index);
        hash = fnv1a(hash, part.offset);
        hash = fnv1a(hash, part.bytes);
    }
    layout.fingerprint = hash;
    return layout;
}

void write_state_image_header(const StateImageLayout& layout, const StateImageHeader& header,
                              std::byte* image_begin) {
    PackedHeader packed;
    packed.magic       = kHeaderMagic;
    packed.version     = kHeaderVersion;
    packed.flags       = (header.opener ? 1U : 0U) | (header.head_residual ? 2U : 0U);
    packed.fingerprint = layout.fingerprint;
    packed.image_bytes = layout.image_bytes;
    packed.frontier    = header.frontier;
    std::memset(image_begin, 0, kStateImageHeaderBytes);
    std::memcpy(image_begin, &packed, sizeof(packed));
}

std::optional<StateImageHeader> read_state_image_header(const StateImageLayout& layout,
                                                        const std::byte* image_begin) {
    PackedHeader packed;
    std::memcpy(&packed, image_begin, sizeof(packed));
    if (packed.magic != kHeaderMagic || packed.version != kHeaderVersion ||
        packed.fingerprint != layout.fingerprint || packed.image_bytes != layout.image_bytes ||
        (packed.flags & ~3U) != 0) {
        return std::nullopt;
    }
    StateImageHeader header;
    header.frontier      = packed.frontier;
    header.opener        = (packed.flags & 1U) != 0;
    header.head_residual = (packed.flags & 2U) != 0;
    return header;
}

common::prefix::PackedStateHeader pack_state_image_header(const StateImageLayout& layout,
                                                          const StateImageHeader& header) {
    common::prefix::PackedStateHeader out{};
    write_state_image_header(layout, header, out.data());
    return out;
}

std::optional<StateImageHeader>
unpack_state_image_header(const StateImageLayout& layout,
                          const common::prefix::PackedStateHeader& packed) {
    return read_state_image_header(layout, packed.data());
}

LaneStateImage::LaneStateImage(const StateImageLayout& layout, const LaneStateBuffers& buffers)
    : layout_(&layout), buffers_(buffers) {
    const StateImageSpec& spec = layout.spec;
    std::size_t cs_count       = 0;
    for (const std::uint32_t r : spec.compressor_state_ratios) {
        if (r > 1) { ++cs_count; }
    }
    if (buffers.lanes == 0 || buffers.window_rings.size() != spec.layers ||
        buffers.dspark_window_rings.size() != spec.dspark_layers ||
        buffers.compressor_kv.size() != cs_count || buffers.compressor_score.size() != cs_count ||
        buffers.compressor_lane_bytes.size() != cs_count ||
        (spec.head_saved_bytes != 0 &&
         (buffers.head_saved == nullptr || buffers.head_saved_stride < spec.head_saved_bytes))) {
        throw std::invalid_argument("DeepSeek-V4.1 state image: lane buffers mismatch layout");
    }
    for (const std::byte* p : buffers.window_rings) {
        if (p == nullptr) {
            throw std::invalid_argument("DeepSeek-V4.1 state image: null window ring");
        }
    }
    for (const std::byte* p : buffers.dspark_window_rings) {
        if (p == nullptr) {
            throw std::invalid_argument("DeepSeek-V4.1 state image: null DSpark window ring");
        }
    }
    for (std::size_t i = 0; i < cs_count; ++i) {
        if (buffers.compressor_kv[i] == nullptr || buffers.compressor_score[i] == nullptr ||
            buffers.compressor_lane_bytes[i] == 0) {
            throw std::invalid_argument("DeepSeek-V4.1 state image: null compressor state");
        }
    }
}

std::byte* LaneStateImage::device_part(const StateImagePart& part, std::uint32_t lane) const {
    check_lane(lane);
    switch (part.kind) {
    case StateImagePart::Kind::Header:
        break;
    case StateImagePart::Kind::WindowRing:
        return buffers_.window_rings.at(part.index) +
               static_cast<std::size_t>(lane) * layout_->spec.window_bytes;
    case StateImagePart::Kind::CompressorKv:
        return buffers_.compressor_kv.at(part.index) +
               static_cast<std::size_t>(lane) * buffers_.compressor_lane_bytes.at(part.index);
    case StateImagePart::Kind::CompressorScore:
        return buffers_.compressor_score.at(part.index) +
               static_cast<std::size_t>(lane) * buffers_.compressor_lane_bytes.at(part.index);
    case StateImagePart::Kind::HeadSaved:
        return buffers_.head_saved + static_cast<std::size_t>(lane) * buffers_.head_saved_stride;
    case StateImagePart::Kind::DSparkWindowRing:
        return buffers_.dspark_window_rings.at(part.index) +
               static_cast<std::size_t>(lane) * layout_->spec.window_bytes;
    }
    throw std::logic_error("DeepSeek-V4.1 state image: header has no device bytes");
}

void LaneStateImage::check_lane(std::uint32_t lane) const {
    if (lane >= buffers_.lanes) {
        throw std::out_of_range("DeepSeek-V4.1 state image: lane out of range");
    }
}

void LaneStateImage::check_image(std::size_t segments, std::size_t segment_bytes) const {
    if (segment_bytes == 0 || segments * segment_bytes < layout_->image_bytes) {
        throw std::invalid_argument("DeepSeek-V4.1 state image: host segments too small");
    }
}

void LaneStateImage::copy_lane_to_host(std::uint32_t lane, const HostImage& image,
                                       cudaStream_t stream) const {
    check_image(image.segments.size(), image.segment_bytes);
    for (std::size_t p = 1; p < layout_->parts.size(); ++p) {
        const StateImagePart& part = layout_->parts[p];
        const std::byte* source    = device_part(part, lane);
        for_each_segment_run(
            part.offset, part.bytes, image.segment_bytes,
            [&](std::size_t segment, std::size_t within, std::size_t done, std::size_t run) {
                CUDA_CHECK(cudaMemcpyAsync(image.segments[segment] + within, source + done, run,
                                           cudaMemcpyDefault, stream));
            });
    }
}

void LaneStateImage::copy_group_to_host(std::uint32_t group, std::uint32_t lane,
                                        const HostImage& image, cudaStream_t stream) const {
    check_image(image.segments.size(), image.segment_bytes);
    if (group >= layout_->groups()) {
        throw std::out_of_range("DeepSeek-V4.1 state image: group out of range");
    }
    for (std::uint32_t p = layout_->group_begin[group]; p < layout_->group_begin[group + 1U]; ++p) {
        const StateImagePart& part = layout_->parts[p];
        const std::byte* source    = device_part(part, lane);
        for_each_segment_run(
            part.offset, part.bytes, image.segment_bytes,
            [&](std::size_t segment, std::size_t within, std::size_t done, std::size_t run) {
                CUDA_CHECK(cudaMemcpyAsync(image.segments[segment] + within, source + done, run,
                                           cudaMemcpyDefault, stream));
            });
    }
}

void LaneStateImage::copy_lane_to_packed(std::uint32_t lane, std::byte* packed,
                                         cudaStream_t stream) const {
    for (std::size_t p = 1; p < layout_->parts.size(); ++p) {
        const StateImagePart& part = layout_->parts[p];
        CUDA_CHECK(cudaMemcpyAsync(packed + part.offset, device_part(part, lane), part.bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void LaneStateImage::copy_packed_to_host(const std::byte* packed, const HostImage& image,
                                         cudaStream_t stream) const {
    check_image(image.segments.size(), image.segment_bytes);
    for_each_segment_run(
        0, layout_->image_bytes, image.segment_bytes,
        [&](std::size_t segment, std::size_t within, std::size_t done, std::size_t run) {
            CUDA_CHECK(cudaMemcpyAsync(image.segments[segment] + within, packed + done, run,
                                       cudaMemcpyDefault, stream));
        });
}

void LaneStateImage::copy_group_from_host(std::uint32_t group, const HostImageConst& image,
                                          std::uint32_t lane, cudaStream_t stream) const {
    check_image(image.segments.size(), image.segment_bytes);
    if (group >= layout_->groups()) {
        throw std::out_of_range("DeepSeek-V4.1 state image: group out of range");
    }
    for (std::uint32_t p = layout_->group_begin[group]; p < layout_->group_begin[group + 1U]; ++p) {
        const StateImagePart& part = layout_->parts[p];
        std::byte* destination     = device_part(part, lane);
        for_each_segment_run(
            part.offset, part.bytes, image.segment_bytes,
            [&](std::size_t segment, std::size_t within, std::size_t done, std::size_t run) {
                CUDA_CHECK(cudaMemcpyAsync(destination + done, image.segments[segment] + within,
                                           run, cudaMemcpyDefault, stream));
            });
    }
}

void LaneStateImage::copy_group_from_packed(std::uint32_t group, const std::byte* packed,
                                            std::uint32_t lane, cudaStream_t stream) const {
    if (group >= layout_->groups()) {
        throw std::out_of_range("DeepSeek-V4.1 state image: group out of range");
    }
    for (std::uint32_t p = layout_->group_begin[group]; p < layout_->group_begin[group + 1U]; ++p) {
        const StateImagePart& part = layout_->parts[p];
        CUDA_CHECK(cudaMemcpyAsync(device_part(part, lane), packed + part.offset, part.bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void LaneStateImage::copy_lane_to_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                                       cudaStream_t stream) const {
    check_lane(src_lane);
    check_lane(dst_lane);
    for (std::size_t p = 1; p < layout_->parts.size(); ++p) {
        const StateImagePart& part = layout_->parts[p];
        CUDA_CHECK(cudaMemcpyAsync(device_part(part, dst_lane), device_part(part, src_lane),
                                   part.bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

void LaneStateImage::copy_group_lane_to_lane(std::uint32_t group, std::uint32_t src_lane,
                                             std::uint32_t dst_lane, cudaStream_t stream) const {
    check_lane(src_lane);
    check_lane(dst_lane);
    if (group >= layout_->groups()) {
        throw std::out_of_range("DeepSeek-V4.1 state image: group out of range");
    }
    for (std::uint32_t p = layout_->group_begin[group]; p < layout_->group_begin[group + 1U]; ++p) {
        const StateImagePart& part = layout_->parts[p];
        CUDA_CHECK(cudaMemcpyAsync(device_part(part, dst_lane), device_part(part, src_lane),
                                   part.bytes, cudaMemcpyDeviceToDevice, stream));
    }
}

KvPageGeometry kv_page_geometry(const TextConfig& c) {
    KvPageGeometry out;
    out.kv_layers     = static_cast<std::uint32_t>(c.kv_source_layers.size());
    out.source_layers = c.kv_source_layers;
    out.layer_planes.reserve(out.kv_layers);
    for (const std::uint32_t l : c.kv_source_layers) {
        const std::int32_t r = static_cast<std::int32_t>(c.compress_ratios.at(l));
        if (r != 1 && r != 2) {
            throw std::invalid_argument("DeepSeek-V4.1 KV pool requires compress ratio 1 or 2");
        }
        const std::size_t begin = out.geometry.planes.size();
        // Compressed KV (NVFP4, D=512, block=16, E4M3 scale): 256 B data + 32 B scale per slot.
        out.geometry.planes.push_back({DType::U8, 256 / r, 1});
        out.geometry.planes.push_back({DType::U8, 32 / r, 1});
        // Indexer K (MXFP4, D=128, block=32, E8M0 scale): 64 B data + 4 B scale per slot.
        if (c.owns_index_key(l)) {
            out.geometry.planes.push_back({DType::U8, 64 / r, 1});
            out.geometry.planes.push_back({DType::U8, 4 / r, 1});
        }
        out.layer_planes.push_back(PlaneRange{begin, out.geometry.planes.size()});
    }
    return out;
}

DeepSeekStateImageAdapter::DeepSeekStateImageAdapter(const LaneStateImage& lanes,
                                                     const KvPageGeometry& kv)
    : lanes_(&lanes), kv_(kv) {
    group_kv_layer_.assign(lanes.layout().groups(), -1);
    for (std::uint32_t i = 0; i < kv_.source_layers.size(); ++i) {
        const std::uint32_t layer = kv_.source_layers[i];
        if (layer < group_kv_layer_.size()) { group_kv_layer_[layer] = static_cast<std::int32_t>(i); }
    }
}

common::prefix::KvPlaneRange
DeepSeekStateImageAdapter::group_kv_planes(std::uint32_t group) const noexcept {
    if (group >= group_kv_layer_.size() || group_kv_layer_[group] < 0) { return {}; }
    return kv_layer_planes(static_cast<std::uint32_t>(group_kv_layer_[group]));
}

common::prefix::KvPlaneRange
DeepSeekStateImageAdapter::kv_layer_planes(std::uint32_t kv_layer) const noexcept {
    if (kv_layer >= kv_.layer_planes.size()) { return {}; }
    const PlaneRange r = kv_.layer_planes[kv_layer];
    return {r.begin, r.end};
}

bool DeepSeekStateImageAdapter::verify_packed_header(
    const std::byte* image_begin,
    const common::prefix::PackedStateHeader& expected) const noexcept {
    const auto actual = read_state_image_header(lanes_->layout(), image_begin);
    const auto want   = read_state_image_header(lanes_->layout(), expected.data());
    if (!actual || !want) { return false; }
    return actual->frontier == want->frontier && actual->opener == want->opener &&
           actual->head_residual == want->head_residual;
}

} // namespace infernix::models::deepseek_v41::prefix
