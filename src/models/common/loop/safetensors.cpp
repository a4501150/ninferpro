#include "models/common/loop/safetensors.h"

#include "models/common/frontend/digest.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::common::loop {
namespace {

constexpr std::uint64_t kMaxSafetensorsHeaderBytes = 128ULL << 20;

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float out             = 0.0F;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float f16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
    const std::uint32_t exp  = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x03FFU;
    std::uint32_t f          = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            std::uint32_t m = mant;
            std::uint32_t e = 127U - 14U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1U;
                --e;
            }
            m &= 0x03FFU;
            f = sign | (e << 23U) | (m << 13U);
        }
    } else if (exp == 31U) {
        f = sign | 0x7F800000U | (mant << 13U);
    } else {
        f = sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U);
    }
    float out = 0.0F;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

SafetensorsDType parse_dtype(std::string_view name) noexcept {
    if (name == "F32") { return SafetensorsDType::F32; }
    if (name == "BF16") { return SafetensorsDType::BF16; }
    if (name == "F16") { return SafetensorsDType::F16; }
    return SafetensorsDType::Other;
}

std::uint64_t dtype_bytes(SafetensorsDType dtype) noexcept {
    switch (dtype) {
    case SafetensorsDType::F32: return 4U;
    case SafetensorsDType::BF16:
    case SafetensorsDType::F16: return 2U;
    default: return 0U;
    }
}

} // namespace

std::uint64_t SafetensorsEntry::numel() const noexcept {
    std::uint64_t n = 1U;
    for (const std::int64_t d : shape) {
        if (d <= 0) { return 0U; }
        n *= static_cast<std::uint64_t>(d);
    }
    return n;
}

SafetensorsHeader probe_safetensors(const std::filesystem::path& path) {
    std::error_code ec;
    const std::uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("safetensors: cannot stat '" + path.string() + "': " + ec.message());
    }
    if (file_size < 8U) {
        throw std::runtime_error("safetensors: file too small: " + path.string());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("safetensors: cannot open '" + path.string() + "'"); }

    std::uint64_t hdr_len = 0;
    in.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
    if (!in || hdr_len == 0 || hdr_len > kMaxSafetensorsHeaderBytes || hdr_len > file_size - 8U) {
        throw std::runtime_error("safetensors: invalid header length in '" + path.string() + "'");
    }

    std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
    in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!in) { throw std::runtime_error("safetensors: truncated header in '" + path.string() + "'"); }

    nlohmann::json root;
    try {
        root = nlohmann::json::parse(hdr_str);
    } catch (const std::exception& e) {
        throw std::runtime_error("safetensors: JSON header parse failed in '" + path.string() +
                                 "': " + e.what());
    }
    if (!root.is_object()) {
        throw std::runtime_error("safetensors: header root is not an object in '" + path.string() + "'");
    }

    SafetensorsHeader out;
    out.path      = path;
    out.data_base = 8U + hdr_len;
    out.file_size = file_size;
    const std::uint64_t data_bytes = file_size - out.data_base;

    for (auto it = root.begin(); it != root.end(); ++it) {
        if (it.key() == "__metadata__") {
            if (it.value().is_object()) {
                for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
                    if (mit.value().is_string()) {
                        out.metadata.emplace(mit.key(), mit.value().get<std::string>());
                    }
                }
            }
            continue;
        }
        if (!it.value().is_object()) {
            throw std::runtime_error("safetensors: malformed entry '" + it.key() + "'");
        }
        const auto& obj = it.value();
        if (!obj.contains("dtype") || !obj["dtype"].is_string() || !obj.contains("shape") ||
            !obj["shape"].is_array() || !obj.contains("data_offsets") ||
            !obj["data_offsets"].is_array() || obj["data_offsets"].size() != 2U) {
            throw std::runtime_error("safetensors: missing fields in entry '" + it.key() + "'");
        }
        SafetensorsEntry entry;
        entry.dtype_name = obj["dtype"].get<std::string>();
        entry.dtype      = parse_dtype(entry.dtype_name);
        std::uint64_t nelem = 1U;
        for (const auto& dv : obj["shape"]) {
            if (!dv.is_number_integer()) {
                throw std::runtime_error("safetensors: non-integer dim in '" + it.key() + "'");
            }
            const std::int64_t dim = dv.get<std::int64_t>();
            if (dim < 0) {
                throw std::runtime_error("safetensors: negative dim in '" + it.key() + "'");
            }
            entry.shape.push_back(dim);
            if (dim > 0 && nelem > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(dim)) {
                throw std::runtime_error("safetensors: element count overflow in '" + it.key() + "'");
            }
            nelem *= static_cast<std::uint64_t>(dim);
        }
        if (!obj["data_offsets"][0].is_number_unsigned() || !obj["data_offsets"][1].is_number_unsigned()) {
            throw std::runtime_error("safetensors: non-unsigned data_offsets in '" + it.key() + "'");
        }
        const std::uint64_t off0 = obj["data_offsets"][0].get<std::uint64_t>();
        const std::uint64_t off1 = obj["data_offsets"][1].get<std::uint64_t>();
        if (off1 < off0 || off1 > data_bytes) {
            throw std::runtime_error("safetensors: data_offsets out of bounds for '" + it.key() + "'");
        }
        entry.data_offset = off0;
        entry.nbytes      = off1 - off0;
        const std::uint64_t eb = dtype_bytes(entry.dtype);
        if (eb != 0 && entry.nbytes != nelem * eb) {
            throw std::runtime_error("safetensors: byte size mismatch for '" + it.key() + "'");
        }
        out.tensors.emplace(it.key(), std::move(entry));
    }
    return out;
}

std::vector<float> read_safetensors_f32(std::ifstream& stream, const SafetensorsHeader& header,
                                        const SafetensorsEntry& entry,
                                        std::string_view tensor_name) {
    if (entry.dtype == SafetensorsDType::Other) {
        throw std::runtime_error("safetensors: unsupported dtype '" + entry.dtype_name + "' for '" +
                                 std::string(tensor_name) + "'");
    }
    const std::uint64_t nelem = entry.numel();
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(entry.nbytes));
    stream.seekg(static_cast<std::streamoff>(header.data_base + entry.data_offset), std::ios::beg);
    if (!raw.empty()) {
        stream.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    if (!stream) {
        throw std::runtime_error("safetensors: failed reading tensor '" + std::string(tensor_name) +
                                 "' from '" + header.path.string() + "'");
    }

    std::vector<float> out(static_cast<std::size_t>(nelem));
    if (entry.dtype == SafetensorsDType::F32) {
        if (!out.empty()) { std::memcpy(out.data(), raw.data(), raw.size()); }
    } else if (entry.dtype == SafetensorsDType::BF16) {
        const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
        for (std::uint64_t i = 0; i < nelem; ++i) { out[static_cast<std::size_t>(i)] = bf16_bits_to_f32(src[i]); }
    } else {
        const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
        for (std::uint64_t i = 0; i < nelem; ++i) { out[static_cast<std::size_t>(i)] = f16_bits_to_f32(src[i]); }
    }
    return out;
}

std::string file_sha256_hex(const std::filesystem::path& path) {
    std::error_code ec;
    const std::uint64_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("safetensors: cannot stat '" + path.string() + "': " + ec.message());
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("safetensors: cannot open '" + path.string() + "'"); }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in) { throw std::runtime_error("safetensors: failed reading '" + path.string() + "'"); }
    }
    return frontend::sha256_hex(frontend::sha256(bytes));
}

} // namespace infernix::models::common::loop
