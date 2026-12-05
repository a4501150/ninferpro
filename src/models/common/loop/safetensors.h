#pragma once

// Bounds-checked safetensors header probe and FP32 tensor reader (F32, BF16, F16).

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace infernix::models::common::loop {

enum class SafetensorsDType : std::uint8_t { F32, BF16, F16, Other };

struct SafetensorsEntry {
    SafetensorsDType dtype     = SafetensorsDType::Other;
    std::string dtype_name;
    std::vector<std::int64_t> shape;
    std::uint64_t data_offset  = 0; // relative to data_base
    std::uint64_t nbytes       = 0;

    [[nodiscard]] std::uint64_t numel() const noexcept;
};

struct SafetensorsHeader {
    std::filesystem::path path;
    std::uint64_t data_base = 0;
    std::uint64_t file_size = 0;
    std::map<std::string, std::string> metadata;
    std::map<std::string, SafetensorsEntry> tensors;
};

/// Parse only the safetensors JSON header and validate all tensor byte ranges against file_size.
[[nodiscard]] SafetensorsHeader probe_safetensors(const std::filesystem::path& path);

/// Read one tensor from an open stream into FP32 (supports F32, BF16, F16).
[[nodiscard]] std::vector<float> read_safetensors_f32(std::ifstream& stream,
                                                      const SafetensorsHeader& header,
                                                      const SafetensorsEntry& entry,
                                                      std::string_view tensor_name);

/// Compute the lowercase hex SHA-256 digest of a file.
[[nodiscard]] std::string file_sha256_hex(const std::filesystem::path& path);

} // namespace infernix::models::common::loop
