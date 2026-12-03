#include "runtime/engine/cpu_offload_spec.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

namespace infernix::runtime {
namespace {

[[nodiscard]] std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t");
    if (first == std::string::npos) { return {}; }
    const auto last = text.find_last_not_of(" \t");
    return text.substr(first, last - first + 1);
}

[[nodiscard]] bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

// Parses one share value: either an integer in [0, 256] (256ths) or a percentage in [0%, 100%]
// with up to one decimal digit (e.g. "40.6%"), rounded to nearest 256th.
[[nodiscard]] std::int32_t parse_share_value(const std::string& raw, const char* what) {
    const std::string value = trim(raw);
    if (value.empty()) {
        throw std::invalid_argument(std::string("--cpu-pcie-share: ") + what + " share must not be empty");
    }
    if (value.back() == '%') {
        const std::string num = value.substr(0, value.size() - 1);
        const std::size_t dot = num.find('.');
        std::uint64_t tenths  = 0;
        if (dot == std::string::npos) {
            if (!all_digits(num) || num.size() > 6) {
                throw std::invalid_argument("--cpu-pcie-share: invalid percent '" + value + "'");
            }
            tenths = std::stoull(num) * 10ULL;
        } else {
            const std::string whole = num.substr(0, dot);
            const std::string frac  = num.substr(dot + 1);
            if (!all_digits(whole) || whole.size() > 6 || !all_digits(frac) || frac.size() != 1) {
                throw std::invalid_argument("--cpu-pcie-share: percent supports at most one decimal place, not '" +
                                            value + "'");
            }
            tenths = std::stoull(whole) * 10ULL + std::stoull(frac);
        }
        if (tenths > 1000ULL) {
            throw std::invalid_argument("--cpu-pcie-share: percent '" + value + "' must be in [0%, 100%]");
        }
        return static_cast<std::int32_t>((tenths * static_cast<std::uint64_t>(kCpuPcieShareScale) + 500ULL) / 1000ULL);
    }
    if (!all_digits(value) || value.size() > 6) {
        throw std::invalid_argument("--cpu-pcie-share: expected 0..256 or 0%..100%, not '" + value + "'");
    }
    const std::uint64_t n = std::stoull(value);
    if (n > static_cast<std::uint64_t>(kCpuPcieShareScale)) {
        throw std::invalid_argument("--cpu-pcie-share: value '" + value + "' must be in [0, 256]");
    }
    return static_cast<std::int32_t>(n);
}

[[nodiscard]] std::int32_t parse_wide_from(const std::string& raw) {
    const std::string value = trim(raw);
    if (!all_digits(value) || value.size() > 6) {
        throw std::invalid_argument("--cpu-pcie-share: wide threshold after '@' must be an integer in [2, 64], not '" +
                                    value + "'");
    }
    const std::uint64_t n = std::stoull(value);
    if (n < static_cast<std::uint64_t>(kMinCpuWideShareFrom) || n > static_cast<std::uint64_t>(kMaxCpuWideShareFrom)) {
        throw std::invalid_argument("--cpu-pcie-share: wide threshold '@" + value + "' must be in [2, 64]");
    }
    return static_cast<std::int32_t>(n);
}

} // namespace

CpuPcieShareSpec parse_cpu_pcie_share_spec(const std::string& text) {
    if (text.empty()) { return CpuPcieShareSpec{.is_auto = true}; }
    const std::string trimmed = trim(text);
    if (trimmed.empty()) {
        throw std::invalid_argument("--cpu-pcie-share must not be blank (use 'auto' for automatic selection)");
    }
    if (trimmed == "auto") { return CpuPcieShareSpec{.is_auto = true}; }

    const std::size_t comma = trimmed.find(',');
    if (comma == std::string::npos) {
        if (trimmed.find('@') != std::string::npos) {
            throw std::invalid_argument(
                "--cpu-pcie-share: '@cols' requires both narrow and wide shares (e.g. 128,104@4)");
        }
        CpuPcieShareSpec spec;
        spec.is_auto      = false;
        spec.narrow_share = parse_share_value(trimmed, "PCIe");
        return spec;
    }

    if (trimmed.find(',', comma + 1) != std::string::npos) {
        throw std::invalid_argument("--cpu-pcie-share: expected at most two shares (narrow,wide[@cols])");
    }
    const std::string first  = trimmed.substr(0, comma);
    const std::string second = trimmed.substr(comma + 1);
    if (first.find('@') != std::string::npos) {
        throw std::invalid_argument("--cpu-pcie-share: '@cols' belongs after the wide share (narrow,wide@cols)");
    }

    CpuPcieShareSpec spec;
    spec.is_auto      = false;
    spec.narrow_share = parse_share_value(first, "narrow");
    const std::size_t at = second.find('@');
    if (at == std::string::npos) {
        spec.wide_share = parse_share_value(second, "wide");
    } else {
        if (second.find('@', at + 1) != std::string::npos) {
            throw std::invalid_argument("--cpu-pcie-share: unexpected second '@'");
        }
        spec.wide_share      = parse_share_value(second.substr(0, at), "wide");
        spec.wide_share_from = parse_wide_from(second.substr(at + 1));
    }
    return spec;
}

} // namespace infernix::runtime
