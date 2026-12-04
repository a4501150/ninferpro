#pragma once

#include "runtime/prefix_cache/prefix_index.h"

#include <cstdint>
#include <stdexcept>

namespace infernix::runtime::prefix_cache {
namespace detail {

inline constexpr std::uint8_t kBacked   = 0;
inline constexpr std::uint8_t kUnbacked = 1;
inline constexpr std::uint8_t kNoList   = 0xff;

[[noreturn]] inline void invariant(const char* message) { throw std::logic_error(message); }

} // namespace detail

using detail::invariant;
using detail::kBacked;
using detail::kNoList;
using detail::kUnbacked;

} // namespace infernix::runtime::prefix_cache
