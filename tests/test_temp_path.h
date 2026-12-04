#pragma once

#include <filesystem>
#include <string>
#include <string_view>

#include <unistd.h>

namespace infernix::test {

// `name` in the system temp directory, prefixed with this process's id: concurrent test processes
// (CTest -j, other build trees and worktrees running the suite) never share a file.
inline std::filesystem::path unique_temp_path(std::string_view name) {
    const long long process = static_cast<long long>(::getpid());
    return std::filesystem::temp_directory_path() /
           ("infernix-" + std::to_string(process) + "-" + std::string(name));
}

} // namespace infernix::test
