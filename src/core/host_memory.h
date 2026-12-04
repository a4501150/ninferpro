#pragma once

#include <cstddef>
#include <cstdint>

namespace infernix {

// Physical Host memory the OS can hand out now without paging: MemAvailable less the CMA area,
// whose pages page-locked memory cannot use. Callers that lock large Host blocks check it first,
// since pinned pages cannot be paged out and an oversized lock pushes other processes to swap.
[[nodiscard]] std::uint64_t available_host_memory_bytes();

// One reading of the Host memory a startup ledger plans against.
struct HostMemorySnapshot {
    std::uint64_t total_physical = 0;
    // As available_host_memory_bytes, lowered to what the process's cgroup v2 limit still allows.
    std::uint64_t available_physical = 0;
    // Memory the OS can still commit (MemAvailable plus free swap).
    std::uint64_t available_commit = 0;
    // This process's resident memory (VmRSS).
    std::uint64_t process_private = 0;
};

[[nodiscard]] HostMemorySnapshot host_memory_snapshot();

// Host memory pinned after it is filled. The block is committed pageable memory: prefault() touches
// pages (the OS zeroes a page at its first touch) and pin() then page-locks the whole block and maps
// it for the device in one call (cudaHostRegister, portable and mapped). Threads zero pages while a
// reader fills them, avoiding cudaMallocHost's serial zero+lock cost.
class RegisteredHostBuffer {
public:
    explicit RegisteredHostBuffer(std::size_t bytes);
    ~RegisteredHostBuffer();
    RegisteredHostBuffer(const RegisteredHostBuffer&)            = delete;
    RegisteredHostBuffer& operator=(const RegisteredHostBuffer&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    // Writes one byte of every page of [begin, end) that nothing has written yet, so its first
    // touch (the zeroing) happens here; it must not overlap bytes already filled.
    void prefault(std::size_t begin, std::size_t end) const noexcept;
    // Page-locks and maps the block for the device; once.
    void pin();
    [[nodiscard]] std::byte* device_data() const noexcept { return device_; } // null before pin()

private:
    std::byte* data_   = nullptr;
    std::size_t size_  = 0;
    std::byte* device_ = nullptr;
};

} // namespace infernix
