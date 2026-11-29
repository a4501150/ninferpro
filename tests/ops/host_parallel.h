#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <thread>
#include <vector>

namespace infernix::test {

namespace detail {

inline std::int64_t configured_host_threads() {
    static const std::int64_t count = [] {
        const std::int64_t hw = std::max<std::int64_t>(1, std::thread::hardware_concurrency());
        const char* env       = std::getenv("INFERNIX_TEST_THREADS");
        if (env == nullptr || *env == '\0') { return hw; }
        char* end              = nullptr;
        const long long parsed = std::strtoll(env, &end, 10);
        if (end == env || *end != '\0' || parsed <= 0) { return hw; }
        return std::min<std::int64_t>(hw, static_cast<std::int64_t>(parsed));
    }();
    return count;
}

inline std::int64_t& thread_budget() {
    thread_local std::int64_t budget = 0; // 0: top-level call, use configured_host_threads().
    return budget;
}

} // namespace detail

inline std::int64_t host_thread_count() {
    const std::int64_t budget = detail::thread_budget();
    return budget > 0 ? budget : detail::configured_host_threads();
}

// Calls `body(begin, end)` over contiguous ranges that partition [0, count), on up to `threads`
// host threads (clamped to the active host_thread_count() budget, inline when one suffices), and
// rethrows the first worker exception. Nested calls divide the remaining budget across workers so
// callers never multiply thread counts. Each index must be evaluated independently of the partition
// and write only its own outputs, so the result is identical for every thread count.
template <typename Body>
void parallel_ranges(std::int64_t count, std::int64_t threads, const Body& body) {
    const std::int64_t limit = host_thread_count();
    threads                  = std::min({threads, count, limit});
    if (threads <= 1) {
        if (count > 0) body(std::int64_t{0}, count);
        return;
    }
    const std::int64_t child_budget = std::max<std::int64_t>(1, limit / threads);
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int64_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t, child_budget] {
            detail::thread_budget() = child_budget;
            try {
                body(count * t / threads, count * (t + 1) / threads);
            } catch (...) { errors[static_cast<std::size_t>(t)] = std::current_exception(); }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    for (const std::exception_ptr& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
}

// Rows of fixture or oracle work below this many are cheaper inline than on spawned threads.
inline std::int64_t threads_for_rows(std::int64_t rows, std::int64_t minimum_rows = 256) {
    return rows < minimum_rows ? 1 : host_thread_count();
}

} // namespace infernix::test
