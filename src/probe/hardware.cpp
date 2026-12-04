#include "probe/probe.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/link_probe.h"
#include "core/vram_budget.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>

namespace infernix::probe {
namespace {

constexpr std::size_t kPcieProbeBytes       = 64ULL << 20; // 64 MiB pinned + 64 MiB device
constexpr std::uint64_t kPcieProbeMinFree   = 192ULL << 20;
constexpr int kPcieProbeRepetitions         = 5;

struct ScopedPinnedHost {
    void* ptr = nullptr;
    explicit ScopedPinnedHost(std::size_t bytes) { CUDA_CHECK(cudaMallocHost(&ptr, bytes)); }
    ~ScopedPinnedHost() {
        if (ptr != nullptr) { cudaFreeHost(ptr); }
    }
    ScopedPinnedHost(const ScopedPinnedHost&)            = delete;
    ScopedPinnedHost& operator=(const ScopedPinnedHost&) = delete;
};

struct ScopedDeviceBuffer {
    void* ptr = nullptr;
    explicit ScopedDeviceBuffer(std::size_t bytes) { CUDA_CHECK(cudaMalloc(&ptr, bytes)); }
    ~ScopedDeviceBuffer() {
        if (ptr != nullptr) { cudaFree(ptr); }
    }
    ScopedDeviceBuffer(const ScopedDeviceBuffer&)            = delete;
    ScopedDeviceBuffer& operator=(const ScopedDeviceBuffer&) = delete;
};

} // namespace

HardwareProbe probe_hardware(int device, bool measure_pcie) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device < 0 || device >= count) {
        throw std::invalid_argument("invalid --device " + std::to_string(device) +
                                    " (available: 0.." + std::to_string(count - 1) + ")");
    }

    CUDA_CHECK(cudaSetDevice(device));
    // Materialize the CUDA primary context before measuring free VRAM so the reading reflects what
    // infernix-serve sees after its own context initializes.
    CUDA_CHECK(cudaFree(nullptr));

    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));

    HardwareProbe out;
    out.device_index  = device;
    out.gpu_name      = props.name;
    out.compute_major = props.major;
    out.compute_minor = props.minor;
    out.sm_count      = props.multiProcessorCount;

    auto vram_source           = open_vram_budget_source(device);
    VramSnapshot vram_snapshot = vram_source->query();

    if (measure_pcie && vram_snapshot.device_free >= kPcieProbeMinFree) {
        {
            ScopedPinnedHost host_buf(kPcieProbeBytes);
            ScopedDeviceBuffer dev_buf(kPcieProbeBytes);
            out.h2d_bytes_per_second =
                measure_h2d_bytes_per_second(host_buf.ptr, dev_buf.ptr, kPcieProbeBytes,
                                             kPcieProbeRepetitions);
            out.pcie_measured = out.h2d_bytes_per_second > 0.0;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        // Re-query VRAM after releasing the temporary 64 MiB probe buffers.
        vram_snapshot = vram_source->query();
    }

    out.vram_total = vram_snapshot.device_total;
    out.vram_free  = vram_snapshot.device_free;
    out.vram_used  = out.vram_total > out.vram_free ? out.vram_total - out.vram_free : 0;
    out.display    = vram_snapshot.display;

    const HostMemorySnapshot host = host_memory_snapshot();
    out.ram_total                 = host.total_physical;
    out.ram_available             = host.available_physical;
    out.ram_commit                = host.available_commit;
    out.cpu_threads               = std::thread::hardware_concurrency();
    return out;
}

} // namespace infernix::probe
