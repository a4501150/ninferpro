#include "probe/probe.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/link_probe.h"
#include "core/vram_budget.h"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nvml.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace infernix::probe {
namespace {

constexpr std::size_t kPcieProbeBytes       = 64ULL << 20; // 64 MiB pinned + 64 MiB device
constexpr std::uint64_t kPcieProbeMinFree   = 192ULL << 20;
constexpr int kPcieProbeRepetitions         = 5;

std::string process_comm_name(std::uint32_t pid) {
    std::ifstream in("/proc/" + std::to_string(pid) + "/comm");
    std::string line;
    if (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) { line.pop_back(); }
        if (!line.empty()) { return line; }
    }
    return "unknown";
}

std::string format_proc_vram(std::uint64_t bytes) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    char buf[32];
    if (bytes >= (1ULL << 30)) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / kGiB);
    } else {
        std::snprintf(buf, sizeof(buf), "%.0f MiB", static_cast<double>(bytes) / kMiB);
    }
    return buf;
}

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

constexpr std::uint64_t kHeavyGraphicsVramBytes = 1ULL << 30; // 1 GiB

using NvmlProcessQueryFn = nvmlReturn_t (*)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*);

std::vector<nvmlProcessInfo_t> read_nvml_processes(NvmlProcessQueryFn fn, nvmlDevice_t handle) {
    if (fn == nullptr || handle == nullptr) { return {}; }
    unsigned int count = 0;
    nvmlReturn_t rc    = fn(handle, &count, nullptr);
    if (rc != NVML_ERROR_INSUFFICIENT_SIZE || count == 0) { return {}; }
    unsigned int cap = count + 8;
    std::vector<nvmlProcessInfo_t> raw(cap);
    rc = fn(handle, &cap, raw.data());
    if (rc != NVML_SUCCESS) { return {}; }
    raw.resize(cap);
    return raw;
}

} // namespace

std::vector<ActiveGpuProcess> filter_blocking_compute_processes(
    const std::vector<ActiveGpuProcess>& processes) {
    std::vector<ActiveGpuProcess> out;
    for (const auto& p : processes) {
        // Pure compute (C) processes always block full-card probing; desktop Vulkan/Wayland C+G
        // apps (terminals, browsers, system monitors) are ignored unless they hold >= 1 GiB VRAM.
        if (!p.has_graphics || (p.vram_known && p.used_vram_bytes >= kHeavyGraphicsVramBytes)) {
            out.push_back(p);
        }
    }
    return out;
}

std::vector<ActiveGpuProcess> query_active_compute_processes(int device) {
    char pci_bus_id[32] = {};
    if (cudaDeviceGetPCIBusId(pci_bus_id, static_cast<int>(sizeof(pci_bus_id)), device) !=
        cudaSuccess) {
        return {};
    }

    void* lib = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib == nullptr) { return {}; }
    const auto close_lib = [&]() noexcept {
        if (lib != nullptr) {
            ::dlclose(lib);
            lib = nullptr;
        }
    };

    const auto init = reinterpret_cast<nvmlReturn_t (*)()>(::dlsym(lib, "nvmlInit_v2"));
    const auto shut = reinterpret_cast<nvmlReturn_t (*)()>(::dlsym(lib, "nvmlShutdown"));
    const auto by_pci = reinterpret_cast<nvmlReturn_t (*)(const char*, nvmlDevice_t*)>(
        ::dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2"));
    auto get_compute = reinterpret_cast<NvmlProcessQueryFn>(
        ::dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v3"));
    if (get_compute == nullptr) {
        get_compute = reinterpret_cast<NvmlProcessQueryFn>(
            ::dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
    }
    auto get_graphics = reinterpret_cast<NvmlProcessQueryFn>(
        ::dlsym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v3"));
    if (get_graphics == nullptr) {
        get_graphics = reinterpret_cast<NvmlProcessQueryFn>(
            ::dlsym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v2"));
    }
    if (init == nullptr || shut == nullptr || by_pci == nullptr || get_compute == nullptr ||
        init() != NVML_SUCCESS) {
        close_lib();
        return {};
    }

    std::vector<ActiveGpuProcess> all;
    nvmlDevice_t handle = nullptr;
    if (by_pci(pci_bus_id, &handle) == NVML_SUCCESS && handle != nullptr) {
        std::unordered_set<std::uint32_t> graphics_pids;
        for (const auto& g : read_nvml_processes(get_graphics, handle)) {
            graphics_pids.insert(g.pid);
        }
        const auto self_pid = static_cast<std::uint32_t>(::getpid());
        for (const auto& c : read_nvml_processes(get_compute, handle)) {
            if (c.pid == self_pid) { continue; }
            const bool known =
                c.usedGpuMemory != static_cast<unsigned long long>(NVML_VALUE_NOT_AVAILABLE);
            all.push_back(ActiveGpuProcess{
                .pid             = c.pid,
                .name            = process_comm_name(c.pid),
                .used_vram_bytes = known ? static_cast<std::uint64_t>(c.usedGpuMemory) : 0,
                .vram_known      = known,
                .has_graphics    = graphics_pids.contains(c.pid),
            });
        }
    }

    (void)shut();
    close_lib();
    return filter_blocking_compute_processes(all);
}

std::string format_device_busy_message(int device, const std::vector<ActiveGpuProcess>& processes) {
    std::ostringstream out;
    out << "GPU " << device << " already has active compute workload(s): ";
    for (std::size_t i = 0; i < processes.size(); ++i) {
        if (i != 0) { out << ", "; }
        const auto& p = processes[i];
        out << (p.name.empty() ? "unknown" : p.name) << " (PID " << p.pid << ", ";
        if (p.vram_known) {
            out << format_proc_vram(p.used_vram_bytes) << " VRAM";
        } else {
            out << "VRAM unknown";
        }
        out << ")";
    }
    out << ". Unload running model(s) first (e.g. 'infernix-monitor unload') for an accurate "
           "full-card probe, or pass --allow-busy to probe anyway.";
    return out.str();
}

HardwareProbe probe_hardware(int device, bool measure_pcie, bool allow_busy) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0) { throw std::runtime_error("no CUDA devices available"); }
    if (device < 0 || device >= count) {
        throw std::invalid_argument("invalid --device " + std::to_string(device) +
                                    " (available: 0.." + std::to_string(count - 1) + ")");
    }

    if (!allow_busy) {
        auto active = query_active_compute_processes(device);
        if (!active.empty()) {
            std::string msg = format_device_busy_message(device, active);
            throw DeviceBusyError(device, std::move(active), std::move(msg));
        }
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
