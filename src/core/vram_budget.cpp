#include "core/vram_budget.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace infernix {
namespace {

std::mutex& fake_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::function<VramSnapshot()>& fake_source() {
    static std::function<VramSnapshot()> fake;
    return fake;
}

// NVML through the driver's library, loaded at runtime so its absence never stops startup.
class Nvml {
public:
    explicit Nvml(const cudaDeviceProp& props) {
        library_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (library_ == nullptr) { return; }
        const auto symbol = [&](const char* name) { return ::dlsym(library_, name); };
        init_             = reinterpret_cast<int (*)()>(symbol("nvmlInit_v2"));
        shutdown_         = reinterpret_cast<int (*)()>(symbol("nvmlShutdown"));
        by_pci_           = reinterpret_cast<int (*)(const char*, void**)>(symbol("nvmlDeviceGetHandleByPciBusId_v2"));
        display_          = reinterpret_cast<int (*)(void*, int*)>(symbol("nvmlDeviceGetDisplayActive"));
        if (init_ == nullptr || shutdown_ == nullptr || by_pci_ == nullptr || display_ == nullptr ||
            init_() != 0) {
            release();
            return;
        }
        initialized_ = true;
        char bus[32];
        std::snprintf(bus, sizeof(bus), "%08x:%02x:%02x.0", props.pciDomainID, props.pciBusID, props.pciDeviceID);
        if (by_pci_(bus, &device_) != 0) { device_ = nullptr; }
    }

    ~Nvml() { release(); }

    Nvml(const Nvml&)            = delete;
    Nvml& operator=(const Nvml&) = delete;

    // 1 active, 0 inactive, -1 unknown.
    [[nodiscard]] int display_active() const {
        if (device_ == nullptr) { return -1; }
        int active = 0;
        return display_(device_, &active) == 0 ? (active != 0 ? 1 : 0) : -1;
    }

private:
    void release() noexcept {
        if (initialized_) { (void)shutdown_(); }
        initialized_ = false;
        device_      = nullptr;
        if (library_ == nullptr) { return; }
        ::dlclose(library_);
        library_ = nullptr;
    }

    void* library_                      = nullptr;
    int (*init_)()                      = nullptr;
    int (*shutdown_)()                  = nullptr;
    int (*by_pci_)(const char*, void**) = nullptr;
    int (*display_)(void*, int*)        = nullptr;
    void* device_                       = nullptr;
    bool initialized_                   = false;
};

class DeviceSource final : public VramBudgetSource {
public:
    explicit DeviceSource(int device) {
        if (cudaGetDeviceProperties(&props_, device) != cudaSuccess) {
            throw std::runtime_error("VRAM budget: cannot read the device's properties");
        }
        nvml_ = std::make_unique<Nvml>(props_);
    }

    VramSnapshot query() override {
        const std::lock_guard<std::mutex> lock(mutex_);
        VramSnapshot out;
        std::size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
            throw std::runtime_error("VRAM budget: cudaMemGetInfo failed");
        }
        out.device_free  = free_bytes;
        out.device_total = total_bytes;
        const int active = nvml_->display_active();
        if (active == 1) {
            out.display = DisplayState::Attached;
        } else if (active == 0) {
            out.display = DisplayState::Headless;
        } else {
            out.display = DisplayState::Unknown;
        }
        return out;
    }

private:
    cudaDeviceProp props_{};
    std::unique_ptr<Nvml> nvml_;
    std::mutex mutex_;
};

class FakeSource final : public VramBudgetSource {
public:
    explicit FakeSource(std::function<VramSnapshot()> fake) : fake_(std::move(fake)) {}
    VramSnapshot query() override { return fake_(); }

private:
    std::function<VramSnapshot()> fake_;
};

} // namespace

std::unique_ptr<VramBudgetSource> open_vram_budget_source(int device) {
    {
        const std::lock_guard<std::mutex> lock(fake_mutex());
        if (fake_source()) { return std::make_unique<FakeSource>(fake_source()); }
    }
    return std::make_unique<DeviceSource>(device);
}

namespace testing {
void set_vram_budget_source(std::function<VramSnapshot()> fake) {
    const std::lock_guard<std::mutex> lock(fake_mutex());
    fake_source() = std::move(fake);
}
} // namespace testing

} // namespace infernix
