#ifndef _WIN32
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#endif

#include "artifact/binder.h"
#include "artifact/fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <utility>

namespace {

enum class Failure { None, EventCreation, EventRecord };

struct Trace {
    Failure failure                = Failure::None;
    bool injected                  = false;
    bool upload_pending            = false;
    bool released_during_upload    = false;
    std::size_t uploads            = 0;
    std::size_t host_allocations   = 0;
    std::size_t host_releases      = 0;
    std::size_t device_allocations = 0;
    std::size_t device_releases    = 0;
};

Trace trace;

bool active() { return trace.failure != Failure::None; }

} // namespace

// Dynamic interposition affects only this test executable. The production path has no fault hooks.
// On Linux, libcudart.so is shared so exporting these symbols intercepts calls from both shared and
// static infernix_artifact/infernix_core; Windows skips the fault-injection checks.
#ifndef _WIN32
namespace {

template <typename Fn>
Fn load_next_cuda(const char* name) {
    void* sym = dlsym(RTLD_NEXT, name);
    if (sym == nullptr) { std::abort(); }
    return reinterpret_cast<Fn>(sym);
}

} // namespace

extern "C" {
__attribute__((visibility("default"))) cudaError_t CUDARTAPI cudaMalloc(void** pointer,
                                                                        std::size_t bytes) {
    static const auto real_fn = load_next_cuda<cudaError_t (*)(void**, std::size_t)>("cudaMalloc");
    const auto status         = real_fn(pointer, bytes);
    if (active() && status == cudaSuccess) { ++trace.device_allocations; }
    return status;
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI cudaMallocHost(void** pointer,
                                                                            std::size_t bytes) {
    static const auto real_fn =
        load_next_cuda<cudaError_t (*)(void**, std::size_t)>("cudaMallocHost");
    const auto status = real_fn(pointer, bytes);
    if (active() && status == cudaSuccess) { ++trace.host_allocations; }
    return status;
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI cudaFree(void* pointer) {
    static const auto real_fn = load_next_cuda<cudaError_t (*)(void*)>("cudaFree");
    if (active()) { trace.released_during_upload |= trace.upload_pending; }
    const auto status = real_fn(pointer);
    if (active() && status == cudaSuccess) { ++trace.device_releases; }
    return status;
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI cudaFreeHost(void* pointer) {
    static const auto real_fn = load_next_cuda<cudaError_t (*)(void*)>("cudaFreeHost");
    if (active()) { trace.released_during_upload |= trace.upload_pending; }
    const auto status = real_fn(pointer);
    if (active() && status == cudaSuccess) { ++trace.host_releases; }
    return status;
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI
cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    static const auto real_fn =
        load_next_cuda<cudaError_t (*)(cudaEvent_t*, unsigned int)>("cudaEventCreateWithFlags");
    if (trace.failure == Failure::EventCreation && !trace.injected) {
        trace.injected = true;
        *event         = nullptr;
        return cudaErrorMemoryAllocation;
    }
    return real_fn(event, flags);
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t event,
                                                                             cudaStream_t stream) {
    static const auto real_fn =
        load_next_cuda<cudaError_t (*)(cudaEvent_t, cudaStream_t)>("cudaEventRecord");
    if (trace.failure == Failure::EventRecord && !trace.injected) {
        trace.injected = true;
        return cudaErrorInvalidResourceHandle;
    }
    return real_fn(event, stream);
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI
cudaMemcpyAsync(void* destination, const void* source, std::size_t bytes, cudaMemcpyKind kind,
                cudaStream_t stream) {
    static const auto real_fn = load_next_cuda<cudaError_t (*)(
        void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t)>("cudaMemcpyAsync");
    const auto status         = real_fn(destination, source, bytes, kind, stream);
    if (active() && status == cudaSuccess) {
        trace.upload_pending = true;
        ++trace.uploads;
    }
    return status;
}

__attribute__((visibility("default"))) cudaError_t CUDARTAPI
cudaStreamSynchronize(cudaStream_t stream) {
    static const auto real_fn =
        load_next_cuda<cudaError_t (*)(cudaStream_t)>("cudaStreamSynchronize");
    const auto status = real_fn(stream);
    if (active() && status == cudaSuccess) { trace.upload_pending = false; }
    return status;
}
}
#endif // _WIN32

namespace infernix::test {

#ifdef _WIN32
// Without the linker's --wrap rewriting the CUDA calls cannot be intercepted, so the fault
// injection checks are skipped on Windows; the remaining materialization checks still run.
void materialization_cuda_errors(DeviceContext&) {
    std::cout << "SKIP: CUDA fault-injection materialization checks need GNU ld --wrap "
                 "(they run in the Linux build)\n";
}
#else
void materialization_cuda_errors(DeviceContext& device) {
    using namespace artifact;
    using namespace artifact_fixture;
    Fixture fixture;
    fixture.write();
    for (const auto failure : {Failure::EventCreation, Failure::EventRecord}) {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        trace       = {.failure = failure};
        bool caught = false;
        try {
            (void)materialize(reader, std::move(binder).finish(), device);
        } catch (const ArtifactError&) { caught = true; }
        const auto result = std::exchange(trace, {});
        require(result.injected && caught, "CUDA loading error did not propagate as an exception");
        require(result.host_allocations > 0 && result.device_allocations > 0 &&
                    result.host_allocations == result.host_releases &&
                    result.device_allocations == result.device_releases,
                "failed loading leaked pinned or device allocations");
        require(!result.upload_pending && !result.released_during_upload,
                "failed loading released storage before completing submitted transfers");
        if (failure == Failure::EventRecord) {
            require(result.uploads > 0, "event failure did not exercise an in-flight upload");
        }
    }
    Reader reader(fixture.entry);
    Binder binder(reader);
    (void)binder.parameter("matrix", {2, 130});
    auto recovered = materialize(reader, std::move(binder).finish(), device);
    std::array<std::byte, 528> received{};
    CUDA_CHECK(cudaMemcpy(received.data(), recovered.device_parent(reader.find("q5")).data,
                          received.size(), cudaMemcpyDeviceToHost));
    require(std::equal(received.begin(), received.end(), fixture.payload.begin() + 256),
            "successful loading after CUDA failure changed weight bytes");
}
#endif // _WIN32

} // namespace infernix::test
