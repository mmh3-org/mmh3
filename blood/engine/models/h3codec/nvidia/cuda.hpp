#pragma once
#include "media.hpp"
#include "dynlink_cuda.h"
#include <dlfcn.h>
namespace nv {
struct Driver {
    struct CloseLibrary {
        void operator()(void *handle) const noexcept { dlclose(handle); }
    };
    std::unique_ptr<void, CloseLibrary> lib{dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)};
    template <class T> T *symbol(const char *name) {
        require(bool(lib), "Cannot load libcuda.so.1");
        auto p = reinterpret_cast<T *>(dlsym(lib.get(), name));
        require(p, std::string("Missing CUDA function ") + name);
        return p;
    }
    tcuCtxPopCurrent_v2 *pop = symbol<tcuCtxPopCurrent_v2>("cuCtxPopCurrent_v2");
    tcuDevicePrimaryCtxRelease *release =
        symbol<tcuDevicePrimaryCtxRelease>("cuDevicePrimaryCtxRelease_v2");
    CUdevice device{};
    bool owned = false;
    Driver() {
        CUcontext ctx = nullptr;
        require(symbol<tcuInit>("cuInit")(0) == CUDA_SUCCESS &&
                    symbol<tcuCtxGetCurrent>("cuCtxGetCurrent")(&ctx) == CUDA_SUCCESS,
                "CUDA initialisation failed");
        if (ctx)
            return;
        auto push = symbol<tcuCtxPushCurrent_v2>("cuCtxPushCurrent_v2");
        require(symbol<tcuDeviceGet>("cuDeviceGet")(&device, 0) == CUDA_SUCCESS &&
                    symbol<tcuDevicePrimaryCtxRetain>("cuDevicePrimaryCtxRetain")(&ctx, device) ==
                        CUDA_SUCCESS,
                "Cannot retain CUDA context");
        if (push(ctx) != CUDA_SUCCESS) {
            release(device);
            throw std::runtime_error("Cannot activate CUDA context");
        }
        owned = true;
    }
    ~Driver() {
        if (owned) {
            CUcontext ctx;
            pop(&ctx);
            release(device);
        }
    }
};
} // namespace nv
