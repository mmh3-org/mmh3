#include "launch.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {
int status(cudaError_t err, const char *where) {
    if (err == cudaSuccess)
        return 0;
    std::fprintf(stderr, "%s failed (%s)\n", where, cudaGetErrorString(err));
    return -1;
}

struct Context {
    int gpu;
    bool int8_fp8 = false;

    // Blood tasks can resume on another host thread.
    bool bind() const { return status(cudaSetDevice(gpu), "cudaSetDevice") == 0; }

    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    uint64_t submitted = 0, allocations = 0, live = 0, peak = 0;

    ~Context() {
        if (!bind())
            return;
        if (stream)
            cudaStreamSynchronize(stream);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

struct Buffer {
    Context *ctx;
    size_t bytes;
    void *device = nullptr;
    void *staging = nullptr;

    ~Buffer() {
        std::free(staging);
        if (device && ctx->bind()) {
            cudaFreeAsync(device, ctx->stream);
            ctx->live -= bytes;
        }
    }

    // Blood's pread tasks finish before the first use. The copy and all consuming
    // kernels share a stream, so neither can outlive their respective storage.
    cudaError_t prepare() {
        if (!staging)
            return cudaSuccess;
        auto err = cudaMemcpyAsync(device, staging, bytes, cudaMemcpyHostToDevice, ctx->stream);
        if (err != cudaSuccess)
            return err;
        err = cudaLaunchHostFunc(ctx->stream, [](void *p) { std::free(p); }, staging);
        if (err == cudaSuccess)
            staging = nullptr;
        else
            cudaStreamSynchronize(ctx->stream);
        return err;
    }
};

bool fits(const Buffer *b, uint64_t rows, uint64_t cols, uint64_t size) {
    return rows && cols && rows <= b->bytes / size / cols;
}
} // namespace

extern "C" {
uint32_t mmh3_gpu_backend() { return 2; }

void mmh3_gpu_set_nocache(int) {}

uint32_t mmh3_gpu_count() {
    int count = 0;
    return status(cudaGetDeviceCount(&count), "cudaGetDeviceCount") ? 0 : count;
}

int mmh3_gpu_name(uint32_t gpu, char *name, size_t capacity) {
    cudaDeviceProp prop{};
    if (!name || !capacity || gpu > INT_MAX ||
        status(cudaGetDeviceProperties(&prop, gpu), "device properties"))
        return -1;
    int n = std::snprintf(name, capacity, "%s", prop.name);
    return n >= 0 && size_t(n) < capacity ? n : -1;
}

Context *mmh3_gpu_create_on(uint32_t gpu, const char *, const char *) {
    int pools = 0;
    if (gpu > INT_MAX || status(cudaSetDevice(gpu), "cudaSetDevice") ||
        status(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, gpu),
               "memory pools"))
        return nullptr;
    if (!pools) {
        std::fprintf(stderr, "CUDA stream-ordered memory allocation is required\n");
        return nullptr;
    }
    auto *ctx = new (std::nothrow) Context{static_cast<int>(gpu)};
    if (!ctx)
        return nullptr;
    if (status(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking), "create stream") ||
        cublasCreate(&ctx->blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(ctx->blas, ctx->stream) != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    ctx->int8_fp8 = supports_int8_fp8(ctx->gpu);
    return ctx;
}

int mmh3_gpu_int8_fp8(Context *ctx) { return ctx && ctx->int8_fp8; }

void mmh3_gpu_destroy(Context *ctx) { delete ctx; }
bool mmh3_gpu_supports_tensor_ops(Context *ctx) { return ctx && ctx->blas; }

// CUDA enqueues each operation on the stream at dispatch.
int mmh3_gpu_submit(Context *ctx) { return ctx ? 0 : -1; }

int mmh3_gpu_synchronize(Context *ctx) {
    return ctx && ctx->bind() ? status(cudaStreamSynchronize(ctx->stream), "synchronise") : -1;
}

int mmh3_gpu_memory_info_on(uint32_t gpu, uint64_t *counts) {
    size_t available, total;
    if (!counts || gpu > INT_MAX || status(cudaSetDevice(gpu), "cudaSetDevice") ||
        status(cudaMemGetInfo(&available, &total), "device memory"))
        return -1;
    counts[0] = total;
    counts[1] = total - available;
    return 0;
}

void mmh3_gpu_pool_limits(Context *, uint64_t *counts) { counts[0] = counts[1] = 0; }

void mmh3_gpu_stats(Context *ctx, uint64_t *counts) {
    counts[0] = ctx->submitted;
    counts[1] = ctx->allocations;
    counts[2] = 0;
    counts[3] = ctx->peak;
}

Buffer *mmh3_gpu_alloc(Context *ctx, size_t bytes, const void *data, uint64_t) {
    if (!ctx || !bytes || !ctx->bind())
        return nullptr;
    auto *b = new (std::nothrow) Buffer{ctx, bytes};
    if (!b)
        return nullptr;
    if (status(cudaMallocAsync(&b->device, bytes, ctx->stream), "device allocation")) {
        delete b;
        return nullptr;
    }
    ++ctx->allocations;
    ctx->live += bytes;
    ctx->peak = std::max(ctx->peak, ctx->live);
    if (data) {
        b->staging = std::malloc(bytes);
        if (!b->staging) {
            delete b;
            return nullptr;
        }
        std::memcpy(b->staging, data, bytes);
    }
    return b;
}

Buffer *mmh3_gpu_scratch(Context *ctx, size_t bytes, bool, uint64_t limit) {
    return mmh3_gpu_alloc(ctx, bytes, nullptr, limit);
}

void *mmh3_gpu_storage(Buffer *b, size_t bytes) {
    if (!b || b->bytes != bytes || b->staging)
        return nullptr;
    b->staging = std::malloc(bytes);
    return b->staging;
}

void mmh3_gpu_mark_weight(Buffer *) {}

void mmh3_gpu_free(Context *, Buffer *b) { delete b; }

int mmh3_gpu_write(Buffer *b, const void *data, size_t bytes) {
    if (!data)
        return -1;
    void *dest = mmh3_gpu_storage(b, bytes);
    if (!dest)
        return -1;
    std::memcpy(dest, data, bytes);
    return 0;
}

int mmh3_gpu_read(Buffer *b, void *output, size_t bytes) {
    if (!b || !output || bytes > b->bytes || !b->ctx->bind() || status(b->prepare(), "upload"))
        return -1;
    auto stream = b->ctx->stream;
    if (status(cudaMemcpyAsync(output, b->device, bytes, cudaMemcpyDeviceToHost, stream), "read"))
        return -1;
    return status(cudaStreamSynchronize(stream), "read completion");
}

int mmh3_gpu_dispatch(Context *ctx, const char *name, Buffer *const *buffers, size_t n,
                      const uint32_t *p, size_t bytes, uint64_t count, uint64_t group,
                      bool groups) {
    void *b[32];
    if (!ctx || !name || !buffers || !n || n > 32 || !p || bytes % sizeof(*p) || !count || !group ||
        group > 1024 || !ctx->bind())
        return -1;
    const auto words = bytes / sizeof(*p);
    for (size_t i = 0; i < n; ++i) {
        if (!buffers[i] || buffers[i]->ctx != ctx || status(buffers[i]->prepare(), "upload"))
            return -1;
        b[i] = buffers[i]->device;
    }
    ++ctx->submitted;
    if (std::strncmp(name, "mpp_", 4) == 0) {
        const bool quantized = !std::strcmp(name, "mpp_attention_int8_fp8_128");
        const bool sparse = !std::strcmp(name, "mpp_sol_bf16_128") ||
                            !std::strcmp(name, "mpp_vsa_bf16_128") ||
                            !std::strcmp(name, "mpp_sol_int8_fp8_128") ||
                            !std::strcmp(name, "mpp_vsa_int8_fp8_128");
        if (sparse || quantized || !std::strcmp(name, "mpp_qk_norm_rope_bf16") ||
            !std::strcmp(name, "mpp_attention_bf16_128")) {
            size_t sizes[32];
            for (size_t i = 0; i < n; ++i)
                sizes[i] = buffers[i]->bytes;
            if (sparse)
                return status(launch_sparse(ctx->int8_fp8, name, b, sizes, n, p, words, count,
                                            group, groups, ctx->stream),
                              name);
            if (quantized)
                return status(launch_int8_fp8(ctx->int8_fp8, b, sizes, n, p, words, count, group,
                                              groups, ctx->stream),
                              name);
            return status(
                launch_bf16(name, b, sizes, n, p, words, count, group, groups, ctx->stream), name);
        }
        if (std::strstr(name, "attention"))
            return status(launch_attention(name, b, n, p, words, count, group, groups, ctx->stream),
                          name);
        auto *launch =
            std::strcmp(name, "mpp_video_convolution") == 0 ? launch_convolution : launch_gemm;
        return status(launch(name, b, n, p, words, count, group, groups, ctx->stream, ctx->blas),
                      name);
    }
    return status(launch_ops(name, b, n, p, words, count, group, groups, ctx->stream), name);
}

int mmh3_gpu_matmul(Context *ctx, Buffer *x, Buffer *w, Buffer *y, uint64_t m, uint64_t n,
                    uint64_t k, uint64_t stride, uint64_t offset, bool half_inputs) {
    if (!ctx || !x || !w || !y || x->ctx != ctx || w->ctx != ctx || y->ctx != ctx || m > INT_MAX ||
        n > INT_MAX || k > INT_MAX || stride > INT_MAX || stride < n ||
        !fits(x, m, k, half_inputs ? 2 : 4) || !fits(w, n, k, half_inputs ? 2 : 4) ||
        offset > y->bytes / 4 || (m - 1) * stride + n > y->bytes / 4 - offset)
        return -1;
    if (!ctx->bind() || status(x->prepare(), "upload") || status(w->prepare(), "upload") ||
        status(y->prepare(), "upload"))
        return -1;
    const float one = 1, zero = 0;
    auto type = half_inputs ? CUDA_R_16F : CUDA_R_32F;
    ++ctx->submitted;
    // Row-major X W^T is the column-major W^T X product of the same bytes.
    auto result =
        cublasGemmEx(ctx->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w->device, type, k,
                     x->device, type, k, &zero, static_cast<float *>(y->device) + offset,
                     CUDA_R_32F, stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return result == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}
} // extern "C"
