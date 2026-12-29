#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {
constexpr unsigned Scale = 1, Bias = 2, Add = 4, Adapter = 8, Gate = 16;
constexpr unsigned Threads = 256;

unsigned blocks(size_t elements) {
    return unsigned(std::min<size_t>(65535, (elements + Threads - 1) / Threads));
}

template <class To, class From> __global__ void convert(const From *src, To *dst, size_t elements) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * blockDim.x)
        dst[i] = To(float(src[i]));
}

template <class X, class W, class T>
__global__ void dot_rows(const X *x, const W *w, T *out, size_t elements, unsigned cols,
                         unsigned depth) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * blockDim.x) {
        const X *a = x + (i / cols) * depth;
        const W *b = w + (i % cols) * depth;
        std::conditional_t<std::is_same_v<T, int>, unsigned, T> sum = 0;
        for (unsigned k = 0; k < depth; ++k)
            sum += T(a[k]) * T(b[k]);
        out[i] = sum;
    }
}

struct Finish {
    float *out;
    const float *rows, *scales, *bias, *mid;
    const __half *up;
    unsigned cols, rank, flags;
    bool halves;

    template <class T> __device__ float value(const T *raw, size_t row, unsigned col) const {
        float v = float(raw[col]) * rows[row];
        if (flags & Scale)
            v *= scales[col];
        if (flags & Bias)
            v += bias[col];
        if constexpr (std::is_same_v<T, float>) {
            if (flags & Add)
                v += out[row * cols + col];
        }
        if (flags & Adapter) {
            const float *a = mid + row * rank;
            const __half *b = up + size_t(col) * rank;
            if constexpr (std::is_same_v<T, float>) {
                // Metal stages the FP16 path's adapter in BF16 before adding it.
                float delta = 0;
                for (unsigned k = 0; k < rank; ++k)
                    delta = fmaf(a[k], __half2float(b[k]), delta);
                v += __bfloat162float(__float2bfloat16_rn(delta));
            } else {
                for (unsigned k = 0; k < rank; ++k)
                    v = fmaf(a[k], __half2float(b[k]), v);
            }
        }
        if constexpr (!std::is_same_v<T, float>) {
            if (flags & Add)
                v += out[row * cols + col];
        }
        return v;
    }
};

template <class T>
__global__ void finish_rows(Finish f, const T *raw, unsigned first, unsigned height) {
    const unsigned width = (f.flags & Gate) ? f.cols / 2 : f.cols;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(height) * width;
         i += gridDim.x * blockDim.x) {
        unsigned r = unsigned(i) / width, c = unsigned(i) % width;
        size_t row = first + r;
        const T *line = raw + size_t(r) * f.cols;
        if (f.flags & Gate) {
            unsigned gate = f.halves ? c : (c / 16) * 32 + c % 16;
            unsigned up = gate + (f.halves ? width : 16);
            float g = f.value(line, row, gate);
            f.out[row * width + c] = g / (1.f + expf(-g)) * f.value(line, row, up);
        } else {
            f.out[row * width + c] = f.value(line, row, c);
        }
    }
}

template <class X, class T>
cudaError_t product(cublasHandle_t blas, cudaStream_t stream, const X *x, const X *w, T *out, int m,
                    int n, int k) {
    constexpr bool integer = std::is_same_v<X, int8_t>;
    constexpr auto type = integer ? CUDA_R_8I : std::is_same_v<X, float> ? CUDA_R_32F : CUDA_R_16F;
    // Column-major cuBLAS sees C^T = W X^T. INT8 requires aligned rows.
    if (!integer || (k % 4 == 0 && ((uintptr_t(x) | uintptr_t(w)) & 3) == 0)) {
        const T one = 1, zero = 0;
        auto status =
            cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, type, k, x, type, k,
                         &zero, out, integer ? CUDA_R_32I : CUDA_R_32F, n,
                         integer ? CUBLAS_COMPUTE_32I : CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (status == CUBLAS_STATUS_SUCCESS)
            return cudaSuccess;
        if (status == CUBLAS_STATUS_ALLOC_FAILED)
            return cudaErrorMemoryAllocation;
        if (status == CUBLAS_STATUS_INVALID_VALUE)
            return cudaErrorInvalidValue;
        if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH)
            return cudaErrorLaunchFailure;
    }
    size_t len = size_t(m) * n;
    dot_rows<<<blocks(len), Threads, 0, stream>>>(x, w, out, len, n, k);
    return cudaGetLastError();
}

template <class X, class T>
cudaError_t packed(cublasHandle_t blas, cudaStream_t stream, const X *x, const X *w, unsigned m,
                   unsigned k, Finish f) {
    // A gate writes half the columns and an addend must survive until the epilogue.
    // Bound the temporary to 32 MiB or one complete row, whichever is larger.
    unsigned step = std::min(m, std::max(1u, (8u << 20) / f.cols));
    T *raw = nullptr;
    auto err =
        cudaMallocAsync(reinterpret_cast<void **>(&raw), size_t(step) * f.cols * sizeof(T), stream);
    if (err != cudaSuccess)
        return err;
    for (unsigned first = 0; first < m; first += step) {
        unsigned height = std::min(step, m - first);
        err = product(blas, stream, x + size_t(first) * k, w, raw, height, f.cols, k);
        if (err != cudaSuccess)
            break;
        size_t len = size_t(height) * f.cols / ((f.flags & Gate) ? 2 : 1);
        finish_rows<<<blocks(len), Threads, 0, stream>>>(f, raw, first, height);
        err = cudaGetLastError();
        if (err != cudaSuccess)
            break;
    }
    auto released = cudaFreeAsync(raw, stream);
    return err == cudaSuccess ? released : err;
}

template <class To, class From, class Run>
cudaError_t converted(cudaStream_t stream, const From *src, size_t len, Run run) {
    To *w = nullptr;
    auto err = cudaMallocAsync(reinterpret_cast<void **>(&w), len * sizeof(To), stream);
    if (err != cudaSuccess)
        return err;
    convert<<<blocks(len), Threads, 0, stream>>>(src, w, len);
    err = cudaGetLastError();
    if (err == cudaSuccess)
        err = run(w);
    auto released = cudaFreeAsync(w, stream);
    return err == cudaSuccess ? released : err;
}
} // namespace

cudaError_t launch_gemm(const char *name, void *const *b, size_t n, const uint32_t *p, size_t np,
                        uint64_t count, unsigned group, bool groups, cudaStream_t stream,
                        cublasHandle_t blas) {
    if (!name)
        return cudaErrorInvalidValue;
    auto is = [name](const char *s) { return std::strcmp(name, s) == 0; };
    bool halves =
        is("mpp_int8_halves") || is("mpp_int8_halves_inside") || is("mpp_int8_halves_short");
    bool short_rows = is("mpp_int8_short") || is("mpp_int8_halves_short");
    bool narrow = is("mpp_int8_narrow");
    bool integer = narrow || short_rows || halves || is("mpp_int8") || is("mpp_int8_inside");
    bool lora = is("mpp_lora");
    bool mixed = is("mpp_fp16");
    if (!integer && !lora && !mixed && !is("mpp_fp16_weights"))
        return cudaErrorNotSupported;
    if (!blas || !b || !p || !groups ||
        group != (narrow ? 32u
                  : lora ? 128u
                         : 256u) ||
        n != (lora ? 3u : 8u) || np != (lora ? 3u : 6u) || !b[0] || !b[1] || !b[2])
        return cudaErrorInvalidValue;
    uint64_t m = p[0], cols = p[1], k = p[2];
    unsigned flags = lora ? 0 : p[3], rank = lora ? 0 : p[4];
    bool gated = flags & Gate;
    if (narrow && (m < 64 || cols < 32 || cols > 128 || k % 256 || gated))
        return cudaErrorInvalidValue;
    unsigned tm = lora || narrow ? 64 : 128;
    unsigned tn = narrow ? 32 : short_rows ? 256 : integer ? 128 : 64;
    if (!m || !cols || !k || m * k > INT_MAX || cols * k > INT_MAX ||
        m * (gated ? cols / 2 : cols) > INT_MAX ||
        count != ((m + tm - 1) / tm) * ((cols + tn - 1) / tn))
        return cudaErrorInvalidValue;
    auto out = static_cast<float *>(b[2]);
    auto half_w = static_cast<const __half *>(b[1]);
    if (lora)
        return converted<float>(stream, half_w, cols * k, [&](const float *w) {
            return product(blas, stream, static_cast<const float *>(b[0]), w, out, m, cols, k);
        });

    if ((flags & ~31u) || !b[3] || ((flags & Scale) && !b[4]) || ((flags & Bias) && !b[5]) ||
        (bool(flags & Adapter) != bool(rank)) || (rank && (!b[6] || !b[7])) || m * rank > INT_MAX ||
        cols * rank > INT_MAX || (halves && !gated) ||
        (gated && (!integer || cols % 32 || (flags & Add))))
        return cudaErrorInvalidValue;
    Finish f{out,
             static_cast<const float *>(b[3]),
             static_cast<const float *>(b[4]),
             static_cast<const float *>(b[5]),
             static_cast<const float *>(b[6]),
             static_cast<const __half *>(b[7]),
             unsigned(cols),
             rank,
             flags,
             halves};
    auto bytes = static_cast<const int8_t *>(b[1]);
    if (integer)
        return packed<int8_t, int>(blas, stream, static_cast<const int8_t *>(b[0]), bytes, m, k, f);
    auto run = [&](const __half *w) {
        return packed<__half, float>(blas, stream, static_cast<const __half *>(b[0]), w, m, k, f);
    };
    return mixed ? converted<__half>(stream, bytes, cols * k, run) : run(half_w);
}
