#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

using Kernel = cudaError_t(const char *, void *const *, size_t, const uint32_t *, size_t, uint64_t,
                           unsigned, bool, cudaStream_t);
using Product = cudaError_t(const char *, void *const *, size_t, const uint32_t *, size_t, uint64_t,
                            unsigned, bool, cudaStream_t, cublasHandle_t);

Kernel launch_ops;
Kernel launch_attention;
cudaError_t launch_bf16(const char *, void *const *, const size_t *, size_t, const uint32_t *,
                        size_t, uint64_t, unsigned, bool, cudaStream_t);
cudaError_t launch_sparse(bool, const char *, void *const *, const size_t *, size_t,
                          const uint32_t *, size_t, uint64_t, unsigned, bool, cudaStream_t);
bool supports_int8_fp8(int gpu);
cudaError_t launch_int8_fp8(bool supported, void *const *, const size_t *, size_t, const uint32_t *,
                            size_t, uint64_t, unsigned, bool, cudaStream_t);
Product launch_gemm;
Product launch_convolution;
