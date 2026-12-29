#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "bench_common.cuh"

extern "C" int mmh3_attention_bf16(const __nv_bfloat16 *query, const __nv_bfloat16 *key,
                                   const __nv_bfloat16 *value, __nv_bfloat16 *output, int tokens,
                                   int heads, int64_t query_stride, int64_t key_stride,
                                   int64_t value_stride, int64_t output_stride, float scale,
                                   cudaStream_t stream);
extern "C" int mmh3_int8_gemm_config_count();
extern "C" bool mmh3_int8_gemm_config_covers(int config, int n, int k);
extern "C" int mmh3_int8_gemm_group_heights(int *heights, int capacity);
extern "C" int mmh3_int8_gemm_bf16(int config, int group_m, const int8_t *activations,
                                   const int8_t *weights, const float *activation_scales,
                                   const float *weight_scales, __nv_bfloat16 *output, int m, int n,
                                   int k, cudaStream_t stream);

namespace {

enum GemmKind : int {
    GEMM_KIND_BF16 = 0,
    GEMM_KIND_FP8_E4M3 = 1,
    GEMM_KIND_INT8 = 2,
    GEMM_KIND_NVFP4 = 3,
};

constexpr size_t WORKSPACE_BYTES = 64ull << 20;
constexpr int REQUESTED_ALGORITHMS = 8;
constexpr int WARMUP_RUNS = 2;

struct LtObjects {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_d = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    ~LtObjects() {
        if (preference != nullptr) {
            cublasLtMatmulPreferenceDestroy(preference);
        }
        if (layout_d != nullptr) {
            cublasLtMatrixLayoutDestroy(layout_d);
        }
        if (layout_b != nullptr) {
            cublasLtMatrixLayoutDestroy(layout_b);
        }
        if (layout_a != nullptr) {
            cublasLtMatrixLayoutDestroy(layout_a);
        }
        if (operation != nullptr) {
            cublasLtMatmulDescDestroy(operation);
        }
        if (handle != nullptr) {
            cublasLtDestroy(handle);
        }
    }
};

int lt_failure(cublasStatus_t status, const char *what, char *message, size_t message_size) {
    char text[256];
    std::snprintf(text, sizeof(text), "%s: %s", what, cublasLtGetStatusString(status));
    write_message(message, message_size, text);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) {
        return -1;
    }
    return 1000 + static_cast<int>(status);
}

bool valid_gemm(int64_t m, int64_t n, int64_t k, int iterations) {
    return m > 0 && m <= INT_MAX && n > 0 && n <= INT_MAX && k > 0 && k <= INT_MAX &&
           iterations > 0;
}

size_t round_up(size_t value, size_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

} // namespace

// Times y[m, n] = x[m, k] * w[n, k]^T through cuBLASLt and reports the fastest heuristic algorithm.
extern "C" int mmh3_bench_cublaslt_gemm(int kind, int64_t m, int64_t n, int64_t k, int iterations,
                                        float *best_milliseconds, int *algorithm_count,
                                        char *message, size_t message_size) {
    if (!valid_gemm(m, n, k, iterations)) {
        return cuda_failure(cudaErrorInvalidValue, "GEMM dimensions or iterations", message,
                            message_size);
    }
    *best_milliseconds = 0.0f;
    *algorithm_count = 0;

    cudaDataType_t input_type;
    cudaDataType_t output_type = CUDA_R_16BF;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    cudaDataType_t scale_type = CUDA_R_32F;
    size_t output_element_bytes = 2;
    switch (kind) {
    case GEMM_KIND_BF16:
        input_type = CUDA_R_16BF;
        break;
    case GEMM_KIND_FP8_E4M3:
        input_type = CUDA_R_8F_E4M3;
        break;
    case GEMM_KIND_INT8:
        input_type = CUDA_R_8I;
        output_type = CUDA_R_32I;
        compute_type = CUBLAS_COMPUTE_32I;
        scale_type = CUDA_R_32I;
        output_element_bytes = 4;
        break;
    case GEMM_KIND_NVFP4:
        if (k % 16 != 0) {
            return cuda_failure(cudaErrorInvalidValue, "NVFP4 scale blocks", message, message_size);
        }
        input_type = CUDA_R_4F_E2M1;
        break;
    default:
        write_message(message, message_size, "unknown GEMM kind");
        return -1;
    }

    size_t weight_bytes;
    size_t activation_bytes;
    if (kind == GEMM_KIND_NVFP4) {
        weight_bytes = static_cast<size_t>(n) * k / 2;
        activation_bytes = static_cast<size_t>(m) * k / 2;
    } else {
        size_t input_element_bytes = kind == GEMM_KIND_BF16 ? 2 : 1;
        weight_bytes = static_cast<size_t>(n) * k * input_element_bytes;
        activation_bytes = static_cast<size_t>(m) * k * input_element_bytes;
    }
    size_t output_bytes = static_cast<size_t>(m) * n * output_element_bytes;

    DeviceMemory weight, activation, output, workspace, weight_scales, activation_scales;
    cudaError_t cuda_status;
    if ((cuda_status = cudaMalloc(&weight.pointer, weight_bytes)) != cudaSuccess ||
        (cuda_status = cudaMalloc(&activation.pointer, activation_bytes)) != cudaSuccess ||
        (cuda_status = cudaMalloc(&output.pointer, output_bytes)) != cudaSuccess ||
        (cuda_status = cudaMalloc(&workspace.pointer, WORKSPACE_BYTES)) != cudaSuccess) {
        return cuda_failure(cuda_status, "cudaMalloc", message, message_size);
    }
    if ((cuda_status = fill_pattern(weight.pointer, weight_bytes, 1)) != cudaSuccess ||
        (cuda_status = fill_pattern(activation.pointer, activation_bytes, 2)) != cudaSuccess) {
        return cuda_failure(cuda_status, "fill", message, message_size);
    }

    LtObjects lt;
    cublasStatus_t status;
    if ((status = cublasLtCreate(&lt.handle)) != CUBLAS_STATUS_SUCCESS) {
        return lt_failure(status, "cublasLtCreate", message, message_size);
    }
    if ((status = cublasLtMatmulDescCreate(&lt.operation, compute_type, scale_type)) !=
        CUBLAS_STATUS_SUCCESS) {
        return lt_failure(status, "cublasLtMatmulDescCreate", message, message_size);
    }
    cublasOperation_t transpose = CUBLAS_OP_T;
    cublasOperation_t no_transpose = CUBLAS_OP_N;
    auto set = [&](cublasLtMatmulDescAttributes_t attr, const auto &value) {
        return cublasLtMatmulDescSetAttribute(lt.operation, attr, &value, sizeof(value));
    };
    if ((status = set(CUBLASLT_MATMUL_DESC_TRANSA, transpose)) != CUBLAS_STATUS_SUCCESS ||
        (status = set(CUBLASLT_MATMUL_DESC_TRANSB, no_transpose)) != CUBLAS_STATUS_SUCCESS) {
        return lt_failure(status, "matmul transpose", message, message_size);
    }

    if (kind == GEMM_KIND_NVFP4) {
        // NOTE: block scales use cuBLASLt's swizzled layout, which needs 128-row by 4-column
        // padding. Their values do not affect timing, so the buffers are only sized and filled.
        size_t weight_scale_bytes = round_up(n, 128) * round_up(k / 16, 4);
        size_t activation_scale_bytes = round_up(m, 128) * round_up(k / 16, 4);
        if ((cuda_status = cudaMalloc(&weight_scales.pointer, weight_scale_bytes)) != cudaSuccess ||
            (cuda_status = cudaMalloc(&activation_scales.pointer, activation_scale_bytes)) !=
                cudaSuccess) {
            return cuda_failure(cuda_status, "cudaMalloc scales", message, message_size);
        }
        if ((cuda_status = cudaMemset(weight_scales.pointer, 0x38, weight_scale_bytes)) !=
                cudaSuccess ||
            (cuda_status = cudaMemset(activation_scales.pointer, 0x38, activation_scale_bytes)) !=
                cudaSuccess) {
            return cuda_failure(cuda_status, "cudaMemset scales", message, message_size);
        }
        cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        if ((status = set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, scale_mode)) !=
                CUBLAS_STATUS_SUCCESS ||
            (status = set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, scale_mode)) !=
                CUBLAS_STATUS_SUCCESS ||
            (status = set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, weight_scales.pointer)) !=
                CUBLAS_STATUS_SUCCESS ||
            (status = set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, activation_scales.pointer)) !=
                CUBLAS_STATUS_SUCCESS) {
            return lt_failure(status, "matmul scale", message, message_size);
        }
    }

    // Column-major view: D[n, m] = W^T[k, n]^T * X^T[k, m], which is row-major y[m, n].
    if ((status = cublasLtMatrixLayoutCreate(&lt.layout_a, input_type, k, n, k)) !=
            CUBLAS_STATUS_SUCCESS ||
        (status = cublasLtMatrixLayoutCreate(&lt.layout_b, input_type, k, m, k)) !=
            CUBLAS_STATUS_SUCCESS ||
        (status = cublasLtMatrixLayoutCreate(&lt.layout_d, output_type, n, m, n)) !=
            CUBLAS_STATUS_SUCCESS) {
        return lt_failure(status, "cublasLtMatrixLayoutCreate", message, message_size);
    }
    if ((status = cublasLtMatmulPreferenceCreate(&lt.preference)) != CUBLAS_STATUS_SUCCESS) {
        return lt_failure(status, "cublasLtMatmulPreferenceCreate", message, message_size);
    }
    size_t workspace_bytes = WORKSPACE_BYTES;
    status = cublasLtMatmulPreferenceSetAttribute(lt.preference,
                                                  CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &workspace_bytes, sizeof(workspace_bytes));
    if (status != CUBLAS_STATUS_SUCCESS) {
        return lt_failure(status, "matmul workspace", message, message_size);
    }

    cublasLtMatmulHeuristicResult_t results[REQUESTED_ALGORITHMS];
    int returned = 0;
    status = cublasLtMatmulAlgoGetHeuristic(lt.handle, lt.operation, lt.layout_a, lt.layout_b,
                                            lt.layout_d, lt.layout_d, lt.preference,
                                            REQUESTED_ALGORITHMS, results, &returned);
    if (status != CUBLAS_STATUS_SUCCESS || returned == 0) {
        return lt_failure(status == CUBLAS_STATUS_SUCCESS ? CUBLAS_STATUS_NOT_SUPPORTED : status,
                          "no cuBLASLt algorithm for this configuration", message, message_size);
    }

    float alpha_float = 1.0f, beta_float = 0.0f;
    int32_t alpha_int = 1, beta_int = 0;
    const void *alpha =
        kind == GEMM_KIND_INT8 ? static_cast<const void *>(&alpha_int) : &alpha_float;
    const void *beta = kind == GEMM_KIND_INT8 ? static_cast<const void *>(&beta_int) : &beta_float;

    float best = 0.0f;
    int timed = 0;
    for (int index = 0; index < returned; index++) {
        const cublasLtMatmulAlgo_t *algorithm = &results[index].algo;
        auto launch = [&]() {
            return cublasLtMatmul(lt.handle, lt.operation, alpha, weight.pointer, lt.layout_a,
                                  activation.pointer, lt.layout_b, beta, output.pointer,
                                  lt.layout_d, output.pointer, lt.layout_d, algorithm,
                                  workspace.pointer, WORKSPACE_BYTES, nullptr);
        };
        for (int run = 0; run < WARMUP_RUNS; run++) {
            status = launch();
            if (status != CUBLAS_STATUS_SUCCESS) {
                break;
            }
        }
        if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH) {
            cudaGetLastError();
            continue;
        }
        if (status != CUBLAS_STATUS_SUCCESS) {
            return lt_failure(status, "matmul warm-up", message, message_size);
        }
        if ((cuda_status = cudaDeviceSynchronize()) != cudaSuccess) {
            return cuda_failure(cuda_status, "matmul warm-up", message, message_size);
        }
        float elapsed;
        int error =
            measure_cuda(&elapsed, iterations, "cublasLtMatmul", message, message_size, [&]() {
                status = launch();
                return status == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorLaunchFailure;
            });
        if (error) {
            return status == CUBLAS_STATUS_SUCCESS
                       ? error
                       : lt_failure(status, "cublasLtMatmul", message, message_size);
        }
        float average = elapsed / iterations;
        if (timed == 0 || average < best) {
            best = average;
        }
        timed++;
    }
    if (timed == 0) {
        write_message(message, message_size, "every cuBLASLt algorithm failed to run");
        return -1;
    }
    *best_milliseconds = best;
    *algorithm_count = timed;
    return 0;
}

// Times the mmh3 INT8 GEMM kernel over every tile configuration and band height and reports the
// fastest one, as config × band heights + the index of the height.
extern "C" int mmh3_bench_int8_gemm(int64_t m, int64_t n, int64_t k, int iterations,
                                    float *best_milliseconds, int *configs_timed, int *best_config,
                                    char *message, size_t message_size) {
    if (!valid_gemm(m, n, k, iterations)) {
        return cuda_failure(cudaErrorInvalidValue, "GEMM dimensions or iterations", message,
                            message_size);
    }
    *best_milliseconds = 0.0f;
    *configs_timed = 0;
    *best_config = -1;
    const int configs = mmh3_int8_gemm_config_count();
    auto covers = [&](int config) {
        return mmh3_int8_gemm_config_covers(config, static_cast<int>(n), static_cast<int>(k));
    };
    bool supported = false;
    for (int config = 0; config < configs; ++config) {
        supported = supported || covers(config);
    }
    if (!supported) {
        write_message(message, message_size, "no INT8 tiling supports these dimensions");
        return -1;
    }
    DeviceMemory activations, weights, activation_scales, weight_scales, output;
    cudaError_t status;
    if ((status = cudaMalloc(&activations.pointer, m * k)) != cudaSuccess ||
        (status = cudaMalloc(&weights.pointer, n * k)) != cudaSuccess ||
        (status = cudaMalloc(&activation_scales.pointer, m * sizeof(float))) != cudaSuccess ||
        (status = cudaMalloc(&weight_scales.pointer, n * sizeof(float))) != cudaSuccess ||
        (status = cudaMalloc(&output.pointer, m * n * sizeof(__nv_bfloat16))) != cudaSuccess) {
        return cuda_failure(status, "cudaMalloc", message, message_size);
    }
    if ((status = fill_pattern(activations.pointer, m * k, 4)) != cudaSuccess ||
        (status = fill_pattern(weights.pointer, n * k, 5)) != cudaSuccess ||
        (status = fill_pattern(activation_scales.pointer, m * sizeof(float), 6)) != cudaSuccess ||
        (status = fill_pattern(weight_scales.pointer, n * sizeof(float), 7)) != cudaSuccess) {
        return cuda_failure(status, "fill", message, message_size);
    }

    int heights[8];
    const int height_count = mmh3_int8_gemm_group_heights(heights, 8);
    if (height_count < 1 || height_count > 8) {
        return cuda_failure(cudaErrorInvalidValue, "INT8 group heights", message, message_size);
    }
    auto run = [&](int tiling) {
        return mmh3_int8_gemm_bf16(tiling / height_count, heights[tiling % height_count],
                                   static_cast<const int8_t *>(activations.pointer),
                                   static_cast<const int8_t *>(weights.pointer),
                                   static_cast<const float *>(activation_scales.pointer),
                                   static_cast<const float *>(weight_scales.pointer),
                                   static_cast<__nv_bfloat16 *>(output.pointer),
                                   static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                                   nullptr);
    };
    for (int tiling = 0; tiling < configs * height_count; tiling++) {
        if (!covers(tiling / height_count)) {
            continue;
        }
        auto launch = [&]() { return static_cast<cudaError_t>(run(tiling)); };
        for (int warmup = 0; warmup < WARMUP_RUNS; warmup++) {
            if ((status = launch()) != cudaSuccess) {
                return cuda_failure(status, "int8 GEMM warm-up", message, message_size);
            }
        }
        if ((status = cudaDeviceSynchronize()) != cudaSuccess) {
            return cuda_failure(status, "int8 GEMM warm-up", message, message_size);
        }
        float elapsed;
        if (int error =
                measure_cuda(&elapsed, iterations, "int8 GEMM", message, message_size, launch)) {
            return error;
        }
        float average = elapsed / iterations;
        if (*configs_timed == 0 || average < *best_milliseconds) {
            *best_milliseconds = average;
            *best_config = tiling;
        }
        (*configs_timed)++;
    }
    return 0;
}

// Times dense attention over a fused [tokens, 3, heads, 128] qkv buffer.
extern "C" int mmh3_bench_attention(int tokens, int heads, int iterations, float *milliseconds,
                                    char *message, size_t message_size) {
    const size_t inner = static_cast<size_t>(heads) * 128;
    if (iterations <= 0 || tokens <= 0 || heads <= 0 ||
        size_t(tokens) > SIZE_MAX / sizeof(__nv_bfloat16) / 3 / inner) {
        return cuda_failure(cudaErrorInvalidValue, "attention dimensions", message, message_size);
    }
    const size_t input_bytes = 3 * inner * tokens * sizeof(__nv_bfloat16);
    DeviceMemory qkv, output;
    cudaError_t status;
    if ((status = cudaMalloc(&qkv.pointer, input_bytes)) != cudaSuccess ||
        (status = cudaMalloc(&output.pointer, tokens * inner * sizeof(__nv_bfloat16))) !=
            cudaSuccess) {
        return cuda_failure(status, "cudaMalloc", message, message_size);
    }
    if ((status = fill_pattern(qkv.pointer, input_bytes, 8)) != cudaSuccess) {
        return cuda_failure(status, "fill", message, message_size);
    }
    const __nv_bfloat16 *base = static_cast<const __nv_bfloat16 *>(qkv.pointer);
    auto run = [&]() {
        return mmh3_attention_bf16(
            base, base + inner, base + 2 * inner, static_cast<__nv_bfloat16 *>(output.pointer),
            tokens, heads, 3 * inner, 3 * inner, 3 * inner, inner, 0.08838834764831845f, nullptr);
    };
    int code = run();
    if (code != 0 || (status = cudaDeviceSynchronize()) != cudaSuccess) {
        return cuda_failure(code != 0 ? static_cast<cudaError_t>(code) : status, "attention",
                            message, message_size);
    }
    float elapsed;
    if (int error = measure_cuda(&elapsed, iterations, "attention", message, message_size,
                                 [&]() { return static_cast<cudaError_t>(run()); })) {
        return error;
    }
    *milliseconds = elapsed / iterations;
    return 0;
}
