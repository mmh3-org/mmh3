#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local int current;
int mmh3_cuda_device_count(int *n) { *n = 2; return 0; }
int mmh3_cuda_get_device(int *device) { *device = current; return 0; }
int mmh3_cuda_set_device(int device) { current = device; return 0; }
int mmh3_cuda_malloc(void **p, size_t n) {
    if (n == 999) return 42;
    *p = malloc(n);
    return *p ? 0 : 2;
}
int mmh3_cuda_free_on(int device, void *p) {
    free(p);
    return device < 0;
}
int mmh3_cuda_stream_create(void **p) { return mmh3_cuda_malloc(p, 1); }
int mmh3_cuda_stream_destroy(void *p) { free(p); return 0; }
int mmh3_cuda_stream_synchronize(void *p) { return p == NULL; }
int mmh3_cuda_synchronize(void) { return 0; }
int mmh3_cuda_copy_to_device(void *dst, const void *src, size_t n) {
    memcpy(dst, src, n);
    return 0;
}
int mmh3_cuda_copy_to_host(void *dst, const void *src, size_t n) {
    memcpy(dst, src, n);
    return 0;
}
int mmh3_cuda_copy_device(void *dst, const void *src, size_t n) {
    memcpy(dst, src, n);
    return 0;
}
int mmh3_cuda_fill_f32(float *dst, float value, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = value;
    return 0;
}
int mmh3_bf16_to_f32(const uint16_t *src, uint32_t *dst, size_t n, void *stream) {
    if (!stream) return 1;
    for (size_t i = 0; i < n; ++i) dst[i] = (uint32_t)src[i] << 16;
    return 0;
}
int mmh3_cublaslt_matmul(int kind, const float *x, const float *w, const void *bias,
                         float *y, int64_t m, int64_t n, int64_t k, float alpha,
                         float beta, void *stream) {
    if (kind != 1 || bias || !stream || alpha != 1 || beta != 0) return 43;
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0;
            for (int64_t l = 0; l < k; ++l) sum += x[i*k+l] * w[j*k+l];
            y[i*n+j] = sum;
        }
    return 0;
}

/* These calls only check argument transport, including stack arguments. */
int mmh3_attention_bf16(const void *q, const void *k, const void *v, void *y,
    int t, int h, int64_t a, int64_t b, int64_t c, int64_t d, float scale, void *s) {
    return !(q && k && v && y && t == 2 && h == 1 && a == 128 && b == a && c == a &&
             d == a && scale > 0.088f && scale < 0.089f && s);
}
int mmh3_swiglu(const void *x, void *y, int t, int f, void *s) {
    return !(x && y && t == 2 && f == 128 && s);
}
int mmh3_rotate_quantize(const void *x, int half, void *y, float *scales, int t, int k, void *s) {
    return !(x && !half && y && scales && t == 2 && k == 256 && s);
}
int mmh3_int8_gemm_bf16(int config, int group, const void *x, const void *w,
    const float *xs, const float *ws, void *y, int m, int n, int k, void *s) {
    return !(config == 0 && group == 1 && x && w && xs && ws && y && m == 2 &&
             n == 128 && k == 256 && s);
}
int mmh3_nvfp4_quantize_weights(const void *w, const float *ws, void *values, void *scales,
    float scale, int n, int k, int cols, int interleave, void *s) {
    return !(w && ws && values && scales && scale == 2 && n == 128 && k == 256 &&
             cols == k && !interleave && s);
}
int mmh3_nvfp4_quantize(const void *x, int gate, void *values, void *scales,
    float *scale, unsigned *reference, float margin, unsigned *observed, int exact,
    int m, int k, int cols, void *s) {
    return !(x && !gate && values && scales && scale && reference && margin == 1 &&
             !observed && exact == 1 && m == 2 && k == 256 && cols == k && s);
}
int mmh3_nvfp4_alpha(const float *scale, float weight, float *ab, void *s) {
    return !(scale && weight == 2 && ab && s);
}
int mmh3_cublaslt_nvfp4(const void *w, const void *ws, const void *x, const void *xs,
    const float *ab, void *y, int64_t m, int64_t n, int64_t k, void *s) {
    return !(w && ws && x && xs && ab && y && m == 2 && n == 128 && k == 256 && s);
}
