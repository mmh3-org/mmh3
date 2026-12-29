#include "ops.cu"
#include <array>
#include <cassert>
#include <cstdio>

static Arguments captured;
static const void *function;
static unsigned calls, grid, threads;
static cudaStream_t dispatched;
static cudaError_t result = cudaSuccess;

cudaError_t cudaLaunchKernel(const void *fn, unsigned blocks, unsigned group, void **params,
                             size_t shared, cudaStream_t stream) {
    assert(!shared);
    ++calls;
    function = fn;
    grid = blocks;
    threads = group;
    dispatched = stream;
    captured = *static_cast<Arguments *>(params[0]);
    return result;
}

static void check(const char *name, const void *fn, size_t n, size_t np, bool grouped) {
    alignas(16) unsigned data[11][4]{};
    void *b[11];
    uint p[11];
    for (unsigned i = 0; i < 11; ++i) {
        b[i] = data[i];
        p[i] = 256;
    }
    if (strncmp(name, "attention_", 10) == 0 || !strcmp(name, "rotary"))
        p[3] = 16;
    if (!strcmp(name, "attention_unmasked_128")) {
        p[1] = p[2] = 1;
        p[3] = 128;
        p[4] = 0;
        p[5] = 257 * 32;
    }
    if (!strcmp(name, "rotate_pack_int8"))
        p[1] = 2;
    if (!strcmp(name, "attention_inputs"))
        p[1] = 64;
    const auto stream = &data;
    const unsigned before = calls;
    assert(launch_ops(name, b, n, p, np, 257, 256, grouped, stream) == cudaSuccess);
    assert(function == fn && threads == 256 && grid == (grouped ? 257 : 2));
    assert(dispatched == stream && captured.count == 257);
    for (size_t i = 0; i < 11; ++i) {
        assert(captured.buffers[i] == (i < n ? b[i] : nullptr));
        assert(captured.words[i] == (i < np ? p[i] : 0));
    }
    for (size_t bad : {n - 1, n + 1})
        assert(launch_ops(name, b, bad, p, np, 257, 256, grouped, stream) == cudaErrorInvalidValue);
    for (size_t bad : {np - 1, np + 1})
        assert(launch_ops(name, b, n, p, bad, 257, 256, grouped, stream) == cudaErrorInvalidValue);
    assert(launch_ops(name, b, n, p, np, 257, 256, !grouped, stream) == cudaErrorInvalidValue);
    if (grouped)
        assert(launch_ops(name, b, n, p, np, 1, 128, true, stream) == cudaErrorInvalidValue);
    b[n - 1] = nullptr;
    assert(launch_ops(name, b, n, p, np, 257, 256, grouped, stream) == cudaErrorInvalidValue);
    assert(calls == before + 1);
}

int main() {
#define CASE(name, n, np, grouped) check(#name, (const void *)op_##name, n, np, grouped);
#include "cases.inc"
#undef CASE
    assert(calls == sizeof(operations) / sizeof(*operations));
    const unsigned total = calls;
    float x[] = {2, -3, 4}, y[] = {1, 1, 1};
    void *b[11];
    std::fill_n(b, 11, x + 0);
    b[1] = y;
    uint p[11] = {3, 0, __float_as_uint(2)};
    auto invalid = [&](const char *name, size_t n, size_t np, uint64_t count, unsigned group,
                       bool grouped = false) {
        assert(launch_ops(name, b, n, p, np, count, group, grouped, nullptr) ==
               cudaErrorInvalidValue);
    };
    invalid(nullptr, 1, 1, 1, 256);
    invalid("bogus", 1, 1, 1, 256);
    invalid("fill_zero", 1, 1, 0, 256);
    invalid("fill_zero", 1, 1, 1, 0);
    invalid("fill_zero", 1, 1, 1, 1025);
    invalid("fill_zero", 1, 1, UINT64_MAX, 256);
    invalid("fill_zero", 1, 1, UINT32_MAX, 1);
    invalid("hadamard", 2, 1, UINT32_MAX, 256, true);
    invalid("binary_op", 3, 3, 3, 256);
    for (auto bad : {std::array<uint, 3>{0, 0, 0},
                     {257, 1, 0},
                     {256, 3, 0},
                     {256, 2, UINT32_MAX - 511},
                     {1u << 31, 0, 0}})
        assert(launch_ops("rotate_pack_int8", b, 3, bad.data(), 3, 2, 256, true, nullptr) ==
               cudaErrorInvalidValue);
    for (auto words : {std::array<uint, 6>{17, 32, 4, 127, 0, 65},
                       {17, 32, 4, 128, 1, 65},
                       {17, 32, 3, 128, 0, 65},
                       {17, 32, 0, 128, 0, 65},
                       {17, 32, 4, 128, 0, 0},
                       {17, UINT32_MAX, 1, 128, 0, 65},
                       {UINT32_MAX, 32, 4, 128, 0, 65}}) {
        assert(launch_ops("attention_unmasked_128", b, 4, words.data(), 6, 96, 256, true,
                          nullptr) == cudaErrorInvalidValue);
    }
    invalid("add_norm_pack", 10, 11, 1, 256, true);
    uint rows[6] = {17, 32, 4, 128, 0, 65};
    for (uint blocks : {95u, 97u, 96u * 16132})
        assert(launch_ops("attention_unmasked_128", b, 4, rows, 6, blocks, 256, true, nullptr) ==
               cudaErrorInvalidValue);
    assert(launch_ops("fill_zero", nullptr, 1, p, 1, 1, 1, false, nullptr) ==
           cudaErrorInvalidValue);
    assert(launch_ops("fill_zero", b, 1, nullptr, 1, 1, 1, false, nullptr) ==
           cudaErrorInvalidValue);
    assert(calls == total);

    assert(launch_ops("unary_op", b, 2, p, 3, 2, 32, false, nullptr) == cudaSuccess);
    p[2] = 0;
    blockDim.x = 32;
    for (threadIdx.x = 0; threadIdx.x < 32; ++threadIdx.x)
        op_unary_op(captured);
    assert(y[0] == 4 && y[1] == -6 && y[2] == 1);
    p[0] = 6400;
    invalid("add_norm_pack", 10, 11, 1, 256, true);
    invalid("sol_route", 9, 8, 1, 256, true);
    p[0] = 6144;
    result = cudaErrorLaunchFailure;
    assert(launch_ops("add_norm_pack", b, 10, p, 11, 1, 256, true, nullptr) == result);
    printf("%u operation ABIs passed\n", total);
}
