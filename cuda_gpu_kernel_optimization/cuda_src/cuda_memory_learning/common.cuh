#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

// 错误检查宏
#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

// kernel计时器
template<class F>
float bench(F launch, int repeats = 50) {
    for (int i = 0; i < 5; i++) {
        launch();
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    CHECK(cudaEventRecord(a));

    for (int i = 0; i < repeats; i++) {
        launch();
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(b));
    CHECK(cudaEventSynchronize(b));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));

    return ms / repeats;
}


// 带宽打印
inline void report(const char* name, float ms, double bytes) {
    printf("%-24s %9.3f us  %9.2f effective GB/s\n", name, ms * 1000, bytes / (ms * 1e6));
}


// 结果校验
inline void verify(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        exit(1);
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (!std::isfinite(a[i]) || std::abs(a[i] - b[i]) > 1e-4f * (1 + std::abs(b[i]))) {
            fprintf(stderr, "FAIL at %zu: %g != %g\n", i, a[i], b[i]);
            exit(1);
        }
    }
    puts("PASS");
}
