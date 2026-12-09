#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <climits>

#define CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

constexpr int B = 256;
constexpr unsigned FULL = 0xffffffffu;

// 防止加法溢出
inline int ceil_div(int n, int d) {
    return n / d + (n % d != 0);
}


__device__ __forceinline__ float warp_sum(float v) {
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_down_sync(FULL, v, d);
    }
    return v;
}

// Every stage has disjoint source and destination lanes.
// All 32 lanes call this helper, including the inactive arithmetic lanes.
template<int D>
__device__ __forceinline__ void warp_shared_step(float* s, int t) {
    if (t < D) {
        s[t] += s[t + D];
    }
    __syncwarp(FULL);
}

__device__ __forceinline__ void finish_shared_warp(float* s, int t) {
    // Call only from the first full warp, after a block barrier.
    warp_shared_step<32>(s, t);
    warp_shared_step<16>(s, t);
    warp_shared_step<8>(s, t);
    warp_shared_step<4>(s, t);
    warp_shared_step<2>(s, t);
    warp_shared_step<1>(s, t);
}

__device__ __forceinline__ float block_sum(float v, float* partial) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) {
        partial[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < B / 32 ? partial[lane] : 0.0f;
        v = warp_sum(v);
    }
    return v;
}

// Common recursive finalization, used by every hand-written version.
static __global__ void finish_pass(const float* x, float* y, int n) {
    __shared__ float partial[B / 32];
    int t = threadIdx.x;
    int i = blockIdx.x * (2 * B) + t;
    float v = i < n ? x[i] : 0.0f;
    if (i + B < n) {
        v += x[i + B];
    }
    v = block_sum(v, partial);
    if (t == 0) {
        y[blockIdx.x] = v;
    }
}

struct Data {
    int n;
    int sm;
    float* x;
    float* a;
    float* b;
    float* out;
    double ref;

    // explicit 显式的，禁止隐式类型转换
    explicit Data(int count) : n(count), sm(0), x(nullptr), a(nullptr),
        b(nullptr), out(nullptr), ref(0.0) {
        int device;
        CHECK(cudaGetDevice(&device));
        CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        std::vector<float> h(n);
        for (int i = 0; i < n; i++) {
            h[i] = float(i % 17 + 1) / 16.0f;
            ref += h[i];
        }
        size_t cap = size_t(std::max(ceil_div(n, B), 4 * sm));
        CHECK(cudaMalloc(&x, size_t(n) * sizeof(float)));
        CHECK(cudaMalloc(&a, cap * sizeof(float)));
        CHECK(cudaMalloc(&b, cap * sizeof(float)));
        CHECK(cudaMalloc(&out, sizeof(float)));
        CHECK(cudaMemcpy(x, h.data(), size_t(n) * sizeof(float), cudaMemcpyHostToDevice));
    }
    // 析构函数，释放资源，
    ~Data() {
        CHECK(cudaFree(x));
        CHECK(cudaFree(a));
        CHECK(cudaFree(b));
        CHECK(cudaFree(out));
    }

    // Data不允许复制和赋值操作，防止误操作导致资源泄漏
    Data(const Data&) = delete; 
    Data& operator=(const Data&) = delete;
};

template<class Launch>
inline void full_reduce(Data& d, int blocks, Launch first) {
    if (blocks == 1) {
        first(d.out);
        return;
    }
    first(d.a);
    int count = blocks;
    float* in = d.a;
    float* next = d.b;
    while (count > 1) {
        int g = ceil_div(count, 2 * B);
        float* dst = g == 1 ? d.out : next;
        finish_pass<<<g, B>>>(in, dst, count);
        count = g;
        if (g > 1) {
            std::swap(in, next); // in和next交换，下一轮循环使用
        }
    }
}

struct Result {
    double us;
    bool ok;
};

template<class Fn>
inline Result bench(const char* name, Data& d, Fn run) {
    constexpr int warmup = 5;
    constexpr int repeat = 30;
    for (int i = 0; i < warmup; i++) {
        run();
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < repeat; i++) {
        run();
    }
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    float got;
    CHECK(cudaMemcpy(&got, d.out, sizeof(float), cudaMemcpyDeviceToHost));
    double us = double(ms) * 1000.0 / repeat;
    double err = std::abs(double(got) - d.ref);
    bool ok = std::isfinite(got) && err <= 1e-5 * std::abs(d.ref) + 1e-4;
    printf("%-22s %10.3f us %9.2f GB/s sum=%.3f err=%.3g %s\n",
           name, us, double(d.n) * sizeof(float) / (us * 1000.0), got, err,
           ok ? "PASS" : "FAIL");
    return {us, ok};
}

inline int get_n(int argc, char** argv) {
    if (argc < 2) {
        return (1 << 22) + 13;
    }
    char* end = nullptr;
    long long n = std::strtoll(argv[1], &end, 10);
    if (*end || n < 1 || n > (1LL << 28)) {
        std::fprintf(stderr, "N must be in [1, 268435456]\n");
        std::exit(EXIT_FAILURE);
    }
    return int(n);
}
