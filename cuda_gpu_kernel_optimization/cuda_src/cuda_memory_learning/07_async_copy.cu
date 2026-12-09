#include "common.cuh"
#include <cuda_pipeline.h>

constexpr int B = 256;

// One tile/block. Async copy is immediately awaited: demonstrates the instruction,
// not overlapped double-buffering. Reverse within tile forces cross-thread reuse.
template<bool ASYNC>
__global__ void stage_reverse(const float* a, float* b) {
    __shared__ float s[B];
    int t = threadIdx.x;
    int base = blockIdx.x * B;

    if constexpr (ASYNC) {
        __pipeline_memcpy_async(&s[t], &a[base + t], sizeof(float));
        __pipeline_commit();
        __pipeline_wait_prior(0);
    } else {
        s[t] = a[base + t];
    }

    __syncthreads();
    b[base + t] = s[B - 1 - t];
}

int main() {
    constexpr int N = 1 << 24;
    std::vector<float> a(N), out(N), ref(N);

    for (int i = 0; i < N; i++) {
        a[i] = float(i % 251);
    }
    for (int i = 0; i < N; i++) {
        ref[i] = a[(i / B) * B + B - 1 - i % B];
    }

    float *x, *y;
    CHECK(cudaMalloc(&x, N * 4));
    CHECK(cudaMalloc(&y, N * 4));
    CHECK(cudaMemcpy(x, a.data(), N * 4, cudaMemcpyHostToDevice));

    auto run = [&](const char* name, auto launch) {
        report(name, bench(launch), 8.0 * N);
        CHECK(cudaMemcpy(out.data(), y, N * 4, cudaMemcpyDeviceToHost));
        verify(out, ref);
    };

    run("sync staging", [&] {
        stage_reverse<false><<<N / B, B>>>(x, y);
    });
    run("async staging", [&] {
        stage_reverse<true><<<N / B, B>>>(x, y);
    });

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}
