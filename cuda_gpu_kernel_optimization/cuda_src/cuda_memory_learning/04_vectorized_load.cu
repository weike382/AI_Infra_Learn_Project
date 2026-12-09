#include "common.cuh"

__global__ void scalar_copy(const float* a, float* b, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n;
         i += blockDim.x * gridDim.x) {
        b[i] = a[i];
    }
}

__global__ void vector_copy(const float* a, float* b, int n) {
    // Both base pointers must be 16-byte aligned (cudaMalloc in this demo).
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;
    const float4* av = reinterpret_cast<const float4*>(a);
    float4* bv = reinterpret_cast<float4*>(b);

    for (int i = tid; i < n / 4; i += step) {
        bv[i] = av[i];
    }
    // 防止越界，最后一组不足floats4的使用标量访存
    for (int i = n / 4 * 4 + tid; i < n; i += step) {
        b[i] = a[i];
    }
}

int main() {
    constexpr int N = (1 << 24) + 3;
    constexpr int B = 256;
    constexpr int G = 4096;

    std::vector<float> h(N), out(N);
    for (int i = 0; i < N; i++) {
        h[i] = float(i % 251);
    }

    float *x, *y;
    CHECK(cudaMalloc(&x, N * 4));
    CHECK(cudaMalloc(&y, N * 4));
    CHECK(cudaMemcpy(x, h.data(), N * 4, cudaMemcpyHostToDevice));

    auto run = [&](const char* name, auto launch) {
        report(name, bench(launch), 8.0 * N);
        CHECK(cudaMemcpy(out.data(), y, N * 4, cudaMemcpyDeviceToHost));
        verify(out, h);
    };

    run("scalar", [&] {
        scalar_copy<<<G, B>>>(x, y, N);
    });
    run("float4", [&] {
        vector_copy<<<G, B>>>(x, y, N);
    });

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}
