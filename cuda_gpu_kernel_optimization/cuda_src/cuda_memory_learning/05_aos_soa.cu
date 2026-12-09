#include "common.cuh"

struct alignas(16) Particle {
    float x, y, z, w;
};

__global__ void read_aos(const Particle* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        b[i] = a[i].x;
    }
}

__global__ void read_soa(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        b[i] = a[i];
    }
}

int main() {
    constexpr int N = 1 << 22;
    constexpr int B = 256;
    std::vector<Particle> a(N);
    std::vector<float> x(N), out(N);

    for (int i = 0; i < N; i++) {
        x[i] = float(i % 251);
        a[i] = {x[i], 2, 3, 4};
    }

    Particle* da;
    float *dx, *y;
    CHECK(cudaMalloc(&da, N * sizeof(Particle)));
    CHECK(cudaMalloc(&dx, N * 4));
    CHECK(cudaMalloc(&y, N * 4));
    CHECK(cudaMemcpy(da, a.data(), N * sizeof(Particle), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), N * 4, cudaMemcpyHostToDevice));

    auto run = [&](const char* name, auto launch) {
        report(name, bench(launch), 8.0 * N);
        CHECK(cudaMemcpy(out.data(), y, N * 4, cudaMemcpyDeviceToHost));
        verify(out, x);
    };

    run("AoS x-only", [&] {
        read_aos<<<N / B, B>>>(da, y, N);
    });
    run("SoA x-only", [&] {
        read_soa<<<N / B, B>>>(dx, y, N);
    });

    CHECK(cudaFree(da));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(y));
}
