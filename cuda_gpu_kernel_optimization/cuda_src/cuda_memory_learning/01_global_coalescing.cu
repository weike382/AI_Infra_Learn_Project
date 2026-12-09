#include "common.cuh"

// Fixed number of useful loads/stores, varying input stride and offset.
__global__ void gather_copy(const float* x, float* y, int n, int stride, int offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        y[i] = x[size_t(i) * stride + offset];
    }
}

int main() {
    constexpr int N = 1 << 22;
    constexpr int B = 256;
    constexpr size_t M = size_t(N) * 32 + 1;

    std::vector<float> h(M), out(N), ref(N);
    for (size_t i = 0; i < M; i++) {
        h[i] = float(i % 251);
    }

    float *x, *y;
    CHECK(cudaMalloc(&x, M * sizeof(float)));
    CHECK(cudaMalloc(&y, N * sizeof(float)));
    CHECK(cudaMemcpy(x, h.data(), M * sizeof(float), cudaMemcpyHostToDevice));

    for (int s : {1, 2, 4, 8, 32}) {
        for (int o : {0, 1}) {
            auto launch = [&] {
                gather_copy<<<(N + B - 1) / B, B>>>(x, y, N, s, o);
            };

            float ms = bench(launch);
            char name[64];
            snprintf(name, sizeof(name), "stride=%d offset=%d", s, o);
            report(name, ms, 2.0 * N * sizeof(float));

            CHECK(cudaMemcpy(out.data(), y, N * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < N; i++) {
                ref[i] = h[size_t(i) * s + o];
            }
            verify(out, ref);
        }
    }

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}
