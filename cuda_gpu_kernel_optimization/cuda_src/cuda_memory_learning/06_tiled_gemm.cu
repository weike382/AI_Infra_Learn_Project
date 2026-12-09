#include "common.cuh"

constexpr int T = 16;

__global__ void gemm_naive(const float* a, const float* b, float* c, int n) {
    int r = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;

    if (r < n && col < n) {
        float v = 0;
        for (int k = 0; k < n; k++) {
            v += a[r * n + k] * b[k * n + col];
        }
        c[r * n + col] = v;
    }
}

__global__ void gemm_tiled(const float* a, const float* b, float* c, int n) {
    __shared__ float as[T][T], bs[T][T];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int r = blockIdx.y * T + ty;
    int col = blockIdx.x * T + tx;
    float v = 0;

    for (int k = 0; k < n; k += T) {
        as[ty][tx] = (r < n && k + tx < n) ? a[r * n + k + tx] : 0;
        bs[ty][tx] = (k + ty < n && col < n) ? b[(k + ty) * n + col] : 0;
        __syncthreads();

        for (int j = 0; j < T; j++) {
            v += as[ty][j] * bs[j][tx];
        }
        __syncthreads();
    }

    if (r < n && col < n) {
        c[r * n + col] = v;
    }
}

int main() {
    constexpr int N = 515;
    size_t count = size_t(N) * N;
    std::vector<float> a(count), b(count), out(count), ref(count);

    for (size_t i = 0; i < count; i++) {
        a[i] = float(i % 7 - 0.0f) / 8;
        b[i] = float(i % 5) / 8;
    }

    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            float v = 0;
            for (int k = 0; k < N; k++) {
                v += a[r * N + k] * b[k * N + c];
            }
            ref[r * N + c] = v;
        }
    }

    float *x, *y, *z;
    CHECK(cudaMalloc(&x, count * 4));
    CHECK(cudaMalloc(&y, count * 4));
    CHECK(cudaMalloc(&z, count * 4));
    CHECK(cudaMemcpy(x, a.data(), count * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(y, b.data(), count * 4, cudaMemcpyHostToDevice));

    dim3 block(T, T);
    dim3 grid((N + T - 1) / T, (N + T - 1) / T);

    auto run = [&](const char* name, auto launch) {
        float ms = bench(launch, 20);
        printf("%s %.3f us %.3f GFLOP/s\n", name, ms * 1000, 2.0 * N * N * N / (ms * 1e6));
        CHECK(cudaMemcpy(out.data(), z, count * 4, cudaMemcpyDeviceToHost));
        verify(out, ref);
    };

    run("naive", [&] {
        gemm_naive<<<grid, block>>>(x, y, z, N);
    });
    run("tiled", [&] {
        gemm_tiled<<<grid, block>>>(x, y, z, N);
    });

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
    CHECK(cudaFree(z));
}
