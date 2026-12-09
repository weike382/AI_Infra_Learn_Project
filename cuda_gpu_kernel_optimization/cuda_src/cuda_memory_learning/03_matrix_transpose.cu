#include "common.cuh"

constexpr int T = 32;
constexpr int R = 8;

__global__ void copy_matrix(const float* a, float* b, int h, int w) {
    int x = blockIdx.x * T + threadIdx.x;
    int y = blockIdx.y * T + threadIdx.y;

    for (int j = 0; j < T; j += R) {
        if (x < w && y + j < h) {
            b[(y + j) * w + x] = a[(y + j) * w + x];
        }
    }
}

__global__ void transpose_naive(const float* a, float* b, int h, int w) {
    int x = blockIdx.x * T + threadIdx.x;
    int y = blockIdx.y * T + threadIdx.y;

    for (int j = 0; j < T; j += R) {
        if (x < w && y + j < h) {
            b[x * h + y + j] = a[(y + j) * w + x];
        }
    }
}

template<int PAD>
__global__ void transpose_tiled(const float* a, float* b, int h, int w) {
    __shared__ float tile[T][T + PAD];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int x = blockIdx.x * T + tx;
    int y = blockIdx.y * T + ty;

    for (int j = 0; j < T; j += R) {
        if (x < w && y + j < h) {
            tile[ty + j][tx] = a[(y + j) * w + x];
        }
    }
    __syncthreads();

    int ox = blockIdx.y * T + tx;
    int oy = blockIdx.x * T + ty;

    for (int j = 0; j < T; j += R) {
        if (ox < h && oy + j < w) {
            b[(oy + j) * h + ox] = tile[tx][ty + j];
        }
    }
}

int main(int argc, char** argv) {
    int h = argc > 1 ? atoi(argv[1]) : 4096;
    int w = argc > 2 ? atoi(argv[2]) : 4096;
    if (h <= 0 || w <= 0 || 1LL * h * w > 100000000) {
        return 1;
    }

    size_t n = size_t(h) * w;
    std::vector<float> a(n), b(n), ref(n);
    for (size_t i = 0; i < n; i++) {
        a[i] = float(i % 251);
    }
    for (int r = 0; r < h; r++) {
        for (int c = 0; c < w; c++) {
            ref[c * h + r] = a[r * w + c];
        }
    }

    float *x, *y;
    CHECK(cudaMalloc(&x, n * 4));
    CHECK(cudaMalloc(&y, n * 4));
    CHECK(cudaMemcpy(x, a.data(), n * 4, cudaMemcpyHostToDevice));

    dim3 block(T, R);
    dim3 grid((w + T - 1) / T, (h + T - 1) / T);

    auto run = [&](const char* name, auto launch, const std::vector<float>& expected) {
        report(name, bench(launch), 8.0 * n);
        CHECK(cudaMemcpy(b.data(), y, n * 4, cudaMemcpyDeviceToHost));
        verify(b, expected);
    };

    run("copy", [&] {
        copy_matrix<<<grid, block>>>(x, y, h, w);
    }, a);
    run("naive", [&] {
        transpose_naive<<<grid, block>>>(x, y, h, w);
    }, ref);
    run("tiled no padding", [&] {
        transpose_tiled<0><<<grid, block>>>(x, y, h, w);
    }, ref);
    run("tiled padding", [&] {
        transpose_tiled<1><<<grid, block>>>(x, y, h, w);
    }, ref);

    CHECK(cudaFree(x));
    CHECK(cudaFree(y));
}
