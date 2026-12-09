#include "common.cuh"

// Every block has one warp. Volatile prevents hoisting repeated shared loads.
// All variants use the same 32x33 physical allocation to hold resources constant.
template<int STRIDE>
__global__ void bank_read(float* out) {
    __shared__ volatile float tile[32 * 33];
    int lane = threadIdx.x;

    for (int i = lane; i < 32 * 33; i += 32) {
        tile[i] = 1.0f;
    }
    __syncwarp();

    float v = 0;
    #pragma unroll 1
    for (int k = 0; k < 512; k++) {
        v += tile[lane * SRIDE];
    }

    out[blockIdx.x * 32 + lane] = v;
}

int main() {
    constexpr int G = 4096;
    constexpr int N = G * 32;

    float* y;
    CHECK(cudaMalloc(&y, N * sizeof(float)));
    std::vector<float> out(N), ref(N, 256.0f);

    auto run = [&](const char* name, auto launch) {
        float ms = bench(launch);
        printf("%-20s %.3f us\n", name, ms * 1000);
        CHECK(cudaMemcpy(out.data(), y, N * sizeof(float), cudaMemcpyDeviceToHost));
        verify(out, ref);
    };

    run("row stride=1", [&] {
        bank_read<1><<<G, 32>>>(y);
    });
    run("column stride=32", [&] {
        bank_read<32><<<G, 32>>>(y);
    });
    run("padded stride=33", [&] {
        bank_read<33><<<G, 32>>>(y);
    });
    run("broadcast", [&] {
        bank_read<0><<<G, 32>>>(y);
    });

    CHECK(cudaFree(y));
}
