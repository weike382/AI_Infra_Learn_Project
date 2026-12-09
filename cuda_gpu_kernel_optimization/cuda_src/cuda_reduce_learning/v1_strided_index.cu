#include "common.cuh"

__global__ void reduce_v1(const float* x, float* y, int n) {
    __shared__ float smem[B];
    int t = threadIdx.x;
    int i = blockIdx.x * B + t;
    float v = i < n ? x[i] : 0.0f;
    smem[t] = v;
    __syncthreads();

    #pragma unroll 1
    for (int s = 1; s < B; s *= 2) {
        // interleaved addressing
        int index = 2 * s * t;
        if (index < B) {
            smem[index] += smem[index + s];
        }
        __syncthreads();
    }

    if (t == 0) {
        y[blockIdx.x] = smem[0];
    }
}

Result run_v1(Data& d) {
    int g = ceil_div(d.n, B);
    return bench("v1_strided_index", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v1<<<g, B>>>(d.x, out, d.n);
        });
    });
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v1(d).ok ? 0 : 1;
}
#endif