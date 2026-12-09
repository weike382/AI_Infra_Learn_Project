#include "common.cuh"

__global__ void reduce_v4(const float* x, float* y, int n) {
    __shared__ float smem[B];
    int t = threadIdx.x;
    int i = blockIdx.x * (2 * B) + t;
    float v = i < n ? x[i] : 0.0f;
    if (i + B < n) {
        v += x[i + B];
    }
    smem[t] = v;
    __syncthreads();

    #pragma unroll 1
    for (int s = B / 2; s > 32; s >>= 1) {
        if (t < s) {
            smem[t] += smem[t + s];
        }
        __syncthreads();
    }
    if (t < 32) {
        finish_shared_warp(smem, t);
    }

    if (t == 0) {
        y[blockIdx.x] = smem[0];
    }
}

Result run_v4(Data& d) {
    int g = ceil_div(d.n, 2 * B);
    return bench("v4_warp_unroll", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v4<<<g, B>>>(d.x, out, d.n);
        });
    });
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v4(d).ok ? 0 : 1;
}
#endif