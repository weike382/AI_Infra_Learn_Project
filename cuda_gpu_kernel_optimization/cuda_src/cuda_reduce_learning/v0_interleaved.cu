#include "common.cuh"



__global__ void reduce_v0(const float* x, float* y, int n) {
    __shared__ float smem[B];
    int t = threadIdx.x;
    int i = blockIdx.x * B + t;
    float v = i < n ? x[i] : 0.0f;
    smem[t] = v;
    __syncthreads();

    #pragma unroll 1
    for (int s = 1; s < B; s *= 2) {
        if (t % (2 * s) == 0) {
            smem[t] += smem[t + s];
        }
        __syncthreads();
    }

    if (t == 0) {
        y[blockIdx.x] = smem[0];
    }
}

Result run_v0(Data& d) {
    int g = ceil_div(d.n, B);
    return bench("v0_interleaved", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v0<<<g, B>>>(d.x, out, d.n);
        });
    });
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v0(d).ok ? 0 : 1;
}
#endif