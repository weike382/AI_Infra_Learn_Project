#include "common.cuh"

__global__ void reduce_v3(const float* x, float* y, int n) {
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
    for (int s = B / 2; s > 0; s >>= 1) {
        if (t < s) {
            smem[t] += smem[t + s];
        }
        __syncthreads();
    }

    if (t == 0) {
        y[blockIdx.x] = smem[0];
    }
}

Result run_v3(Data& d) {
    int g = ceil_div(d.n, 2 * B);
    return bench("v3_first_add", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v3<<<g, B>>>(d.x, out, d.n);
        });
    });
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v3(d).ok ? 0 : 1;
}
#endif