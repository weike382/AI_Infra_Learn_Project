#include "common.cuh"

template<int BLOCK>
__global__ void reduce_v5(const float* x, float* y, int n) {
    static_assert(BLOCK >= 64 && (BLOCK & (BLOCK - 1)) == 0);
    __shared__ float smem[BLOCK];
    int t = threadIdx.x;
    int i = blockIdx.x * (2 * BLOCK) + t;
    float v = i < n ? x[i] : 0.0f;
    if (i + BLOCK < n) {
        v += x[i + BLOCK];
    }
    smem[t] = v;
    __syncthreads();

    #pragma unroll
    for (int s = BLOCK / 2; s > 32; s >>= 1) {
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

Result run_v5(Data& d) {
    int g = ceil_div(d.n, 2 * B);
    return bench("v5_full_unroll", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v5<B><<<g, B>>>(d.x, out, d.n);
        });
    });
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v5(d).ok ? 0 : 1;
}
#endif
