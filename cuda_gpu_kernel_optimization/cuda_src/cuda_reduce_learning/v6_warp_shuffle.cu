#include "common.cuh"

__global__ void reduce_v6(const float* x, float* y, int n) {
    __shared__ float partial[B / 32];
    int t = threadIdx.x;
    int i = blockIdx.x * (2 * B) + t;
    float v = i < n ? x[i] : 0.0f;
    if (i + B < n) {
        v += x[i + B];
    }
    v = block_sum(v, partial);
    if (t == 0) {
        y[blockIdx.x] = v;
    }
}

Result run_v6(Data& d) {
    int g = ceil_div(d.n, 2 * B);
    return bench("v6_warp_shuffle", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v6<<<g, B>>>(d.x, out, d.n);
        });
    });
}


#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v6(d).ok ? 0 : 1;
}
#endif