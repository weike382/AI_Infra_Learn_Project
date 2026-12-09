#include "common.cuh"

__global__ void reduce_v7_scalar(const float* x, float* y, int n) {
    __shared__ float partial[B / 32];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float v = 0.0f;
    for (int i = tid; i < n; i += stride) {
        v += x[i];
    }
    v = block_sum(v, partial);
    if (threadIdx.x == 0) {
        y[blockIdx.x] = v;
    }
}

__global__ void reduce_v7_vector(const float* x, float* y, int n) {
    __shared__ float partial[B / 32];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    int n4 = n / 4;
    float v = 0.0f;
    for (int i = tid; i < n4; i += stride) {
        float4 a = x4[i]; 
        v += (a.x + a.y) + (a.z + a.w);
    }
    for (int i = n4 * 4 + tid; i < n; i += stride) {
        v += x[i];
    }
    v = block_sum(v, partial);
    if (threadIdx.x == 0) {
        y[blockIdx.x] = v;
    }
}


Result run_v7(Data& d) {
    // Same block count for scalar and vector versions.
    int g = std::max(1, std::min(4 * d.sm, ceil_div(d.n, 4 * B)));
    Result scalar = bench("v7a_scalar_grid", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v7_scalar<<<g, B>>>(d.x, out, d.n);
        });
    });
    Result vector = bench("v7b_float4_grid", d, [&] {
        full_reduce(d, g, [&](float* out) {
            reduce_v7_vector<<<g, B>>>(d.x, out, d.n);
        });
    });
    return {vector.us, scalar.ok && vector.ok};
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_v7(d).ok ? 0 : 1;
}
#endif
