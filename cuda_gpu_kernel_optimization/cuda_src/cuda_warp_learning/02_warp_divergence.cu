#include "cuda_check.cuh"
#include <cmath>
#include <vector>

// Use different nontrivial operations to make control-flow differences visible.
// Inspect SASS: the compiler is free to use branches or predication.
template<bool Aligned>
__global__ void branch_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool a = Aligned ? ((threadIdx.x / warpSize) % 2 == 0) : (threadIdx.x % 2 == 0);
    float v = x[i];
    if (a) {
        for (int k = 0; k < 12; ++k) v = __sinf(v) + 0.1f;
    } else {
        for (int k = 0; k < 12; ++k) v = __cosf(v) + 0.1f;
    }
    y[i] = v;
}

template<bool Aligned>
float time_kernel(const float* x, float* y, int n) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    for (int k=0; k<5; ++k) branch_kernel<Aligned><<<(n+255)/256,256>>>(x,y,n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(a));
    for (int k=0; k<100; ++k) branch_kernel<Aligned><<<(n+255)/256,256>>>(x,y,n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return ms * 10; // total ms / 100 iterations * 1000 us/ms
}

int main() {
    constexpr int N=1<<20;
    std::vector<float> h(N,0.7f);
    float *x,*y;
    CUDA_CHECK(cudaMalloc(&x,N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y,N*sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x,h.data(),N*sizeof(float),cudaMemcpyHostToDevice));
    printf("Divergent: %.3f us\n",time_kernel<false>(x,y,N));
    printf("Warp-aligned: %.3f us\n",time_kernel<true>(x,y,N));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
}
