#include "cuda_check.cuh"

__global__ void warp_info() {
    int tid = threadIdx.x;
    printf("Thread=%d Warp=%d Lane=%d\n", tid, tid / warpSize, tid % warpSize);
}

int main() {
    warp_info<<<1, 64>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
