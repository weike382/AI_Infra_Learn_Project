#include "cuda_check.cuh"

__global__ void shuffle_demo() {
    int lane = threadIdx.x % warpSize;
    constexpr unsigned FULL = 0xffffffffu;
    int broadcast = __shfl_sync(FULL,lane,0);
    int down = __shfl_down_sync(FULL,lane,1);
    int up = __shfl_up_sync(FULL,lane,1);
    int peer = __shfl_xor_sync(FULL,lane,1);
    int sub = __shfl_sync(FULL,lane,0,8);
    if (lane<4 || lane==7 || lane==8 || lane==31)
        printf("lane=%2d broadcast=%2d down=%2d up=%2d xor=%2d subgroup=%2d\n",
               lane,broadcast,down,up,peer,sub);
}

int main() {
    shuffle_demo<<<1,32>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
