#include "cuda_check.cuh"

__global__ void primitives() {
    constexpr unsigned FULL=0xffffffffu;
    __shared__ int values[32];
    int lane=threadIdx.x;
    bool selected=lane<13;
    unsigned mask=__ballot_sync(FULL,selected);
    int all=__all_sync(FULL,selected);
    int any=__any_sync(FULL,selected);
    unsigned peers=__match_any_sync(FULL,lane%4);
    if(selected) {
        // Lane 0 is guaranteed to belong to this mask.
        int leader=__shfl_sync(mask,lane,0);
        if(lane==12) printf("selected mask=0x%08x count=%d leader=%d\n",mask,__popc(mask),leader);
    }
    values[lane]=lane;
    __syncwarp(FULL);
    int reversed=values[31-lane];
    if(lane==0) printf("all=%d any=%d peers=0x%08x reverse=%d\n",all,any,peers,reversed);
}
int main() {
    primitives<<<1,32>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
