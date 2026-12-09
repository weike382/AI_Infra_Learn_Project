#include "cuda_check.cuh"

__device__ __forceinline__ float warp_sum(float v) {
    for (int d=16;d>0;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
    return v;
}
template<int B>
__global__ void reduce(const float* x,float* y,int n) {
    static_assert(B>=32 && B<=1024 && B%32==0);
    __shared__ float partial[B/32];
    int t=threadIdx.x, lane=t%32, warp=t/32;
    int i=blockIdx.x*B+t;
    float v=i<n?x[i]:0.0f;
    v=warp_sum(v);
    if (lane==0) partial[warp]=v;
    __syncthreads();
    if (warp==0) {
        v=lane<B/32?partial[lane]:0.0f;
        v=warp_sum(v);
        if (lane==0) y[blockIdx.x]=v;
    }
}
int main() {
    constexpr int N=250,B=256;
    float h[N], result;
    for(float &v:h) v=1.0f;
    float *x,*y;
    CUDA_CHECK(cudaMalloc(&x,sizeof(h)));
    CUDA_CHECK(cudaMalloc(&y,sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x,h,sizeof(h),cudaMemcpyHostToDevice));
    reduce<B><<<1,B>>>(x,y,N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&result,y,sizeof(result),cudaMemcpyDeviceToHost));
    printf("Block sum = %.1f expected %d\n",result,N);
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    return result==N?0:1;
}
