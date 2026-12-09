#include "cuda_check.cuh"

__device__ __forceinline__ float warp_sum(float v) {
    // Requires a complete participating warp. Only lane 0 holds the total.
    for (int d=16; d>0; d>>=1) v += __shfl_down_sync(0xffffffffu,v,d);
    return v;
}
__global__ void reduce(const float* x, float* y, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    // Pad out-of-range logical elements with zero instead of exiting.
    float v = i<n ? x[i] : 0.0f;
    v=warp_sum(v);
    if (threadIdx.x%32==0) y[i/32]=v;
}
int main() {
    constexpr int N=250, B=256, W=B/32;
    float h[N], out[W];
    for (float &v:h) v=1.0f;
    float *x,*y;
    CUDA_CHECK(cudaMalloc(&x,sizeof(h)));
    CUDA_CHECK(cudaMalloc(&y,sizeof(out)));
    CUDA_CHECK(cudaMemcpy(x,h,sizeof(h),cudaMemcpyHostToDevice));
    reduce<<<1,B>>>(x,y,N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out,y,sizeof(out),cudaMemcpyDeviceToHost));
    bool ok=true;
    for (int i=0;i<W;++i) {
        float expected=(i==W-1)?26.0f:32.0f;
        printf("warp %d: %.1f expected %.1f\n",i,out[i],expected);
        ok &= out[i]==expected;
    }
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    return ok?0:1;
}
