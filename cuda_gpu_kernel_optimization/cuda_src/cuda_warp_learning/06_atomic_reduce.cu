#include "cuda_check.cuh"
#include <vector>

__global__ void reduce(const float* x,float* y,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=0;
    for(;i<n;i+=blockDim.x*gridDim.x) v+=x[i];
    for(int d=16;d>0;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
    if(threadIdx.x%32==0) atomicAdd(y,v);
}
int main() {
    constexpr int N=(1<<20)+13;
    std::vector<float> h(N,1.0f);
    float *x,*y,result;
    CUDA_CHECK(cudaMalloc(&x,N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y,sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x,h.data(),N*sizeof(float),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(y,0,sizeof(float)));
    reduce<<<256,256>>>(x,y,N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(&result,y,sizeof(float),cudaMemcpyDeviceToHost));
    printf("Warp-atomic sum = %.1f expected %d\n",result,N);
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    return result==N?0:1;
}
