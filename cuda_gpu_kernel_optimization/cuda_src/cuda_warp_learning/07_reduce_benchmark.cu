#include "cuda_check.cuh"
#include <cub/cub.cuh>
#include <vector>
#include <cmath>

constexpr int B=256, G=256;
__device__ __forceinline__ float warp_sum(float v) {
    for(int d=16;d>0;d>>=1) v+=__shfl_down_sync(0xffffffffu,v,d);
    return v;
}
__device__ float thread_sum(const float* x,int n) {
    float v=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) v+=x[i];
    return v;
}
__global__ void shared_reduce(const float* x,float* y,int n) {
    __shared__ float s[B];
    int t=threadIdx.x;
    s[t]=thread_sum(x,n);
    __syncthreads();
    for(int d=B/2;d>0;d>>=1) {
        if(t<d) s[t]+=s[t+d];
        __syncthreads();
    }
    if(t==0) y[blockIdx.x]=s[0];
}
__global__ void shuffle_reduce(const float* x,float* y,int n) {
    __shared__ float s[B/32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float v=warp_sum(thread_sum(x,n));
    if(lane==0) s[warp]=v;
    __syncthreads();
    if(warp==0) {
        v=warp_sum(lane<B/32?s[lane]:0.0f);
        if(lane==0) y[blockIdx.x]=v;
    }
}
__global__ void atomic_reduce(const float* x,float* y,int n) {
    float v=warp_sum(thread_sum(x,n));
    if(threadIdx.x%32==0) atomicAdd(y,v);
}
template<class Fn>
bool measure(const char* name,Fn run,float* out,double expected,int n) {
    constexpr int repeats=100;
    for(int i=0;i<10;++i) run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t a,b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a));
    for(int i=0;i<repeats;++i) run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
    float got;
    CUDA_CHECK(cudaMemcpy(&got,out,sizeof(float),cudaMemcpyDeviceToHost));
    double us=ms*1000.0/repeats;
    bool ok=std::abs(double(got)-expected)<=1e-5*std::abs(expected)+1e-3;
    printf("%-22s %9.3f us %9.2f GB/s sum=%.3f %s\n",
           name,us,n*sizeof(float)/(us*1000.0),got,ok?"PASS":"FAIL");
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return ok;
}
int main() {
    constexpr int N=(1<<30)+13;
    std::vector<float> h(N);
    double expected=0;
    for(int i=0;i<N;++i) {h[i]=float(i%17+1)/16; expected+=h[i];}
    float *x,*partial,*out;
    CUDA_CHECK(cudaMalloc(&x,N*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&partial,G*sizeof(float)));
    CUDA_CHECK(cudaMalloc(&out,sizeof(float)));
    CUDA_CHECK(cudaMemcpy(x,h.data(),N*sizeof(float),cudaMemcpyHostToDevice));
    void* temp=nullptr;
    size_t bytes=0;
    CUDA_CHECK(cub::DeviceReduce::Sum(temp,bytes,x,out,N));
    CUDA_CHECK(cudaMalloc(&temp,bytes));
    bool ok=true;
    printf("N=%d, FP32, reference=%.3f\n",N,expected);
    ok &= measure("shared two-pass",[&]{
        shared_reduce<<<G,B>>>(x,partial,N);
        shared_reduce<<<1,B>>>(partial,out,G);
    },out,expected,N);
    ok &= measure("shuffle two-pass",[&]{
        shuffle_reduce<<<G,B>>>(x,partial,N);
        shuffle_reduce<<<1,B>>>(partial,out,G);
    },out,expected,N);
    ok &= measure("warp atomic",[&]{
        CUDA_CHECK(cudaMemsetAsync(out,0,sizeof(float)));
        atomic_reduce<<<G,B>>>(x,out,N);
    },out,expected,N);
    ok &= measure("CUB DeviceReduce",[&]{
        CUDA_CHECK(cub::DeviceReduce::Sum(temp,bytes,x,out,N));
    },out,expected,N);
    CUDA_CHECK(cudaFree(temp));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(partial));
    CUDA_CHECK(cudaFree(out));
    return ok?0:1;
}
