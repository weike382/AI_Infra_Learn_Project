#include "device_buffer.hpp"
#include <vector>
#include <cmath>
#include <iostream>
#include <numeric>
__device__ float warp_sum(float v){for(int d=16;d>0;d>>=1)v+=__shfl_down_sync(0xffffffffu,v,d); return v;}
template<int B> __global__ void reduce(const float* x,float* y,int n){static_assert(B>=32 && B<=1024 && B%32==0); int tid=blockIdx.x*B+threadIdx.x; float v=0; for(int i=tid;i<n;i+=B*gridDim.x)v+=x[i]; v=warp_sum(v); if(threadIdx.x%32==0)atomicAdd(y,v);}
class Event {cudaEvent_t e_{}; public: Event(){CUDA_CHECK(cudaEventCreate(&e_));} ~Event()noexcept{cudaEventDestroy(e_);} Event(const Event&)=delete; Event& operator=(const Event&)=delete; cudaEvent_t get()const{return e_;}};
template<class F> double measure(F&& launch){constexpr int warmup=20,repeat=100; Event start,stop; for(int i=0;i<warmup;++i)launch(); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaEventRecord(start.get())); for(int i=0;i<repeat;++i)launch(); CUDA_CHECK(cudaEventRecord(stop.get())); CUDA_CHECK(cudaEventSynchronize(stop.get())); float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,start.get(),stop.get())); return ms*1000.0/repeat;}
int main(){constexpr int N=(1<<22)+13,G=256,B=256; std::vector<float> h(N); for(int i=0;i<N;++i)h[i]=float(i%17+1)/16; double ref=std::accumulate(h.begin(),h.end(),0.0); DeviceBuffer<float> x(N),y(1); CUDA_CHECK(cudaMemcpy(x.data(),h.data(),N*sizeof(float),cudaMemcpyHostToDevice)); double us=measure([&]{CUDA_CHECK(cudaMemsetAsync(y.data(),0,sizeof(float))); reduce<B><<<G,B>>>(x.data(),y.data(),N); CUDA_CHECK(cudaGetLastError());}); float result=0; CUDA_CHECK(cudaMemcpy(&result,y.data(),sizeof(float),cudaMemcpyDeviceToHost)); bool ok=std::abs(double(result)-ref)<=1e-5*std::abs(ref); std::cout<<"us="<<us<<" effective GB/s="<<N*sizeof(float)/(us*1000.0)<<" sum="<<result<<" ref="<<ref<<" "<<(ok?"PASS":"FAIL")<<'\n'; return ok?0:1;}
