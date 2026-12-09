#include "device_buffer.hpp"
#include <vector>
#include <iostream>
template<int B> __global__ void scale(float* x,int n,float k){static_assert(B>0 && B<=1024 && B%32==0); int i=blockIdx.x*B+threadIdx.x; if(i<n)x[i]*=k;}
int main(){constexpr int N=1037,B=256,G=(N+B-1)/B; std::vector<float> h(N,2); DeviceBuffer<float> x(N); CUDA_CHECK(cudaMemcpy(x.data(),h.data(),N*sizeof(float),cudaMemcpyHostToDevice)); scale<B><<<G,B>>>(x.data(),N,3); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaMemcpy(h.data(),x.data(),N*sizeof(float),cudaMemcpyDeviceToHost)); for(float v:h)if(v!=6)return 1; std::cout<<"PASS\n";}
