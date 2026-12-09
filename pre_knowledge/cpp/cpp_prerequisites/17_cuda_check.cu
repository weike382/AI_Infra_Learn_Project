#include "cuda_check.hpp"
#include <iostream>
__global__ void set_value(float* x){x[0]=42;}
int main(){float* x=nullptr; CUDA_CHECK(cudaMalloc(&x,sizeof(float))); set_value<<<1,1>>>(x); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); float h=0; CUDA_CHECK(cudaMemcpy(&h,x,sizeof(float),cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaFree(x)); std::cout<<h<<'\n'; return h==42?0:1;}
