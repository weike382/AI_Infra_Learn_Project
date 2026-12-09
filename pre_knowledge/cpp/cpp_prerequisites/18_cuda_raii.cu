#include "device_buffer.hpp"
#include <iostream>
#include <vector>
int main(){std::vector<float> h(8,3); DeviceBuffer<float> a(h.size()); CUDA_CHECK(cudaMemcpy(a.data(),h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice)); DeviceBuffer<float> b(std::move(a)); float r=0; CUDA_CHECK(cudaMemcpy(&r,b.data(),sizeof(float),cudaMemcpyDeviceToHost)); std::cout<<"moved size="<<b.size()<<" value="<<r<<'\n'; return r==3?0:1;}
