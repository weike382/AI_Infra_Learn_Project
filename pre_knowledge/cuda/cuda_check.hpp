#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
inline void check_cuda(cudaError_t status,const char* expr,const char* file,int line){
    if(status!=cudaSuccess){std::fprintf(stderr,"%s:%d %s: %s\n",file,line,expr,cudaGetErrorString(status)); throw std::runtime_error("CUDA call failed");}
}
#define CUDA_CHECK(x) do { check_cuda((x), #x, __FILE__, __LINE__); } while(0)
