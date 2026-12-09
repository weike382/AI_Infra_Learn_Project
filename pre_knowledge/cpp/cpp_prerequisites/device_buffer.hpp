#pragma once
#include "cuda_check.hpp"
#include <cstddef>
#include <limits>
#include <utility>
template<class T> class DeviceBuffer {
    T* p_=nullptr; std::size_t n_=0;
public:
    explicit DeviceBuffer(std::size_t n):n_(n){if(n>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::length_error("size overflow"); if(n) CUDA_CHECK(cudaMalloc(&p_,n*sizeof(T)));}
    ~DeviceBuffer() noexcept {if(p_ && cudaFree(p_)!=cudaSuccess) std::fprintf(stderr,"cudaFree failed\n");}
    DeviceBuffer(const DeviceBuffer&)=delete; DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept:p_(std::exchange(other.p_,nullptr)),n_(std::exchange(other.n_,0)){}
    DeviceBuffer& operator=(DeviceBuffer&&)=delete;
    T* data(){return p_;} const T* data()const{return p_;} std::size_t size()const{return n_;}
};
