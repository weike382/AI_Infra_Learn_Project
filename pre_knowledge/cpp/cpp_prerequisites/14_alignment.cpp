#include <iostream>
#include <cstdint>
struct alignas(16) Float4 {float x,y,z,w;};
struct Mixed {char c; float x;};
int main(){Float4 a[2]{}; std::cout<<"Float4 size="<<sizeof(Float4)<<" align="<<alignof(Float4)<<'\n';
    std::cout<<"address mod16="<<reinterpret_cast<std::uintptr_t>(a)%16<<" mixed size="<<sizeof(Mixed)<<'\n';
    // CPU 类型仅用于解释对齐；CUDA float4 使用 CUDA 自带类型。
}
