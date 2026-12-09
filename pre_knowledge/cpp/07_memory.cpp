#include <cstdlib>
#include <iostream>
#include <vector>
#include <new>
int main(){constexpr std::size_t n=8;
    auto* a=static_cast<float*>(std::malloc(n*sizeof(float)));
    if(!a) return 1;
    for(std::size_t i=0;i<n;++i) a[i]=float(i);
    std::cout<<a[7]<<'\n'; std::free(a); a=nullptr;
    float* b=new float[n]{}; b[0]=1; std::cout<<b[0]<<'\n'; delete[] b; b=nullptr;
    std::vector<float> h(n,2.0f); std::cout<<h.data()[0]<<' '<<h.size()<<'\n';
    // malloc/free, new[]/delete[] 必须配对；vector 自动管理。
}
