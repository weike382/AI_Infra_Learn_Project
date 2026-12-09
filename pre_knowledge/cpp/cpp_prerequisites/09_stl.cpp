#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <string>
int main(){std::vector<float> h(16,1.0f); h[3]=2;
    std::array<int,3> shape{2,4,8}; std::string name="reduce";
    double expected=std::accumulate(h.begin(),h.end(),0.0);
    std::cout<<name<<" sum="<<expected<<" max="<<*std::max_element(h.begin(),h.end())<<'\n';
    for(const auto& d:shape) std::cout<<d<<' '; std::cout<<'\n';
    std::cout<<"bytes="<<h.size()*sizeof(float)<<'\n';
    // data() 获取连续内存指针；扩容可能使旧指针失效。
}
