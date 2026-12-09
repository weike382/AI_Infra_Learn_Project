#include <iostream>
#include <cstdint>

void test(){
constexpr int N = (1<<22) +13, B=256;
int t = 37, lane = t % 32, warp = t / 32;
int blocks = (N + B -1) / B;
std::uint32_t mask = 0xffffffffu;
std::cout<<"blocks="<<blocks<<" lane="<<lane<<" warp="<<warp<<'\n';
std::cout<<((mask>>lane)&1u)<<" "<<(t < 32?1:0)<<'\n';
for(int d = 16; d>0; d>>=1){
    std::cout<<d<<' ';
}
std::cout<<'\n';

}

int main(){
    constexpr int N=(1<<22)+13, B=256;
    int t=37; int lane=t%32, warp=t/32;
    int blocks=(N+B-1)/B;
    std::uint32_t mask=0xffffffffu;
    std::cout<<N<<" blocks="<<blocks<<" lane="<<lane<<" warp="<<warp<<'\n';
    std::cout<<((mask>>lane)&1u)<<" "<<(t<32?1:0)<<'\n';
    for(int d=16;d>0;d>>=1) std::cout<<d<<' ';
    std::cout<<'\n';
    // 练习：解释 <<、>>=、% 和逻辑 && 与按位 & 的区别。
    test();
}
