#include <iostream>
#include <cstddef>
int main(){
    float a[4][5]{};
    for(int y=0;y<4;++y) for(int x=0;x<5;++x){a[y][x]=float(y*5+x);}
    for(int y=0;y<4;++y) for(int x=0;x<5;++x)
        std::cout<<"a["<<y<<"]["<<x<<"]="<<a[y][x]<<" byte offset="<<(y*5+x)*sizeof(float)<<'\n';
    for(int lane=0;lane<32;++lane) std::cout<<"lane="<<lane<<" bank32="<<(lane*32)%32<<" bank33="<<(lane*33)%32<<'\n';
    // Bank 计算是 CPU 模拟，假设基地址 Bank 0。
}
