#include <iostream>
#include <cstddef>
#include <cstdint>
int main(){
    int n=17; float x=1.5f; double sum=0.0; bool ok=true;
    std::size_t bytes=static_cast<std::size_t>(n)*sizeof(float);
    for(int i=0;i<n;++i) sum+=x;
    std::cout<<"sum="<<sum<<" bytes="<<bytes<<" ok="<<std::boolalpha<<ok<<'\n';
    // 练习：改为 n=33；解释 float 与 double、size_t 的用途。
}
