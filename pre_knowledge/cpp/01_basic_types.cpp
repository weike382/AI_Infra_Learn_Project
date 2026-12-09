#include <iostream>
#include <cstddef>
#include <cstdint>


void test(){
    int n = 33; float x = 32f; double sum = 64; bool ok = true;

    std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

    for(int i = 0; i < n; i++){
        sum += x;
    }

    std::cout<<"sum="<<sum<<" bytes="<<bytes<<" OK="<<std::boolalpha<<ok<<"\n";
}

int main(){
    int n=17; float x=1.5f; double sum=0.0; bool ok=true;

    // static_cast 静态类型转换,size_t 无符号整数
    std::size_t bytes=static_cast<std::size_t>(n)*sizeof(float);
    for(int i=0;i<n;++i) sum+=x;

    // std::boolalpha ---io流操作符(stream manipulator)
    std::cout<<"sum="<<sum<<" bytes="<<bytes<<" ok="<<std::boolalpha<<ok<<'\n';
    // 练习：改为 n=33；解释 float 与 double、size_t 的用途。
    test();
}
