#include <iostream>
constexpr int ceil_div(int n,int b){return n/b+(n%b!=0);}
int calls(){static int count=0; return ++count;}
int main(){constexpr int B=256,N=(1<<22)+13; constexpr int G=ceil_div(N,B);
    static_assert(B%32==0,"B must be a multiple of warp size");
    const int runtime=calls(); auto next=calls();
    std::cout<<G<<' '<<runtime<<' '<<next<<'\n';
    // const 只读不一定编译期；constexpr 可用于编译期常量。
}
