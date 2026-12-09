#include <iostream>
#include <cstddef>
void bind(int** out,int* target){*out=target;} // 修改调用者的指针
int main(){int a[]={10,20,30}; int* p=nullptr; bind(&p,a);
    std::cout<<*p<<' '<<*(p+1)<<' '<<p[2]<<'\n';
    std::cout<<"element distance="<<(p+2-p)<<" byte distance="<<2*sizeof(int)<<'\n';
    const int* read_only=p; int* const fixed=p;
    *fixed=99; std::cout<<*read_only<<'\n';
    // p 是地址，*p 是值，&p 是指针变量的地址。
}
