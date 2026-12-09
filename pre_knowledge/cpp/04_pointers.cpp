#include <iostream>
#include <cstddef>

// 修改调用者的指针：int** 存的是 int* 变量的地址，*out=target 即让调用者的 p 指向 target
void bind(int** out,int* target){
    *out=target;
}

int main(){
    int a[]={10,20,30};
    int* p=nullptr;
    bind(&p,a);

    std::cout<<*p<<' '<<*(p+1)<<' '<<p[2]<<'\n';
    std::cout<<"element distance="<<(p+2-p)<<" byte distance="<<2*sizeof(int)<<'\n';
    // const 在 * 左/右位置不同：
    // const int*  → 所指内容不可改；int* const → 指针本身不可改
    const int* read_only=p;
    int* const fixed=p;
    *fixed=99;
    std::cout<<*read_only<<'\n';
    // p 是地址，*p 是值，&p 是指针变量的地址。
}