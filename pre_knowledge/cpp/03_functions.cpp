#include <iostream>

void by_value(int x){
    ++x;
    std::cout<<"local="<<x<<'\n';
}

// 一句话区分：
// `&`有两个完全不同身份：
// 1. **声明里** `int& x` → 代表引用类型
// 2. **表达式里** `&x` → 取地址，生成指针

// int&：是引用，变量别名
void by_ref(int& x){++x;}

// int* x: 是指针变量，储存对象地址，可以为空，访问时使用*x解引用
void by_ptr(int* x){if(x) ++(*x);}

// const修饰符：常量，不可修改
float sum(const float* x,int n){
    float v=0;
    for(int i=0;i<n;++i) v+=x[i];
    return v;
}

int main(){
    // x是变量，有内存地址
    int x=10; 
    by_value(x); 
    std::cout<<x<<'\n'; 

    // x是引用
    by_ref(x);  
    
    // &取地址运算符
    by_ptr(&x); 
    std::cout<<x<<'\n'; 
    float a[]={1,2,3}; 
    std::cout<<sum(a,3)<<'\n';
}