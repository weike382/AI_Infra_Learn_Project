#include <iostream>
void by_value(int x){++x; std::cout<<"local="<<x<<'\n';}
void by_ref(int& x){++x;}
void by_ptr(int* x){if(x) ++(*x);}
float sum(const float* x,int n){float v=0; for(int i=0;i<n;++i) v+=x[i]; return v;}
int main(){int x=10; by_value(x); std::cout<<x<<'\n'; by_ref(x); by_ptr(&x); std::cout<<x<<'\n'; float a[]={1,2,3}; std::cout<<sum(a,3)<<'\n';}
