#include "reduce.hpp"
#include <iostream>
int main(){float x[]={1,2,3}; float r=sum(x,3); std::cout<<r<<'\n'; return r==6?0:1;}
