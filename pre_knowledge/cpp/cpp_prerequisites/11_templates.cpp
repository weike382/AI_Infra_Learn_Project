#include <iostream>
#include <array>
template<typename T> T add(T a,T b){return a+b;}
template<int B> float reduce(const std::array<float,B>& a){static_assert(B>0 && B%32==0); float s=0; for(float x:a)s+=x; return s;}
template<bool Aligned> bool predicate(int t){if constexpr(Aligned) return (t/32)%2==0; else return t%2==0;}
int main(){std::array<float,32> a{}; a.fill(1); std::cout<<add(2,3)<<' '<<add(1.5f,2.0f)<<' '<<reduce<32>(a)<<'\n'; std::cout<<predicate<true>(1)<<' '<<predicate<false>(1)<<'\n';}
