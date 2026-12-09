#include <iostream>
#include <chrono>
#include <vector>
template<class F> double measure(F&& f){auto start=std::chrono::steady_clock::now(); f(); auto stop=std::chrono::steady_clock::now(); return std::chrono::duration<double,std::micro>(stop-start).count();}
int main(){int x=10; auto by_copy=[x]{return x;}; auto by_ref=[&x]{return ++x;}; x=20;
    std::cout<<by_copy()<<' '<<by_ref()<<'\n';
    std::vector<float> h(1000,1); double sum=0;
    double us=measure([&]{for(float v:h) sum+=v;});
    std::cout<<"sum="<<sum<<" CPU us="<<us<<'\n';
    // CPU chrono 不可直接测异步 GPU kernel。
}
