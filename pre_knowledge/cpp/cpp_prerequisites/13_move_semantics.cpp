#include <iostream>
#include <memory>
#include <utility>
#include <vector>
int main(){auto a=std::make_unique<int>(42); auto b=std::move(a); std::cout<<std::boolalpha<<(a==nullptr)<<' '<<*b<<'\n';
    std::vector<int> x{1,2,3}; auto copy=x; auto moved=std::move(x);
    std::cout<<copy.size()<<' '<<moved.size()<<'\n';
    // moved-from vector 有效但状态未指定；不要假定一定为空。
}
