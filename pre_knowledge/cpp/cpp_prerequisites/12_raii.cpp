#include <iostream>
#include <memory>
#include <cstddef>
class Buffer {
    std::unique_ptr<float[]> data_; std::size_t n_;
public:
    explicit Buffer(std::size_t n):data_(std::make_unique<float[]>(n)),n_(n){std::cout<<"acquire\n";}
    ~Buffer(){std::cout<<"release (unique_ptr frees storage)\n";}
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    float* data(){return data_.get();} std::size_t size()const{return n_;}
};
int main(){ {Buffer b(8); b.data()[0]=3; std::cout<<b.size()<<' '<<b.data()[0]<<'\n';} std::cout<<"scope ended\n"; }
