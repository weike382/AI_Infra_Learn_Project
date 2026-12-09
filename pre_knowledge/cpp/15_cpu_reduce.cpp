#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
int main(){constexpr int N=1037,G=4,B=32; std::vector<float> x(N); for(int i=0;i<N;++i)x[i]=float(i%17+1)/16;
    std::vector<float> local(G*B,0),partial(G,0);
    for(int tid=0;tid<G*B;++tid)for(int i=tid;i<N;i+=G*B)local[tid]+=x[i];
    for(int b=0;b<G;++b)for(int t=0;t<B;++t)partial[b]+=local[b*B+t];
    double result=std::accumulate(partial.begin(),partial.end(),0.0),ref=std::accumulate(x.begin(),x.end(),0.0);
    std::cout<<"N="<<N<<" -> "<<local.size()<<" -> "<<partial.size()<<" -> 1: "<<result<<" ref="<<ref<<'\n';
    return std::abs(result-ref)<1e-5?0:1;
}
