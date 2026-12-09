#include "reduce.hpp"
float sum(const float* x,std::size_t n){float s=0; for(std::size_t i=0;i<n;++i)s+=x[i]; return s;}
