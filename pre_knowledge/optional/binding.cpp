#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <vector>
#include <numeric>
double sum(const std::vector<float>& x) {return std::accumulate(x.begin(), x.end(), 0.0);}
PYBIND11_MODULE(min_reduce, m) {m.def("sum", &sum);}
