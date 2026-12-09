#include "common.cuh"
#include <cub/cub.cuh>

Result run_cub(Data& d) {
    size_t bytes = 0;
    void* temp = nullptr;
    CHECK(cub::DeviceReduce::Sum(temp, bytes, d.x, d.out, d.n));
    if (bytes > 0) {
        CHECK(cudaMalloc(&temp, bytes));
    }
    Result result = bench("CUB DeviceReduce", d, [&] {
        CHECK(cub::DeviceReduce::Sum(temp, bytes, d.x, d.out, d.n));
    });
    if (temp) {
        CHECK(cudaFree(temp));
    }
    return result;
}

#ifndef REDUCE_COMBINED
int main(int argc, char** argv) {
    Data d(get_n(argc, argv));
    return run_cub(d).ok ? 0 : 1;
}
#endif
