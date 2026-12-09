#include "online_softmax_kernels.cuh"

#include <algorithm>

int main(int argc, char** argv) {
    int rows = parse_arg_or_default(argv, argc, 1, 4096);
    int cols = parse_arg_or_default(argv, argc, 2, 1024);

    int device = 0;
    int num_sms = 0;

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &num_sms,
        cudaDevAttrMultiProcessorCount,
        device
    ));

    int blocks = std::min(rows, num_sms * 4);

    return run_softmax_demo(
        "online_softmax_v4_grid_stride",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v4_grid_stride<<<blocks, kBlockSize>>>(x, y, m, n);
        }
    );
}
