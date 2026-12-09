#include "softmax_kernels.cuh"

int main(int argc, char** argv) {
    int rows = parse_arg_or_default(argv, argc, 1, 128);
    int cols = parse_arg_or_default(argv, argc, 2, 4096);

    return run_softmax_demo(
        "softmax_v2_warp_shuffle",
        rows,
        cols,
        4.0,
        [=](const float* x, float* y, int m, int n) {
            softmax_v2_warp_shuffle<<<m, kBlockSize>>>(x, y, m, n);
        }
    );
}
