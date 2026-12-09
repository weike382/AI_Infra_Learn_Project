#include "online_softmax_kernels.cuh"

int main(int argc, char** argv) {
    int rows = parse_arg_or_default(argv, argc, 1, 128);
    int cols = parse_arg_or_default(argv, argc, 2, 4096);

    int threads = 128;
    int blocks = (rows + threads - 1) / threads;

    return run_softmax_demo(
        "online_softmax_v0_scalar",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v0_scalar<<<blocks, threads>>>(x, y, m, n);
        }
    );
}
