#include "online_softmax_kernels.cuh"

int main(int argc, char** argv) {
    int rows = parse_arg_or_default(argv, argc, 1, 128);
    int cols = parse_arg_or_default(argv, argc, 2, 4096);

    constexpr int max_cols = kBlockSize * ONLINE_CACHE_MAX_ELEMS;

    if (cols > max_cols) {
        std::fprintf(stderr,
            "online_softmax_v3_reg_cache supports cols <= %d; "
            "use online_softmax_v2_float4 for longer rows.\n",
            max_cols);
        return EXIT_FAILURE;
    }

    return run_softmax_demo(
        "online_softmax_v3_reg_cache",
        rows,
        cols,
        2.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v3_reg_cache<<<m, kBlockSize>>>(x, y, m, n);
        }
    );
}
