#include "softmax_kernels.cuh"

int main(int argc, char** argv) {
    int rows = parse_arg_or_default(argv, argc, 1, 128);
    int cols = parse_arg_or_default(argv, argc, 2, 4096);

    if (cols > 4096) {
        std::fprintf(stderr,
            "softmax_v4_two_pass is a Shared-Memory teaching variant; "
            "use cols <= 4096 for this configuration.\n");
        return EXIT_FAILURE;
    }

    size_t shared_bytes = static_cast<size_t>(cols) * sizeof(float);

    return run_softmax_demo(
        "softmax_v4_two_pass",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            softmax_v4_two_pass<<<m, kBlockSize, shared_bytes>>>(x, y, m, n);
        }
    );
}
