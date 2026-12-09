#include "softmax_kernels.cuh"
#include "online_softmax_kernels.cuh"

#include <algorithm>

int main(int argc, char** argv) {
    int rows = parse_arg_or_default(argv, argc, 1, 256);
    int cols = parse_arg_or_default(argv, argc, 2, 4096);

    int naive_threads = 128;
    int naive_blocks = (rows + naive_threads - 1) / naive_threads;

    int device = 0;
    int num_sms = 0;

    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &num_sms,
        cudaDevAttrMultiProcessorCount,
        device
    ));

    int grid_stride_blocks = std::min(rows, num_sms * 4);

    int status = EXIT_SUCCESS;

    auto run = [&](int result) {
        if (result != EXIT_SUCCESS) {
            status = EXIT_FAILURE;
        }
    };

    std::printf("Softmax benchmark: rows=%d cols=%d block=%d\n",
                rows, cols, kBlockSize);
    std::printf("Traffic model: Safe=4N bytes, Online=3N bytes, "
                "Online+register-cache=2N bytes (including output write).\n\n");

    run(run_softmax_demo(
        "safe_v0_naive",
        rows,
        cols,
        4.0,
        [=](const float* x, float* y, int m, int n) {
            softmax_v0_naive<<<naive_blocks, naive_threads>>>(x, y, m, n);
        }
    ));

    run(run_softmax_demo(
        "safe_v1_block",
        rows,
        cols,
        4.0,
        [=](const float* x, float* y, int m, int n) {
            softmax_v1_block<<<m, kBlockSize>>>(x, y, m, n);
        }
    ));

    run(run_softmax_demo(
        "safe_v2_warp_shuffle",
        rows,
        cols,
        4.0,
        [=](const float* x, float* y, int m, int n) {
            softmax_v2_warp_shuffle<<<m, kBlockSize>>>(x, y, m, n);
        }
    ));

    run(run_softmax_demo(
        "safe_v3_float4",
        rows,
        cols,
        4.0,
        [=](const float* x, float* y, int m, int n) {
            softmax_v3_float4<<<m, kBlockSize>>>(x, y, m, n);
        }
    ));

    if (cols <= 4096) {
        size_t shared_bytes = static_cast<size_t>(cols) * sizeof(float);

        run(run_softmax_demo(
            "safe_v4_two_pass",
            rows,
            cols,
            3.0,
            [=](const float* x, float* y, int m, int n) {
                softmax_v4_two_pass<<<m, kBlockSize, shared_bytes>>>(x, y, m, n);
            }
        ));
    } else {
        std::printf("safe_v4_two_pass skipped: cols > 4096\n");
    }

    run(run_softmax_demo(
        "online_v0_scalar",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v0_scalar<<<naive_blocks, naive_threads>>>(x, y, m, n);
        }
    ));

    run(run_softmax_demo(
        "online_v1_block",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v1_block<<<m, kBlockSize>>>(x, y, m, n);
        }
    ));

    run(run_softmax_demo(
        "online_v2_float4",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v2_float4<<<m, kBlockSize>>>(x, y, m, n);
        }
    ));

    if (cols <= kBlockSize * ONLINE_CACHE_MAX_ELEMS) {
        run(run_softmax_demo(
            "online_v3_reg_cache",
            rows,
            cols,
            2.0,
            [=](const float* x, float* y, int m, int n) {
                online_softmax_v3_reg_cache<<<m, kBlockSize>>>(x, y, m, n);
            }
        ));
    } else {
        std::printf("online_v3_reg_cache skipped: cols > %d\n",
                    kBlockSize * ONLINE_CACHE_MAX_ELEMS);
    }

    run(run_softmax_demo(
        "online_v4_grid_stride",
        rows,
        cols,
        3.0,
        [=](const float* x, float* y, int m, int n) {
            online_softmax_v4_grid_stride<<<grid_stride_blocks, kBlockSize>>>(x, y, m, n);
        }
    ));

    return status;
}
