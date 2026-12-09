#pragma once

#include "cuda_check.cuh"
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, value, offset);
        value = fmaxf(value, other);
    }

    return value;
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, value, offset);
        value += other;
    }

    return value;
}

__device__ __forceinline__ float block_reduce_max_smem(
    float value,
    float* shared_values
) {
    int tid = threadIdx.x;

    shared_values[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_values[tid] = fmaxf(
                shared_values[tid],
                shared_values[tid + stride]
            );
        }

        __syncthreads();
    }

    return shared_values[0];
}

__device__ __forceinline__ float block_reduce_sum_smem(
    float value,
    float* shared_values
) {
    int tid = threadIdx.x;

    shared_values[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_values[tid] += shared_values[tid + stride];
        }

        __syncthreads();
    }

    return shared_values[0];
}

__device__ __forceinline__ float block_reduce_max_shuffle(
    float value,
    float* warp_values,
    float* block_result
) {
    int lane = threadIdx.x & (kWarpSize - 1);
    int warp = threadIdx.x / kWarpSize;
    int num_warps = blockDim.x / kWarpSize;

    value = warp_reduce_max(value);

    if (lane == 0) {
        warp_values[warp] = value;
    }

    __syncthreads();

    if (warp == 0) {
        float partial = lane < num_warps
            ? warp_values[lane]
            : -CUDART_INF_F;

        partial = warp_reduce_max(partial);

        if (lane == 0) {
            *block_result = partial;
        }
    }

    __syncthreads();

    return *block_result;
}

__device__ __forceinline__ float block_reduce_sum_shuffle(
    float value,
    float* warp_values,
    float* block_result
) {
    int lane = threadIdx.x & (kWarpSize - 1);
    int warp = threadIdx.x / kWarpSize;
    int num_warps = blockDim.x / kWarpSize;

    value = warp_reduce_sum(value);

    if (lane == 0) {
        warp_values[warp] = value;
    }

    __syncthreads();

    if (warp == 0) {
        float partial = lane < num_warps
            ? warp_values[lane]
            : 0.0f;

        partial = warp_reduce_sum(partial);

        if (lane == 0) {
            *block_result = partial;
        }
    }

    __syncthreads();

    return *block_result;
}

inline std::vector<float> make_softmax_input(int rows, int cols) {
    std::vector<float> input(static_cast<size_t>(rows) * cols);

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            size_t index = static_cast<size_t>(row) * cols + col;
            float value = 13.0f * std::sin(0.013f * index)
                        + 7.0f * std::cos(0.017f * col);

            if (col == cols / 3) {
                value = 80.0f;
            }

            if (col % 257 == 0) {
                value = -80.0f;
            }

            if (row == 0) {
                value = -std::numeric_limits<float>::infinity();
            }

            input[index] = value;
        }
    }

    return input;
}

inline std::vector<float> softmax_reference(
    const std::vector<float>& input,
    int rows,
    int cols
) {
    std::vector<float> output(input.size(), 0.0f);

    for (int row = 0; row < rows; ++row) {
        const float* x = input.data() + static_cast<size_t>(row) * cols;
        float* y = output.data() + static_cast<size_t>(row) * cols;

        float max_value = -std::numeric_limits<float>::infinity();

        for (int col = 0; col < cols; ++col) {
            max_value = std::fmax(max_value, x[col]);
        }

        if (max_value == -std::numeric_limits<float>::infinity()) {
            continue;
        }

        double sum = 0.0;

        for (int col = 0; col < cols; ++col) {
            sum += std::exp(static_cast<double>(x[col] - max_value));
        }

        for (int col = 0; col < cols; ++col) {
            y[col] = static_cast<float>(
                std::exp(static_cast<double>(x[col] - max_value)) / sum
            );
        }
    }

    return output;
}

template<class Launch>
int run_softmax_demo(
    const char* name,
    int rows,
    int cols,
    double traffic_elements_per_input,
    Launch launch
) {
    if (rows <= 0 || cols <= 0) {
        std::fprintf(stderr, "rows and cols must be positive\n");
        return EXIT_FAILURE;
    }

    size_t count = static_cast<size_t>(rows) * cols;
    size_t bytes = count * sizeof(float);

    std::vector<float> host_input = make_softmax_input(rows, cols);
    std::vector<float> host_output(count, 0.0f);
    std::vector<float> reference = softmax_reference(host_input, rows, cols);

    float* device_input = nullptr;
    float* device_output = nullptr;

    CUDA_CHECK(cudaMalloc(&device_input, bytes));
    CUDA_CHECK(cudaMalloc(&device_output, bytes));
    CUDA_CHECK(cudaMemcpy(
        device_input,
        host_input.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));

    auto invoke = [&]() {
        launch(device_input, device_output, rows, cols);
        CUDA_KERNEL_CHECK();
    };

    for (int i = 0; i < 5; ++i) {
        invoke();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    constexpr int repetitions = 30;

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < repetitions; ++i) {
        invoke();
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    elapsed_ms /= repetitions;

    CUDA_CHECK(cudaMemcpy(
        host_output.data(),
        device_output,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    float max_error = 0.0f;
    bool passed = true;

    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(host_output[i])) {
            passed = false;
            max_error = std::numeric_limits<float>::infinity();
            break;
        }

        max_error = std::max(
            max_error,
            std::fabs(host_output[i] - reference[i])
        );
    }

    for (int row = 0; row < rows && passed; ++row) {
        double row_sum = 0.0;

        for (int col = 0; col < cols; ++col) {
            row_sum += host_output[static_cast<size_t>(row) * cols + col];
        }

        bool all_masked = row == 0;
        double expected_sum = all_masked ? 0.0 : 1.0;

        if (std::fabs(row_sum - expected_sum) > 5.0e-4) {
            passed = false;
        }
    }

    double traffic_bytes = static_cast<double>(bytes)
                         * traffic_elements_per_input;
    double bandwidth_gb_s = traffic_bytes / (elapsed_ms * 1.0e6);

    std::printf("%-30s rows=%d cols=%d  %.3f us  %.2f GB/s  max_err=%.3e  %s\n",
                name,
                rows,
                cols,
                elapsed_ms * 1000.0f,
                bandwidth_gb_s,
                max_error,
                passed ? "PASS" : "FAIL");

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));

    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

inline int parse_arg_or_default(char** argv, int argc, int index, int fallback) {
    if (argc <= index) {
        return fallback;
    }

    int value = std::atoi(argv[index]);
    return value > 0 ? value : fallback;
}
