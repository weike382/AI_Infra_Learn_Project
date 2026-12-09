#pragma once

#include "softmax_common.cuh"

__global__ void softmax_v0_naive(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows) {
        return;
    }

    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    float max_value = -CUDART_INF_F;

    for (int col = 0; col < cols; ++col) {
        max_value = fmaxf(max_value, row_x[col]);
    }

    if (max_value == -CUDART_INF_F) {
        for (int col = 0; col < cols; ++col) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float sum = 0.0f;

    for (int col = 0; col < cols; ++col) {
        sum += expf(row_x[col] - max_value);
    }

    float inv_sum = 1.0f / sum;

    for (int col = 0; col < cols; ++col) {
        row_y[col] = expf(row_x[col] - max_value) * inv_sum;
    }
}

__global__ void softmax_v1_block(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) {
        return;
    }

    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    __shared__ float shared_values[kBlockSize];

    float local_max = -CUDART_INF_F;

    for (int col = tid; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, row_x[col]);
    }

    float max_value = block_reduce_max_smem(local_max, shared_values);

    if (max_value == -CUDART_INF_F) {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float local_sum = 0.0f;

    for (int col = tid; col < cols; col += blockDim.x) {
        local_sum += expf(row_x[col] - max_value);
    }

    float sum = block_reduce_sum_smem(local_sum, shared_values);
    float inv_sum = 1.0f / sum;

    for (int col = tid; col < cols; col += blockDim.x) {
        row_y[col] = expf(row_x[col] - max_value) * inv_sum;
    }
}

__global__ void softmax_v2_warp_shuffle(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) {
        return;
    }

    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    __shared__ float warp_values[32];
    __shared__ float block_result;

    float local_max = -CUDART_INF_F;

    for (int col = tid; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, row_x[col]);
    }

    float max_value = block_reduce_max_shuffle(
        local_max,
        warp_values,
        &block_result
    );

    if (max_value == -CUDART_INF_F) {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float local_sum = 0.0f;

    for (int col = tid; col < cols; col += blockDim.x) {
        local_sum += expf(row_x[col] - max_value);
    }

    float sum = block_reduce_sum_shuffle(
        local_sum,
        warp_values,
        &block_result
    );

    float inv_sum = 1.0f / sum;

    for (int col = tid; col < cols; col += blockDim.x) {
        row_y[col] = expf(row_x[col] - max_value) * inv_sum;
    }
}

__global__ void softmax_v3_float4(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) {
        return;
    }

    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    __shared__ float warp_values[32];
    __shared__ float block_result;

    bool vector_aligned = (cols % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(row_x) & 0x0fu) == 0)
        && ((reinterpret_cast<uintptr_t>(row_y) & 0x0fu) == 0);

    float local_max = -CUDART_INF_F;

    if (vector_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        int count4 = cols / 4;

        for (int i = tid; i < count4; i += blockDim.x) {
            float4 value = x4[i];
            float pair_max = fmaxf(value.x, value.y);
            float other_max = fmaxf(value.z, value.w);
            local_max = fmaxf(local_max, fmaxf(pair_max, other_max));
        }
    } else {
        for (int col = tid; col < cols; col += blockDim.x) {
            local_max = fmaxf(local_max, row_x[col]);
        }
    }

    float max_value = block_reduce_max_shuffle(
        local_max,
        warp_values,
        &block_result
    );

    if (max_value == -CUDART_INF_F) {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float local_sum = 0.0f;

    if (vector_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        int count4 = cols / 4;

        for (int i = tid; i < count4; i += blockDim.x) {
            float4 value = x4[i];
            local_sum += expf(value.x - max_value);
            local_sum += expf(value.y - max_value);
            local_sum += expf(value.z - max_value);
            local_sum += expf(value.w - max_value);
        }
    } else {
        for (int col = tid; col < cols; col += blockDim.x) {
            local_sum += expf(row_x[col] - max_value);
        }
    }

    float sum = block_reduce_sum_shuffle(
        local_sum,
        warp_values,
        &block_result
    );

    float inv_sum = 1.0f / sum;

    if (vector_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        float4* y4 = reinterpret_cast<float4*>(row_y);
        int count4 = cols / 4;

        for (int i = tid; i < count4; i += blockDim.x) {
            float4 value = x4[i];
            float4 result;

            result.x = expf(value.x - max_value) * inv_sum;
            result.y = expf(value.y - max_value) * inv_sum;
            result.z = expf(value.z - max_value) * inv_sum;
            result.w = expf(value.w - max_value) * inv_sum;

            y4[i] = result;
        }
    } else {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = expf(row_x[col] - max_value) * inv_sum;
        }
    }
}

__global__ void softmax_v4_two_pass(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) {
        return;
    }

    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    extern __shared__ float exp_cache[];

    __shared__ float warp_values[32];
    __shared__ float block_result;

    float local_max = -CUDART_INF_F;

    for (int col = tid; col < cols; col += blockDim.x) {
        local_max = fmaxf(local_max, row_x[col]);
    }

    float max_value = block_reduce_max_shuffle(
        local_max,
        warp_values,
        &block_result
    );

    if (max_value == -CUDART_INF_F) {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float local_sum = 0.0f;

    for (int col = tid; col < cols; col += blockDim.x) {
        float exp_value = expf(row_x[col] - max_value);
        exp_cache[col] = exp_value;
        local_sum += exp_value;
    }

    float sum = block_reduce_sum_shuffle(
        local_sum,
        warp_values,
        &block_result
    );

    float inv_sum = 1.0f / sum;

    for (int col = tid; col < cols; col += blockDim.x) {
        row_y[col] = exp_cache[col] * inv_sum;
    }
}
