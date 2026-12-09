#pragma once

#include "softmax_common.cuh"

struct OnlineState {
    float m;
    float d;
};

__device__ __forceinline__ OnlineState online_identity() {
    OnlineState state;
    state.m = -CUDART_INF_F;
    state.d = 0.0f;
    return state;
}

__device__ __forceinline__ void online_update(
    OnlineState& state,
    float value
) {
    // Treat -infinity as a masked element.
    if (value == -CUDART_INF_F) {
        return;
    }

    if (state.d == 0.0f) {
        state.m = value;
        state.d = 1.0f;
        return;
    }

    float new_max = fmaxf(state.m, value);
    state.d = state.d * expf(state.m - new_max)
            + expf(value - new_max);
    state.m = new_max;
}

__device__ __forceinline__ OnlineState online_merge(
    OnlineState left,
    OnlineState right
) {
    if (left.d == 0.0f) {
        return right;
    }

    if (right.d == 0.0f) {
        return left;
    }

    float merged_max = fmaxf(left.m, right.m);

    OnlineState result;
    result.m = merged_max;
    result.d = left.d * expf(left.m - merged_max)
            + right.d * expf(right.m - merged_max);

    return result;
}

__device__ __forceinline__ OnlineState warp_reduce_online(
    OnlineState state
) {
    int lane = threadIdx.x & (kWarpSize - 1);

    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_m = __shfl_down_sync(
            0xffffffffu,
            state.m,
            offset
        );

        float other_d = __shfl_down_sync(
            0xffffffffu,
            state.d,
            offset
        );

        if (lane + offset < kWarpSize) {
            OnlineState other;
            other.m = other_m;
            other.d = other_d;
            state = online_merge(state, other);
        }
    }

    return state;
}

__device__ __forceinline__ OnlineState block_reduce_online(
    OnlineState state,
    float* warp_max,
    float* warp_sum,
    float* final_max,
    float* final_sum
) {
    int lane = threadIdx.x & (kWarpSize - 1);
    int warp = threadIdx.x / kWarpSize;
    int num_warps = blockDim.x / kWarpSize;

    state = warp_reduce_online(state);

    if (lane == 0) {
        warp_max[warp] = state.m;
        warp_sum[warp] = state.d;
    }

    __syncthreads();

    if (warp == 0) {
        OnlineState partial = online_identity();

        if (lane < num_warps) {
            partial.m = warp_max[lane];
            partial.d = warp_sum[lane];
        }

        partial = warp_reduce_online(partial);

        if (lane == 0) {
            *final_max = partial.m;
            *final_sum = partial.d;
        }
    }

    __syncthreads();

    OnlineState result;
    result.m = *final_max;
    result.d = *final_sum;

    return result;
}

__global__ void online_softmax_v0_scalar(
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

    OnlineState state = online_identity();

    for (int col = 0; col < cols; ++col) {
        online_update(state, row_x[col]);
    }

    if (state.d == 0.0f) {
        for (int col = 0; col < cols; ++col) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float inv_sum = 1.0f / state.d;

    for (int col = 0; col < cols; ++col) {
        row_y[col] = expf(row_x[col] - state.m) * inv_sum;
    }
}

__global__ void online_softmax_v1_block(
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

    __shared__ float warp_max[32];
    __shared__ float warp_sum[32];
    __shared__ float final_max;
    __shared__ float final_sum;

    OnlineState local = online_identity();

    for (int col = tid; col < cols; col += blockDim.x) {
        online_update(local, row_x[col]);
    }

    OnlineState total = block_reduce_online(
        local,
        warp_max,
        warp_sum,
        &final_max,
        &final_sum
    );

    if (total.d == 0.0f) {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float inv_sum = 1.0f / total.d;

    for (int col = tid; col < cols; col += blockDim.x) {
        row_y[col] = expf(row_x[col] - total.m) * inv_sum;
    }
}

__global__ void online_softmax_v2_float4(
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

    __shared__ float warp_max[32];
    __shared__ float warp_sum[32];
    __shared__ float final_max;
    __shared__ float final_sum;

    bool vector_aligned = (cols % 4 == 0)
        && ((reinterpret_cast<uintptr_t>(row_x) & 0x0fu) == 0)
        && ((reinterpret_cast<uintptr_t>(row_y) & 0x0fu) == 0);

    OnlineState local = online_identity();

    if (vector_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        int count4 = cols / 4;

        for (int i = tid; i < count4; i += blockDim.x) {
            float4 value = x4[i];
            online_update(local, value.x);
            online_update(local, value.y);
            online_update(local, value.z);
            online_update(local, value.w);
        }
    } else {
        for (int col = tid; col < cols; col += blockDim.x) {
            online_update(local, row_x[col]);
        }
    }

    OnlineState total = block_reduce_online(
        local,
        warp_max,
        warp_sum,
        &final_max,
        &final_sum
    );

    if (total.d == 0.0f) {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = 0.0f;
        }

        return;
    }

    float inv_sum = 1.0f / total.d;

    if (vector_aligned) {
        const float4* x4 = reinterpret_cast<const float4*>(row_x);
        float4* y4 = reinterpret_cast<float4*>(row_y);
        int count4 = cols / 4;

        for (int i = tid; i < count4; i += blockDim.x) {
            float4 value = x4[i];
            float4 result;

            result.x = expf(value.x - total.m) * inv_sum;
            result.y = expf(value.y - total.m) * inv_sum;
            result.z = expf(value.z - total.m) * inv_sum;
            result.w = expf(value.w - total.m) * inv_sum;

            y4[i] = result;
        }
    } else {
        for (int col = tid; col < cols; col += blockDim.x) {
            row_y[col] = expf(row_x[col] - total.m) * inv_sum;
        }
    }
}

#ifndef ONLINE_CACHE_MAX_ELEMS
#define ONLINE_CACHE_MAX_ELEMS 32
#endif

__global__ void online_softmax_v3_reg_cache(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows || cols > kBlockSize * ONLINE_CACHE_MAX_ELEMS) {
        return;
    }

    const float* row_x = x + static_cast<size_t>(row) * cols;
    float* row_y = y + static_cast<size_t>(row) * cols;

    __shared__ float warp_max[32];
    __shared__ float warp_sum[32];
    __shared__ float final_max;
    __shared__ float final_sum;

    float register_cache[ONLINE_CACHE_MAX_ELEMS];
    int count = 0;

    OnlineState local = online_identity();

    for (int col = tid; col < cols; col += blockDim.x) {
        float value = row_x[col];
        register_cache[count] = value;
        ++count;
        online_update(local, value);
    }

    OnlineState total = block_reduce_online(
        local,
        warp_max,
        warp_sum,
        &final_max,
        &final_sum
    );

    int output_col = tid;

    if (total.d == 0.0f) {
        for (int i = 0; i < count; ++i) {
            row_y[output_col] = 0.0f;
            output_col += blockDim.x;
        }

        return;
    }

    float inv_sum = 1.0f / total.d;

    for (int i = 0; i < count; ++i) {
        row_y[output_col] = expf(register_cache[i] - total.m) * inv_sum;
        output_col += blockDim.x;
    }
}

__global__ void online_softmax_v4_grid_stride(
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int tid = threadIdx.x;

    __shared__ float warp_max[32];
    __shared__ float warp_sum[32];
    __shared__ float final_max;
    __shared__ float final_sum;

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* row_x = x + static_cast<size_t>(row) * cols;
        float* row_y = y + static_cast<size_t>(row) * cols;

        bool vector_aligned = (cols % 4 == 0)
            && ((reinterpret_cast<uintptr_t>(row_x) & 0x0fu) == 0)
            && ((reinterpret_cast<uintptr_t>(row_y) & 0x0fu) == 0);

        OnlineState local = online_identity();

        if (vector_aligned) {
            const float4* x4 = reinterpret_cast<const float4*>(row_x);
            int count4 = cols / 4;

            for (int i = tid; i < count4; i += blockDim.x) {
                float4 value = x4[i];
                online_update(local, value.x);
                online_update(local, value.y);
                online_update(local, value.z);
                online_update(local, value.w);
            }
        } else {
            for (int col = tid; col < cols; col += blockDim.x) {
                online_update(local, row_x[col]);
            }
        }

        OnlineState total = block_reduce_online(
            local,
            warp_max,
            warp_sum,
            &final_max,
            &final_sum
        );

        if (total.d == 0.0f) {
            for (int col = tid; col < cols; col += blockDim.x) {
                row_y[col] = 0.0f;
            }
        } else {
            float inv_sum = 1.0f / total.d;

            if (vector_aligned) {
                const float4* x4 = reinterpret_cast<const float4*>(row_x);
                float4* y4 = reinterpret_cast<float4*>(row_y);
                int count4 = cols / 4;

                for (int i = tid; i < count4; i += blockDim.x) {
                    float4 value = x4[i];
                    float4 result;

                    result.x = expf(value.x - total.m) * inv_sum;
                    result.y = expf(value.y - total.m) * inv_sum;
                    result.z = expf(value.z - total.m) * inv_sum;
                    result.w = expf(value.w - total.m) * inv_sum;

                    y4[i] = result;
                }
            } else {
                for (int col = tid; col < cols; col += blockDim.x) {
                    row_y[col] = expf(row_x[col] - total.m) * inv_sum;
                }
            }
        }

        // All threads finish this row before reusing shared reduction state.
        __syncthreads();
    }
}
