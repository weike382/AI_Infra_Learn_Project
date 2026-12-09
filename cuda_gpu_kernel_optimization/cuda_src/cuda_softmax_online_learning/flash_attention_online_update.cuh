#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

// Educational single-query update for one K/V tile.
// This is the online-normalizer/value-accumulator recurrence used by
// FlashAttention; it is NOT a complete tiled FlashAttention kernel.
template<int HEAD_DIM>
__device__ __forceinline__ void flash_attention_online_update(
    float* running_max,
    float* running_sum,
    float* running_accumulator,
    const float* tile_scores,
    const float* tile_values,
    int tile_rows
) {
    float tile_max = -CUDART_INF_F;

    for (int row = 0; row < tile_rows; ++row) {
        tile_max = fmaxf(tile_max, tile_scores[row]);
    }

    float new_max = fmaxf(*running_max, tile_max);

    float alpha = (*running_sum == 0.0f)
        ? 0.0f
        : expf(*running_max - new_max);

    float tile_sum = 0.0f;

    for (int dim = 0; dim < HEAD_DIM; ++dim) {
        running_accumulator[dim] *= alpha;
    }

    for (int row = 0; row < tile_rows; ++row) {
        float score = tile_scores[row];

        if (score == -CUDART_INF_F) {
            continue;
        }

        float probability_unnormalized = expf(score - new_max);
        tile_sum += probability_unnormalized;

        for (int dim = 0; dim < HEAD_DIM; ++dim) {
            running_accumulator[dim] += probability_unnormalized
                * tile_values[static_cast<size_t>(row) * HEAD_DIM + dim];
        }
    }

    *running_sum = alpha * (*running_sum) + tile_sum;
    *running_max = new_max;
}

// After all K/V tiles have been processed:
// output[dim] = running_accumulator[dim] / running_sum.
// If running_sum == 0 (an entirely masked row), define output as zero.
template<int HEAD_DIM>
__device__ __forceinline__ void flash_attention_online_finalize(
    const float* running_accumulator,
    float running_sum,
    float* output
) {
    if (running_sum == 0.0f) {
        for (int dim = 0; dim < HEAD_DIM; ++dim) {
            output[dim] = 0.0f;
        }

        return;
    }

    float inv_sum = 1.0f / running_sum;

    for (int dim = 0; dim < HEAD_DIM; ++dim) {
        output[dim] = running_accumulator[dim] * inv_sum;
    }
}
