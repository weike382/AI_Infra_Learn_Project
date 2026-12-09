#!/usr/bin/env bash
set -euo pipefail

ARCH="${1:-sm_120}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="${ROOT}/bin"

mkdir -p "${BIN}"
cd "${ROOT}"

SOURCES=(
    softmax_v0_naive.cu
    softmax_v1_block.cu
    softmax_v2_warp_shuffle.cu
    softmax_v3_float4.cu
    softmax_v4_two_pass.cu
    online_softmax_v0_scalar.cu
    online_softmax_v1_block.cu
    online_softmax_v2_float4.cu
    online_softmax_v3_reg_cache.cu
    online_softmax_v4_grid_stride.cu
    softmax_benchmark.cu
)

for source in "${SOURCES[@]}"; do
    target="${BIN}/${source%.cu}"
    echo "[NVCC] ${source} -> ${target}"
    nvcc -O3 -std=c++17 -lineinfo -arch="${ARCH}" \
        "${source}" -o "${target}"
done

echo "Build complete: ${BIN}"
