#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${1:-sm_120}"
mkdir -p bin
flags=(-O3 -lineinfo -std=c++17 "-arch=$ARCH")
for src in v[0-7]_*.cu cub_reduce.cu; do
    nvcc "${flags[@]}" "$src" -o "bin/${src%.cu}"
done
nvcc "${flags[@]}" -DREDUCE_COMBINED reduce_benchmark.cu v[0-7]_*.cu cub_reduce.cu -o bin/reduce_benchmark
