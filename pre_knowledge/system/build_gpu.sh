#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cmake -S "$root" -B "$root/build-gpu" -DBUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120}" -DCMAKE_BUILD_TYPE=Release
cmake --build "$root/build-gpu" -j2
ctest --test-dir "$root/build-gpu" --output-on-failure
