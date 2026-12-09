#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${1:-sm_120}"
mkdir -p bin
for src in *.cu; do
    echo "Building $src ($ARCH)"
    nvcc -O3 -lineinfo -std=c++17 -arch="$ARCH" "$src" -o "bin/${src%.cu}"
done
