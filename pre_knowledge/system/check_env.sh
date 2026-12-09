#!/usr/bin/env bash
# 只读检查，不安装、不修改驱动
set -u
printf 'OS: '; uname -a
printf 'Current directory: '; pwd
printf 'PATH: %s\n' "$PATH"
for cmd in g++ cmake python3 git gdb nvcc nvidia-smi docker; do
  if command -v "$cmd" >/dev/null; then
    printf '\n%s -> %s\n' "$cmd" "$(command -v "$cmd")"
    "$cmd" --version 2>/dev/null | head -n 2 || true
  else printf '\n%s: not found\n' "$cmd"; fi
done
if command -v nvidia-smi >/dev/null; then nvidia-smi || true; fi
printf '\nCUDA_HOME=%s\n' "${CUDA_HOME:-unset}"
printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH:-unset}"
