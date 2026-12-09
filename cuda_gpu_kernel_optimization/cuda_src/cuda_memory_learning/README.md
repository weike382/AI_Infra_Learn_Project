# CUDA 内存访问优化实验

RTX 5070 Ti Laptop / WSL2: CUDA Toolkit 12.8 或支持 sm_120 的更新版本。

```bash
bash build_all.sh sm_120
./bin/01_global_coalescing
./bin/02_shared_bank_conflict
./bin/03_matrix_transpose
./bin/03_matrix_transpose 1025 1031
./bin/04_vectorized_load
./bin/05_aos_soa
./bin/06_tiled_gemm
./bin/07_async_copy
```

01 对齐、偏移、stride（最大 host/device 输入约 512 MiB，各 case 逻辑有效字节相同，物理 footprint 不同）；02 bank conflict（同样的共享内存分配，volatile 重复读）；03 copy / naive / tiled / padded（支持矩形与尾部）；04 scalar / float4（16B 对齐与尾部）；05 单字段 AoS / SoA；06 FP32 GEMM naive / tiled（非 Tensor Core）；07 sync / async staging（立即等待，非流水线重叠）。

每个实验都包含 CUDA Event 预热 5 次、重复测量及 CPU 结果校验。有效带宽按算法需要读写的逻辑字节数计算，不代表 DRAM 真实带宽。缓存、频率、工作集大小影响结果。不要在 ncu 下把应用打印时间作为 benchmark 基准。

```bash
ncu --list-sections
ncu --section MemoryWorkloadAnalysis --section SourceCounters --launch-skip 5 --launch-count 1 -f -o transpose_naive --kernel-name-base function --kernel-name transpose_naive ./bin/03_matrix_transpose
compute-sanitizer --tool memcheck ./bin/03_matrix_transpose 1025 1031
compute-sanitizer --tool racecheck ./bin/03_matrix_transpose 1025 1031
cuobjdump --dump-sass ./bin/04_vectorized_load
```

02 的时间包含初始化和同步，不能用它直接推导 bank 单次访问延迟；07 不保证更快；CUTLASS/CuTe 留作后续 GEMM 学习，无额外依赖。

本包仅做源代码人工检查及 ZIP 完整性验证，未在 CUDA GPU 环境编译、运行，不提供虚构实测值。

参考：
- https://developer.nvidia.com/blog/efficient-matrix-transpose-cuda-cc/
- https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#memory-optimizations
- https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
- https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/
- https://github.com/NVIDIA/cutlass
- https://caomaolufei.github.io/AIInfraGuide/cuda/
