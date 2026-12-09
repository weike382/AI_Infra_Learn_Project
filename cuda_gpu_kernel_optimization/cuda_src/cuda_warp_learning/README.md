# CUDA Warp 学习实验

适用：WSL2 Ubuntu、RTX 5070 Ti Laptop（SM 120），需要支持 sm_120 的 CUDA Toolkit，例如 CUDA 12.8 或兼容的更新版本。

## 文件与目标

| 文件 | 目标 |
|---|---|
| 01_warp_basics.cu | Warp、Lane、线程编号 |
| 02_warp_divergence.cu | 分支分歧与 Warp 对齐分支；CUDA Event 计时 |
| 03_warp_shuffle.cu | 四种 Shuffle、Sub-Warp |
| 04_warp_reduce.cu | Warp Sum、尾部数据补零 |
| 05_block_reduce.cu | Warp + Shared Memory 两级归约 |
| 06_atomic_reduce.cu | Grid-stride loop + Warp Atomic |
| 07_reduce_benchmark.cu | Shared Memory、Shuffle、Atomic、CUB 对照 |
| 08_warp_primitives.cu | Ballot、Vote、Match、Mask、Syncwarp |
| cuda_check.cuh | CUDA 错误检查 |
| build_all.sh | 批量编译 |

## 编译

```bash
cd cuda_warp_learning
nvcc --version
nvidia-smi
bash build_all.sh sm_120
./bin/03_warp_shuffle
./bin/04_warp_reduce
./bin/05_block_reduce
./bin/07_reduce_benchmark
./bin/08_warp_primitives
```

单文件编译（公共头文件需保留在同一目录）：

```bash
nvcc -O3 -lineinfo -std=c++17 -arch=sm_120 03_warp_shuffle.cu -o warp_shuffle
./warp_shuffle
```

## 正确性与性能

```bash
compute-sanitizer --tool memcheck ./bin/04_warp_reduce
compute-sanitizer --tool racecheck ./bin/05_block_reduce
compute-sanitizer --tool synccheck ./bin/08_warp_primitives
ncu --set basic ./bin/07_reduce_benchmark
ncu --set full \
    -o reduce_benchmark_report \
    ./bin/07_reduce_benchmark
```

## PTX And SASS
```bash
nvcc -O3 -arch=sm_120 -ptx 02_warp_divergence.cu -o warp_divergence.ptx
cuobjdump --dump-sass /bin/02_warp_divergencr > warp_divergence.sass
```

## ncu
```bash
# 生成报告
ncu --set full --kernel-name-base mangled --kernel-name '_Z13branch_kernelILb1EEvPKfPfi' --launch-skip 5 --launch-count 1 -f -o aligned_report ./bin/02_warp_divergence
# 查看报告
ncu --import divergence_report.ncu-rep --page details
# 导出性能指标
ncu --import divergent_report.ncu-rep --page raw --csv > divergent_report.csv
```


- 04 的预期输出是 7 个 32 和 1 个 26；05 的预期值是 250；06 的预期值是 1048589。
- 所有使用 FULL_MASK 的归约示例均启动完整 Warp；超出输入范围的线程仍参与，贡献为零。
- 08 在分支之前用 ballot 构造 mask；不从非参与 Lane 读取。
- 02 的两种分支对不同位置执行不同运算，仅用于比较控制流行为，不是等价算子优化。编译器可能使用 predication；需要查看 SASS 或 profiler，不保证存在显式分支。
- 07 使用同一 FP32 输入与 CPU double 参考值，预热 10 次，计时 100 次。两阶段方法计入两次 kernel，Atomic 方法计入清零，CUB workspace 分配在计时外。GB/s 是输入字节数除以耗时的有效带宽，不是实际 DRAM 吞吐。浮点归约允许合理误差。
- 建议重复运行 benchmark，观察温度、频率、缓存及运行波动，不预设哪种方式最快。
- 当前代码未在目标 GPU 上实际编译、运行或进行 profiler 验证。

## 参考

- https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/
- https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/
- https://caomaolufei.github.io/AIInfraGuide/cuda/
