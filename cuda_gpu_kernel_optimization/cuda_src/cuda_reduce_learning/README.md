# CUDA Reduce 学习实验

用 CUDA 实现 FP32 数组求和，按 V0–V7 对照线程索引、共享内存归约、warp shuffle 和向量化读取。CUB 提供对照，综合 benchmark 在同一份输入上运行所有版本。

## 版本对照

| 版本 | 主要变化 |
| --- | --- |
| [V0](v0_interleaved.cu) | 交错索引，按线程编号取模选择参与归约的线程 |
| [V1](v1_strided_index.cu) | 通过步长计算共享内存下标，让参与归约的线程连续排列 |
| [V2](v2_sequential.cu) | 使用顺序寻址，在共享内存中逐轮折半 |
| [V3](v3_first_add.cu) | 每个线程最多读取两个元素，先在寄存器里相加 |
| [V4](v4_warp_unroll.cu) | 展开最后一个 warp 的共享内存归约，使用 `__syncwarp()` 同步 |
| [V5](v5_full_unroll.cu) | 在 V4 基础上显式请求展开归约循环 |
| [V6](v6_warp_shuffle.cu) | 用 warp shuffle 合并线程局部和，再合并各 warp 的部分和 |
| [V7](v7_vector_grid_stride.cu) | 用 grid-stride loop 遍历输入，在相同 grid 配置下比较逐元素读取和 `float4` 读取，向量版单独处理尾项 |
| [CUB](cub_reduce.cu) | 使用 `cub::DeviceReduce::Sum`，先查询临时工作区大小，再分配并复用 |

[common.cuh](common.cuh) 提供输入生成、块内归约、最终归约和计时逻辑。[reduce_benchmark.cu](reduce_benchmark.cu) 是综合测试入口。

## 构建与运行

需要 NVIDIA GPU、支持该 GPU 架构的 CUDA Toolkit 和兼容的 C++17 主机编译器。脚本默认使用 `sm_120`，可传入与本机 GPU 对应的架构。CUB 随 CUDA Toolkit 提供。

在本目录运行：

```bash
bash build_all.sh sm_120
./bin/reduce_benchmark
./bin/reduce_benchmark 67108877
./bin/v4_warp_unroll 513
./bin/v7_vector_grid_stride 1027
```

默认输入长度为 4,194,317，支持 1 到 268,435,456 个元素。可用 31、32、33、255、256、257、511、512、513 和 1027 检查 warp、block 和向量尾部边界。

## 计时与校验

- 每个版本预热 5 次，再使用 CUDA Event 计时 30 次并取平均。手写版本包含第一阶段和需要时的最终归约。CUB 的工作区查询和分配在计时外完成。
- 输出中的 GB/s 由输入字节数除以平均耗时得到，表示有效带宽。结果用 CPU 的 `double` 参考和校验，容差为 `1e-5 * abs(ref) + 1e-4`。
- 使用 CUDA 13.1 和 `sm_120` 重新构建后，在 NVIDIA GeForce RTX 5070 Ti Laptop GPU（46 个 SM）上运行综合 benchmark。输入长度为 1、513、1027 和 4,194,317 时，全部版本均通过校验。测试使用程序内置的正数输入模式，随机和负数输入未覆盖。

## 调试与性能分析

```bash
compute-sanitizer --tool memcheck ./bin/v7_vector_grid_stride 1027
compute-sanitizer --tool racecheck ./bin/v4_warp_unroll 513
compute-sanitizer --tool synccheck ./bin/v5_full_unroll 513
ncu --set full --kernel-name-base function --kernel-name reduce_v2 --launch-skip 5 --launch-count 1 -f -o bin/v2_report ./bin/v2_sequential
ncu --set full --kernel-name-base function --kernel-name reduce_v7_vector --launch-skip 5 --launch-count 1 -f -o bin/v7_report ./bin/v7_vector_grid_stride
```

Nsight Compute 可能重放 kernel。采集报告和测量耗时应分别运行。

参考资料包括 AIInfraGuide 3.1《CUDA Reduce 算子优化》和 NVIDIA CUDA 文档中的 *Using CUDA Warp-Level Primitives*。本目录代码为教学用重新实现。
