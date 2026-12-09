# CUDA Softmax & Online Softmax Learning Pack

面向 CUDA C++ 学习的独立实验包。代码风格遵循：4 空格缩进、语句分行、条件和循环使用大括号、逻辑阶段之间留空行。

## 1. 文件结构

```text
cuda_softmax_online_learning/
├── cuda_check.cuh
├── softmax_common.cuh
├── softmax_kernels.cuh
├── online_softmax_kernels.cuh
├── flash_attention_online_update.cuh
├── softmax_v0_naive.cu
├── softmax_v1_block.cu
├── softmax_v2_warp_shuffle.cu
├── softmax_v3_float4.cu
├── softmax_v4_two_pass.cu
├── online_softmax_v0_scalar.cu
├── online_softmax_v1_block.cu
├── online_softmax_v2_float4.cu
├── online_softmax_v3_reg_cache.cu
├── online_softmax_v4_grid_stride.cu
├── softmax_benchmark.cu
└── build_all.sh
```

## 2. 版本路线

### Safe Softmax（5.1）

| 文件 | 版本 | 核心内容 | 输入读取次数 |
|---|---|---|---:|
| `softmax_v0_naive.cu` | V0 | 单线程处理一行，三遍扫描 | 3 |
| `softmax_v1_block.cu` | V1 | 一个 Block 处理一行，Shared Memory Max/Sum Reduce | 3 |
| `softmax_v2_warp_shuffle.cu` | V2 | Warp Shuffle + Warp 间 Shared Memory 两级规约 | 3 |
| `softmax_v3_float4.cu` | V3 | Float4 向量化加载、尾部/对齐回退 | 3 |
| `softmax_v4_two_pass.cu` | V4 | Max 一遍，Exp+Sum 第二遍，Exp 暂存 Shared Memory | 2 |

### Online Softmax（5.2）

| 文件 | 版本 | 核心内容 | 输入读取次数 |
|---|---|---|---:|
| `online_softmax_v0_scalar.cu` | V0 | 单线程维护 `(m,d)`，再读一次输出 | 2 |
| `online_softmax_v1_block.cu` | V1 | 每线程局部 `(m,d)`，Warp Shuffle 合并 | 2 |
| `online_softmax_v2_float4.cu` | V2 | Float4 加载 + Online 状态更新 | 2 |
| `online_softmax_v3_reg_cache.cu` | V3 | 输入暂存在每线程寄存器数组，单次全局读取 | 1 |
| `online_softmax_v4_grid_stride.cu` | V4 | 固定数量 Block 以 Grid-stride 处理多行 | 2 |

`flash_attention_online_update.cuh` 展示 Online Softmax 如何扩展为 FlashAttention 的 `(m, l, O)` 状态更新。它是数学/设备端辅助函数，不是完整 FlashAttention Kernel。

## 3. 数学核心

Safe Softmax：

```text
m = max(x)
e[i] = exp(x[i] - m)
d = sum(e)
y[i] = e[i] / d
```

Online Softmax：

```text
m_new = max(m, x)
d_new = d * exp(m - m_new) + exp(x - m_new)
m = m_new
d = d_new
```

两个局部 Online 状态的合并：

```text
m = max(m1, m2)
d = d1 * exp(m1 - m) + d2 * exp(m2 - m)
```

FlashAttention 对每个 K/V tile 更新：

```text
m_new = max(m_old, tile_max)
alpha = exp(m_old - m_new)
p = exp(scores - m_new)
l_new = alpha * l_old + sum(p)
acc_new = alpha * acc_old + p @ V_tile
O = acc / l
```

## 4. 编译

要求支持目标 GPU 架构的 CUDA Toolkit。针对 RTX 5070 Ti Laptop（SM120）：

```bash
bash build_all.sh sm_120
```

若当前 nvcc 不支持 `sm_120`，先检查 CUDA Toolkit 版本；也可以将架构参数替换成当前工具链支持的目标架构，但这不代表能够在目标 GPU 上获得原生 SM120 代码。

## 5. 运行

默认每个独立程序运行 `rows=128, cols=4096`，可传入行数和列数：

```bash
./bin/softmax_v0_naive 128 4096
./bin/softmax_v1_block 128 4096
./bin/softmax_v2_warp_shuffle 128 4096
./bin/softmax_v3_float4 128 4096
./bin/softmax_v4_two_pass 128 4096

./bin/online_softmax_v0_scalar 128 4096
./bin/online_softmax_v1_block 128 4096
./bin/online_softmax_v2_float4 128 4096
./bin/online_softmax_v3_reg_cache 128 4096
./bin/online_softmax_v4_grid_stride 4096 1024
```

综合对比：

```bash
./bin/softmax_benchmark 256 4096
```

建议额外测试：

```bash
./bin/softmax_benchmark 4096 128
./bin/softmax_benchmark 1024 1024
./bin/softmax_benchmark 256 4096
./bin/softmax_benchmark 64 8192
```

## 6. 重要实现约束

1. 所有教学 Kernel 使用 FP32 输入和 FP32 累积，重点突出算法与访存路径。
2. 测试输入包含一行全 `-inf`，本代码将全 Mask 行定义为全零输出；真实框架必须遵循自身 Mask 语义。
3. 输入支持有限数值及 `-inf` Mask；NaN 和 `+inf` 输入不在本练习的定义范围内。
4. `float4` 仅在行起始地址 16B 对齐且列数为 4 的倍数时启用，否则回退标量路径。
5. `softmax_v4_two_pass.cu` 为教学用 Shared Memory 缓存版本，限制 `cols <= 4096`，实际可用尺寸还受设备每 Block Shared Memory 限制。
6. `online_softmax_v3_reg_cache.cu` 限制 `cols <= 256 * 32 = 8192`。寄存器数组可能引起寄存器压力或 Local Memory spill，必须用 Nsight Compute 检查，不能把“源码数组”直接等同于“全部驻留寄存器”。
7. Online Softmax 的局部 `(m,d)` 合并在实数运算下满足结合律；浮点加法和指数近似会造成微小顺序误差。
8. 代码对比中的有效带宽按估算数据流量计算：Safe 三遍为 `3 * input + output`；Online 两遍为 `2 * input + output`；寄存器缓存版本为 `input + output`。这是估算的算法流量，不是硬件 DRAM 实测计数。
9. `online_softmax_v4_grid_stride` 优化的是行数较多时的 Block 调度；它不能解决 `rows` 很少而单行特别长时的并行度不足。
10. 这些是教学/基准 Kernel，不等同于 cuDNN、FlashAttention 或 vLLM 的生产实现。

## 7. Nsight Compute 建议

先用普通运行确认正确性和计时，再分别采集 Kernel：

```bash
ncu --set full \
    --kernel-name-base function \
    --kernel-name softmax_v2_warp_shuffle \
    --launch-count 1 \
    -o softmax_v2_report \
    ./bin/softmax_v2_warp_shuffle 128 4096

ncu --set full \
    --kernel-name-base function \
    --kernel-name online_softmax_v2_float4 \
    --launch-count 1 \
    -o online_v2_report \
    ./bin/online_softmax_v2_float4 128 4096

ncu --set full \
    --kernel-name-base function \
    --kernel-name online_softmax_v3_reg_cache \
    --launch-count 1 \
    -o online_v3_report \
    ./bin/online_softmax_v3_reg_cache 128 4096
```

重点检查：

- Kernel Duration、DRAM Throughput、L2 Throughput。
- Registers per Thread、Local Memory / Spill Stores / Spill Loads。
- Shared Memory Usage、Barrier Stall。
- Global Load/Store 指令数量及向量化指令。
- Occupancy、Eligible Warps、Warp Stall Reasons。

注意 ncu 会改变运行时长，Profiler 结果不要混入普通 CUDA Event Benchmark。

## 8. 正确性与性能实验建议

- 先比较 Safe V1 与 Online V1：关注输入读取次数和额外指数计算。
- 再比较 Online V1 与 V2：隔离 Float4 对加载指令的影响。
- 比较 Online V2 与 V3：观察寄存器缓存节省的第二遍输入读取，及寄存器压力代价。
- 比较 Online V2 与 V4：使用大行数、小行宽度，观察 Grid-stride 行调度。
- 分别测试 `rows` 大/小、`cols` 短/长、`cols` 是否 4 对齐。
