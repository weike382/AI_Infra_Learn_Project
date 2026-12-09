# CUDA 与高性能 GPU 算子优化

项目目标：独立开发并优化代表性 Kernel，掌握 GPU 性能瓶颈、访存/计算权衡及官方库对照。

## 开发环境

建议在 Windows 11 + WSL2 Ubuntu 环境中，用 VS Code 的 WSL 扩展打开项目，选择自己的 Python 环境。目标设备：RTX 5070 Ti Laptop 12GB（Blackwell / SM120）。本模板不锁定 PyTorch、CUDA、Triton 版本，也不安装依赖；请按当前环境确认兼容性。

```bash
cd cuda_gpu_kernel_optimization
code .
python k01_cuda_programming_model.py
```

Python 文件是待开发入口，不是完整算子。K01–K10 涉及底层 CUDA 操作，可在 `cuda_src/` 后续新增对应的 `.cu` / `.cpp` 文件，并由 Python 通过 PyTorch extension 等方式调用；K11–K16 可根据实验需求选择 CUDA C++ 或 Triton。纯 PyTorch 参考实现不等于自主编写 CUDA Kernel。

## 文件与实验顺序

| 编号 | 脚本 | 实验方向 |
|---|---|---|
| K01 | `k01_cuda_programming_model.py` | CUDA 编程模型 |
| K02 | `k02_gpu_memory_hierarchy.py` | GPU 存储层次 |
| K03 | `k03_memory_coalescing.py` | Memory Coalescing |
| K04 | `k04_shared_memory_bank_conflict.py` | Bank Conflict |
| K05 | `k05_parallel_reduce.py` | Reduce |
| K06 | `k06_warp_shuffle.py` | Warp Shuffle |
| K07 | `k07_tiled_gemm.py` | Tiling |
| K08 | `k08_register_blocking_gemm.py` | Register Blocking |
| K09 | `k09_tensor_core_mma.py` | Tensor Core / MMA |
| K10 | `k10_vectorized_load.py` | Vectorized Load |
| K11 | `k11_online_softmax.py` | Softmax / Online Softmax |
| K12 | `k12_kernel_fusion.py` | Kernel Fusion |
| K13 | `k13_flash_attention.py` | FlashAttention-1/2 |
| K14 | `k14_grouped_query_attention.py` | GQA |
| K15 | `k15_split_kv_flash_decoding.py` | Split-KV / FlashDecoding |
| K16 | `k16_paged_decode_attention.py` | Paged Decode |

## 建议性能验证口径

- 固定输入形状、数据类型、随机种子与设备状态。
- 先通过参考实现校验正确性，再预热并使用 CUDA Event 测量 GPU 时间；重复测量，报告统计口径。
- 访存类报告有效带宽（按定义计算读写字节/时间），GEMM 报告 FLOPS；Attention 报告延迟及适用的显存指标。
- 与可用的 PyTorch、cuBLAS、CUB、CUTLASS、FlashAttention 或 FlashInfer 实现比较。
- 使用 Nsight Systems / Nsight Compute（视环境支持情况）分析热点、访存、占用率等指标。
- 原始实验记录放入 `results/`；没有实际测量时不填写收益。
