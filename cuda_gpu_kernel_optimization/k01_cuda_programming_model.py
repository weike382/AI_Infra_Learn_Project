"""K01 | CUDA 编程模型

知识点：Grid / Block / Warp / Thread 映射
实验任务：实现向量加法并检查线程索引、越界保护；比较不同 block size。
参考资料：https://docs.nvidia.com/cuda/cuda-programming-guide/

开发顺序：
1. 实现正确性参考（PyTorch）。
2. 实现基础 Kernel（CUDA C++ 或 Triton，按实验需要选择）。
3. 实现优化版本并记录唯一变化因素。
4. 比较数值误差、GPU 延迟、吞吐量/有效带宽及适用的 profiler 指标。

当前状态：待开发；无实测结果。
"""


def main() -> None:
    # TODO: 实现参考、基础与优化版本，运行正确性检查和性能测试。
    print("K01 | CUDA 编程模型：待开发")


if __name__ == "__main__":
    main()