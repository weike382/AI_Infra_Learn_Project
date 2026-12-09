"""K08 | Register Blocking

知识点：寄存器级复用
实验任务：在 tiled GEMM 基础上增加每线程输出分块；分析 register pressure、occupancy。
参考资料：https://siboehm.com/articles/22/CUDA-MMM.html

开发顺序：
1. 实现正确性参考（PyTorch）。
2. 实现基础 Kernel（CUDA C++ 或 Triton，按实验需要选择）。
3. 实现优化版本并记录唯一变化因素。
4. 比较数值误差、GPU 延迟、吞吐量/有效带宽及适用的 profiler 指标。

当前状态：待开发；无实测结果。
"""


def main() -> None:
    # TODO: 实现参考、基础与优化版本，运行正确性检查和性能测试。
    print("K08 | Register Blocking：待开发")


if __name__ == "__main__":
    main()
