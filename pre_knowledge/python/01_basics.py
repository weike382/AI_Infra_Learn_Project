"""函数、容器、循环、对象引用、异常：用归约任务学习。"""
from dataclasses import dataclass
import math

@dataclass
class Config:
    n: int = 1037
    blocks: int = 4
    threads: int = 32

def make_input(n):
    if n < 1:
        raise ValueError("n must be positive")
    return [(i % 17 + 1) / 16 for i in range(n)]

def grid_stride_sum(x, cfg):
    stride = cfg.blocks * cfg.threads
    if stride <= 0:
        raise ValueError("invalid launch configuration")
    partial = [0.0] * stride
    for tid in range(stride):
        for i in range(tid, len(x), stride):
            partial[tid] += x[i]
    return sum(partial)

def main():
    cfg = Config()
    x = make_input(cfg.n)
    alias = x             # 同一对象，不复制
    copied = x.copy()     # 新列表（浅拷贝）
    assert alias is x and copied is not x
    result = grid_stride_sum(x, cfg)
    assert math.isclose(result, math.fsum(x))
    print(f"N={cfg.n} sum={result} PASS")
    try:
        make_input(0)
    except ValueError as exc:
        print(f"expected error: {exc}")

if __name__ == '__main__':
    main()
