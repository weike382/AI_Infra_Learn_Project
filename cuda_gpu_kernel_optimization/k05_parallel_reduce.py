"""K05 | Reduce

知识点：并行求和、求最大值
实验任务：从朴素归约到 block-level reduce；与 PyTorch 或 CUB 对照并校验数值。
参考资料：https://github.com/NVIDIA/cccl

开发顺序：
1. 实现正确性参考（PyTorch）。
2. 实现基础 Kernel（CUDA C++ 或 Triton，按实验需要选择）。
3. 实现优化版本并记录唯一变化因素。
4. 比较数值误差、GPU 延迟、吞吐量/有效带宽及适用的 profiler 指标。

当前状态：已实现（PyTorch 参考 + Triton 基础/优化 Kernel）；待本机实测并记录到 results/。
运行：python k05_parallel_reduce.py
"""


import torch
import triton
import triton.language as tl

BLOCK = 1024
GRID_OPT = 512  # 优化版本固定 grid，与 n 解耦


@triton.jit
def _reduce_partial(x_ptr, part_ptr, n, BLOCK: tl.constexpr, IS_MAX: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    oth = float("-inf") if IS_MAX else 0.0
    v = tl.load(x_ptr + offs, mask=offs < n, other=oth)
    r = tl.max(v, axis=0) if IS_MAX else tl.sum(v, axis=0)
    tl.store(part_ptr + pid, r)


@triton.jit
def _reduce_gridstride(x_ptr, part_ptr, n, GRID, BLOCK: tl.constexpr, IS_MAX: tl.constexpr):
    pid = tl.program_id(0)
    oth = float("-inf") if IS_MAX else 0.0
    acc = tl.full([BLOCK], oth, tl.float32)
    offset = pid * BLOCK
    step = GRID * BLOCK
    while offset < n:
        offs = offset + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + offs, mask=offs < n, other=oth)
        acc = tl.maximum(acc, v) if IS_MAX else acc + v
        offset += step
    r = tl.max(acc, axis=0) if IS_MAX else tl.sum(acc, axis=0)
    tl.store(part_ptr + pid, r)


def _reduce(x, which, is_max):
    n = x.numel()
    grid = triton.cdiv(n, BLOCK) if which == "naive" else GRID_OPT
    partial = torch.empty(grid, device=x.device, dtype=torch.float32)
    if which == "naive":
        _reduce_partial[(grid,)](x, partial, n, BLOCK=BLOCK, IS_MAX=is_max)
    else:
        _reduce_gridstride[(grid,)](x, partial, n, GRID_OPT, BLOCK=BLOCK, IS_MAX=is_max)
    out = torch.empty(1, device=x.device, dtype=torch.float32)
    _reduce_partial[(1,)](partial, out, partial.numel(), BLOCK=BLOCK, IS_MAX=is_max)
    return out.item()


def _gbps(n_bytes, ms):
    return n_bytes / (ms * 1e-3) / 1e9


def _relerr(v, ref):
    return abs(v - ref) / abs(ref) if ref else abs(v)


def main() -> None:
    torch.manual_seed(0)
    print("GPU:", torch.cuda.get_device_name(0))
    print("K05 | Reduce：Triton 两级归约，BLOCK=1024；naive(grid∝n) vs gridstride(固定 GRID=512)")
    sizes = [2**20, 2**24, 2**28]
    print(f"{'n':>10} {'op':>4} {'kernel':>12} {'ms':>9} {'GB/s':>8} {'rel.err':>9}")
    for n in sizes:
        x = torch.rand(n, device="cuda", dtype=torch.float32) * 1000
        refs = {"sum": x.double().sum().item(), "max": x.double().amax().item()}
        for op, is_max in (("sum", False), ("max", True)):
            for which in ("naive", "gridstride"):
                f = None
                def f():
                    return _reduce(x, which, is_max)
                ms = triton.testing.do_bench(f)
                v = f()
                print(f"{n:>10} {op:>4} {which:>12} {ms:>9.4f} {_gbps(n*4, ms):>8.1f} {_relerr(v, refs[op]):>9.2e}")
            torchf = (lambda: torch.sum(x)) if op == "sum" else (lambda: torch.amax(x))
            ms = triton.testing.do_bench(torchf)
            print(f"{n:>10} {op:>4} {'torch':>12} {ms:>9.4f} {_gbps(n*4, ms):>8.1f} {'-':>9}")
    print("唯一变化因素：naive 的 grid 与 n 成正比（每块 1 段）；gridstride 固定 GRID=512、每线程循环跨块累加；")
    print("其余（BLOCK、num_warps、数据类型、两阶段结构）完全相同。")
    print("profiler：ncu --set full --section MemoryWorkloadAnalysis python k05_parallel_reduce.py")


if __name__ == "__main__":
    main()