"""运行本地可执行文件、检查退出码、解析日志、输出 JSON。"""
import argparse
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

PATTERN = re.compile(r"^(.*?)\s+([\d.]+)\s+us\s+([\d.]+)\s+GB/s.*\b(PASS|FAIL)\s*$", re.M)
SINGLE = re.compile(r"us=([\d.eE+-]+) effective GB/s=([\d.eE+-]+).*\b(PASS|FAIL)\s*$", re.M)

def parse(output):
    rows = [(name.strip(), float(us), float(bw), status) for name, us, bw, status in PATTERN.findall(output)]
    if not rows:
        rows = [('warp atomic', float(us), float(bw), status) for us, bw, status in SINGLE.findall(output)]
    if not rows or any(row[3] != 'PASS' for row in rows):
        raise ValueError('missing benchmark rows or correctness failure')
    return rows

def summarize(rows):
    grouped = {}
    for name, us, bw, _ in rows:
        grouped.setdefault(name, []).append((us, bw))
    return {name: {'rounds': len(v), 'median_us': statistics.median(x[0] for x in v),
                   'median_GB_s': statistics.median(x[1] for x in v)} for name, v in grouped.items()}

def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--log', type=Path)
    mode.add_argument('--exe', type=Path)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--output', type=Path, default=Path('summary.json'))
    a = p.parse_args()
    if a.rounds < 1:
        p.error('--rounds must be positive')
    rows = []
    if a.log:
        rows = parse(a.log.read_text())
    else:
        for _ in range(a.rounds):
            start = time.perf_counter()
            result = subprocess.run([str(a.exe.resolve())], check=True, capture_output=True, text=True, timeout=120)
            rows.extend(parse(result.stdout))
            print(f'host process wall time: {time.perf_counter()-start:.3f}s (not GPU kernel time)')
    report = summarize(rows)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
