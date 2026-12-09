import unittest
import math
from pathlib import Path
from importlib import import_module
b = import_module('01_basics')
p = import_module('02_benchmark')
class Tests(unittest.TestCase):
    def test_reduce(self):
        for n in (1, 31, 32, 33, 1037):
            x = b.make_input(n)
            self.assertEqual(b.grid_stride_sum(x, b.Config(n)), math.fsum(x))
    def test_invalid(self):
        with self.assertRaises(ValueError): b.make_input(0)
    def test_log(self):
        rows = p.parse(Path(__file__).with_name('sample.log').read_text())
        self.assertEqual(len(rows), 4)
        self.assertEqual(p.summarize(rows)['warp atomic']['median_us'], 440.682)
    def test_failure(self):
        with self.assertRaises(ValueError): p.parse('warp atomic 1 us 2 GB/s FAIL')
    def test_single(self):
        self.assertEqual(p.parse('us=2.0 effective GB/s=5 sum=2 ref=2 PASS')[0][1], 2.0)
if __name__ == '__main__': unittest.main()
