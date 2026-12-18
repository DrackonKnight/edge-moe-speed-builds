import ctypes
import math
import os
import random
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestHvxMathAndBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ctypes.CDLL(os.path.join(ROOT, "build", "macos", "libquant_helper.dylib"))
        cls.lib.qw4_fp16_to_fp32.argtypes = [ctypes.c_uint16]
        cls.lib.qw4_fp16_to_fp32.restype = ctypes.c_float
        cls.lib.qw4_fp32_to_fp16.argtypes = [ctypes.c_float]
        cls.lib.qw4_fp32_to_fp16.restype = ctypes.c_uint16
        cls.lib.qw4_quant_q4_g64.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        cls.lib.qw4_quant_q2_g128.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        cls.lib.qw4_quant_q1_g64.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        cls.lib.qw4_dequant_row.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p]
        cls.lib.qw4_dot_row.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p]
        cls.lib.qw4_dot_row.restype = ctypes.c_float

    def test_fp16_roundtrip(self):
        vals = [0.0, -0.0, 1.0, -1.0, 0.0340728103, 65504.0, -12.375, 1e-4]
        for v in vals:
            h = self.lib.qw4_fp32_to_fp16(ctypes.c_float(v))
            f = self.lib.qw4_fp16_to_fp32(h)
            if abs(v) >= 1e-3:
                self.assertLess(abs(f - v) / max(abs(v), 1.0), 1e-3)
            else:
                self.assertLess(abs(f - v), 1e-5)

    def test_quant_pack_and_dot_parity(self):
        rng = random.Random(42)
        cols = 256
        w = [rng.uniform(-1.5, 1.5) for _ in range(cols)]
        x = [rng.uniform(-1.0, 1.0) for _ in range(cols)]
        w_arr = (ctypes.c_float * cols)(*w)
        x_arr = (ctypes.c_float * cols)(*x)
        deq = (ctypes.c_float * cols)()

        for dtype_id, fn, bsize, min_cos in [
            (1, self.lib.qw4_quant_q4_g64, 4 * 36, 0.995),
            (3, self.lib.qw4_quant_q2_g128, 2 * 36, 0.94),
            (4, self.lib.qw4_quant_q1_g64, 4 * 10, 0.75),
        ]:
            buf = (ctypes.c_uint8 * bsize)()
            fn(w_arr, cols, buf)
            self.lib.qw4_dequant_row(buf, dtype_id, cols, deq)
            dot_c = self.lib.qw4_dot_row(buf, dtype_id, cols, x_arr)
            dot_py = sum(deq[i] * x[i] for i in range(cols))
            self.assertAlmostEqual(dot_c, dot_py, places=3)
            cos = sum(deq[i] * w[i] for i in range(cols)) / (
                math.sqrt(sum(deq[i] ** 2 for i in range(cols))) * math.sqrt(sum(u * u for u in w))
            )
            self.assertGreater(cos, min_cos)

    def test_android_and_hexagon_v81_binaries(self):
        expected = [
            ("build/android/probe_v81", b"\x7fELF", 183),          # EM_AARCH64 = 183
            ("build/android/libprobe_v81_skel.so", b"\x7fELF", 164), # EM_HEXAGON = 164
            ("build/android/qwen4_s26u", b"\x7fELF", 183),
            ("build/android/libqwen4_npu_skel.so", b"\x7fELF", 164),
        ]
        for rel, magic, e_machine in expected:
            p = os.path.join(ROOT, rel)
            self.assertTrue(os.path.isfile(p), f"Missing {p}")
            with open(p, "rb") as f:
                hdr = f.read(20)
            self.assertEqual(hdr[:4], magic)
            machine = struct.unpack("<H", hdr[18:20])[0]
            self.assertEqual(machine, e_machine, f"Unexpected ELF e_machine for {rel}: {machine}")


if __name__ == "__main__":
    unittest.main()
