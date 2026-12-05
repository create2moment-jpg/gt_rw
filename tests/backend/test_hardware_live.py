"""Live machine load for the top-bar meters (hardware/live.py, owner request 2026-12-05)."""
from __future__ import annotations

import unittest

from gtdebug_backend.hardware import live as L


class LiveTests(unittest.TestCase):
    def test_cpu_from_two_proc_stat_readings(self):
        a = L.parse_proc_stat("cpu  100 0 100 700 100 0 0 0 0 0\ncpu0 1 2 3 4\n")
        b = L.parse_proc_stat("cpu  300 0 200 900 100 0 0 0 0 0\n")
        assert a is not None and b is not None
        self.assertEqual(a, (800, 1000))
        self.assertEqual(b, (1000, 1500))
        self.assertEqual(L.cpu_pct_between(a, b), 60.0)        # 300 of 500 jiffies busy
        self.assertIsNone(L.cpu_pct_between(b, b))
        self.assertIsNone(L.parse_proc_stat("intr 1 2 3\n"))

    def test_gpus_from_nvidia_smi(self):
        text = "0, NVIDIA RTX A6000, 97, 30720, 49140, 71, 280.5, 300.00\n1, NVIDIA RTX A6000, 5, 512, 49140, [N/A], [N/A], [N/A]\n"
        gs = L.parse_gpus(text, L.GPU_FIELDS)
        self.assertEqual([g["util_pct"] for g in gs], [97, 5])
        self.assertEqual((gs[0]["mem_pct"], gs[0]["temp_c"], gs[0]["power_w"]), (62.5, 71, 280.5))
        self.assertIsNone(gs[1]["temp_c"])
        self.assertEqual(L.parse_gpus("garbage\n", L.GPU_FIELDS), [])

    def test_summary_is_the_busiest_gpu_and_all_gpu_memory(self):
        gs = [{"util_pct": 97, "mem_used_mb": 30000, "mem_total_mb": 48000},
              {"util_pct": 5, "mem_used_mb": 6000, "mem_total_mb": 48000}]
        s = L.summary(40.0, {"pct": 50.0}, gs)
        self.assertEqual(s, {"cpu_pct": 40.0, "ram_pct": 50.0, "gpu_pct": 97, "vram_pct": 37.5})
        self.assertEqual(L.summary(None, {}, []), {"cpu_pct": None, "ram_pct": None, "gpu_pct": None, "vram_pct": None})

    def test_usage_never_raises_and_has_the_fields(self):
        u = L.usage()
        self.assertEqual(set(u), {"cpu", "ram", "gpus", "gpu_error", "summary", "at"})
        self.assertIn("cpu_pct", u["summary"])


if __name__ == "__main__":
    unittest.main()
