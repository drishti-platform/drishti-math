#!/usr/bin/env python3
# Copyright (c) 2026 Ashutosh Sinha <ajsinha@gmail.com>. All rights reserved.
# Drishti Math. Proprietary: see the LICENSE file at the root of this repository.
"""Unit tests of tools/math.py that need no build (standard library only): python -m unittest tools/test_math_tool.py"""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("math_tool", HERE / "math.py")
math_tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(math_tool)


class BenchDataDir(unittest.TestCase):
    def test_no_folder_given_means_no_default_path(self):
        self.assertIsNone(math_tool.bench_data_dir(["--quiet-machine", "--large"], {}))
        self.assertIsNone(math_tool.bench_data_dir(["--large"], {"MATH_BENCH_DIR": "  "}))

    def test_the_flag_wins_over_the_environment(self):
        got = math_tool.bench_data_dir(["--large", "--data-dir", "bench-data"], {"MATH_BENCH_DIR": "other"})
        self.assertEqual(got, Path("bench-data").resolve())

    def test_the_environment_names_the_folder(self):
        self.assertEqual(math_tool.bench_data_dir(["--large"], {"MATH_BENCH_DIR": "named"}), Path("named").resolve())

    def test_large_without_a_folder_is_refused_before_any_build(self):
        import os
        saved = os.environ.pop("MATH_BENCH_DIR", None)
        try:
            self.assertEqual(math_tool.bench(["--quiet-machine", "--large"]), 2)
        finally:
            if saved is not None:
                os.environ["MATH_BENCH_DIR"] = saved

    def test_the_tool_names_no_home_folder(self):
        text = (HERE / "math.py").read_text(encoding="utf-8")
        self.assertNotIn("Path.home()", text)
        self.assertNotIn("bench-scratch", text)


if __name__ == "__main__":
    unittest.main()
