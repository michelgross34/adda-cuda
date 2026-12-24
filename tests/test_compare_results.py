#!/usr/bin/env python3
"""Independent unit tests for the OpenCL/CUDA validation comparator."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

from compare_results import (
    check_solver_status, compare_numbers, compare_output, extract_log_metrics,
    norm_tolerance, parse_cross, parse_table, report_markdown,
)


class ComparatorUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="adda_cuda_ocl_unittest_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_cross_sections_scalar_and_vector(self):
        path = self.write("CrossSec-X",
                          "Cext = 13.02379255\nQext = 1.4\n"
                          "Cabs = 5.010340707\nQabs = 0.554\n"
                          "Cpr = (0.000001, -0.000001, 8.1139)\n")
        parsed = parse_cross(path)
        self.assertEqual(parsed["Cpr"], [0.000001, -0.000001, 8.1139])
        self.assertEqual(len(parsed), 5)

    def test_reject_cross_duplicates(self):
        path = self.write("duplicate", "Cext=1\nCabs=2\nQext=3\n"
                         "Qabs=4\nCext=1\n")
        with self.assertRaises(ValueError):
            parse_cross(path)

    def test_reject_incomplete_cross(self):
        path = self.write("missing", "Cext=1\nCabs=2\n")
        with self.assertRaises(ValueError):
            parse_cross(path)

    def test_table_dimensions(self):
        path = self.write("ampl", "theta phi re im\n"
                         "0 0 1 0\n20 50 0.5 -0.4\n")
        h, values = parse_table(path)
        self.assertEqual(h, ("theta", "phi", "re", "im"))
        self.assertEqual(len(values), 2)
        self.assertEqual(values[-1][-1], -0.4)

    def test_reject_nonfinite_table(self):
        path = self.write("badmatrix", "x y z\n0 1 nan\n")
        with self.assertRaises(ValueError):
            parse_table(path)

    def test_reject_table_truncation(self):
        old = self.write("old", "x y z\n0 1 2\n0 2 3\n")
        new = self.write("new", "x y z\n0 1 2\n")
        result = compare_output("IntField-X", old, new, 1e-5, 1e-9)
        self.assertFalse(result["passed"])
        self.assertIn("Number of rows differs", result["reason"])

    def test_zero_components_use_global_floor(self):
        a, b = [100.0, 0.0], [100.0, 1e-5]
        result = compare_numbers(a, b, rtol=1e-6, atol=1e-9)
        self.assertTrue(result["passed"])
        self.assertLess(result["normalized_linf"], 1e-6)

    def test_significant_difference_detected(self):
        result = compare_numbers([100.0, 0.0], [80.0, 2.0],
                                 rtol=1e-4, atol=1e-8)
        self.assertFalse(result["passed"])
        self.assertGreater(result["normalized_linf"], 0.1)

    def test_matrix_complex_numeric_difference(self):
        old = self.write("matrixref", "x y z re im\n"
                         "0 0 0 100 0\n1 0 0 -50 0\n")
        new = self.write("matrixgot", "x y z re im\n"
                         "0 0 0 100.00001 0.000001\n1 0 0 -50 0\n")
        result = compare_output("IntField-Y", old, new, 1e-5, 1e-8)
        self.assertTrue(result["passed"])
        self.assertEqual(result["rows"], 2)
        self.assertTrue(result["global"]["passed"])

    def test_mueller_s11_is_physical_not_coordinate(self):
        old = self.write("mueller_old", "theta s11 s12\n0 366.0 0.1\n")
        new = self.write("mueller_new", "theta s11 s12\n0 366.0004 0.1\n")
        result = compare_output("mueller", old, new, 0.008, 0.0002)
        self.assertTrue(result["passed"])
        self.assertTrue(result["global"]["passed"])

    def test_residuals_and_iterations(self):
        log = ("here we go, calc Y\nRE_000 = 1.0\nRE_001 = 2.0E-5\n"
               "here we go, calc X\nRE_000 = 1.0\n"
               "RE_001 = 3.0E-5\nTotal number of iterations: 4\n"
               "Total number of matrix-vector products: 21\n")
        parsed = extract_log_metrics(log)
        self.assertEqual(parsed["final_residuals"]["Y"], 2e-5)
        self.assertEqual(parsed["final_residuals"]["X"], 3e-5)
        self.assertEqual(parsed["iterations"], 4)
        self.assertEqual(parsed["matvec_count"], 21)
        path = self.write("log", log)
        result = {"status": "PASS", "log_path": str(path)}
        status, reason = check_solver_status(result, {"args": ["-eps", "4"]})
        self.assertEqual((status, reason), ("PASS", ""))

    def test_unconverged_residual_fails(self):
        path = self.write(
            "logbad", "here we go, calc Y\nRE_000 = 1.0\n"
            "RE_001 = 1.5E-2\nTotal number of iterations: 250\n")
        status, reason = check_solver_status(
            {"status": "PASS", "log_path": str(path)},
            {"args": ["-eps", "4"]})
        self.assertEqual(status, "FAIL")
        self.assertIn("exceeds", reason)

    def test_missing_output_cannot_pass(self):
        output = compare_output("RadForce-X", self.root / "notthere",
                                self.root / "also_notthere", 1e-4, 1e-8)
        self.assertFalse(output["passed"])
        self.assertIn("Missing", output["reason"])

    def test_precision_specific_tolerances(self):
        case = {"tolerances": {
            "float64": {"scalar": {"rel": 5e-5, "abs": 2e-8}},
            "float32_or_mixed": {"scalar": {"rel": 4e-3, "abs": 3e-5}},
        }}
        self.assertEqual(norm_tolerance(case, "CrossSec-X",
                                        cuda_name="adda_cuda"), (5e-5, 2e-8))
        self.assertEqual(norm_tolerance(case, "CrossSec-X",
                                        cuda_name="adda_cuda_single"), (4e-3, 3e-5))

    def test_report_has_sections(self):
        manifest = {"created_utc": "2026-11-15T00:00:00Z",
                    "run_dir": "C:/results", "profile": "Smoke",
                    "cases": [{"id": "one", "category": "geometry",
                               "flags": ["-grid", "8"],
                               "runs": {"ocl": {}, "adda_cuda": {}},
                               "comparisons": {"adda_cuda": {
                                   "status": "SKIP", "reason": "no GPU"}}}]}
        text = report_markdown(manifest)
        self.assertIn("Matrice de couverture", text)
        self.assertIn("SKIP", text)
        self.assertIn("one", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
