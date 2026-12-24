#!/usr/bin/env python3
"""Merge verified option cases into a new CPU gcov exercise suite.

This is code-path instrumentation, NOT another scientific CUDA/OpenCL PASS.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ("tests/validation_cases.json", None),
    ("tests/validation_option_coverage_20261115.json",
     "tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json"),
    ("tests/validation_option_corrections_20261115.json",
     "tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json"),
    ("tests/validation_option_granul_20261115.json", None),
]
DEST = ROOT / "tests/validation_c99_coverage_20261115.json"


def main():
    final = None
    all_cases = []
    for index, (spec, results) in enumerate(RUNS):
        item = json.loads((ROOT / spec).read_text(encoding="utf-8-sig"))
        if final is None:
            final = copy.deepcopy({key: value for key, value in item.items() if key != "cases"})
        good = None
        if results:
            observed = json.loads((ROOT / results).read_text(encoding="utf-8"))
            good = {c["id"] for c in observed["cases"]
                    if all(r["status"] == "PASS" for r in c["comparisons"].values())}
        for case in item["cases"]:
            if index == 0 and case["tier"] != "Smoke":
                continue
            if good is not None and case["id"] not in good:
                continue
            # NO_FORTRAN CPU build, so IGT's Fortran integration unavailable.
            if case["id"] == "option_interaction_igt":
                continue
            all_cases.append(copy.deepcopy(case))
    final["suite_id"] = "adda_c99_gcov_options_extended_20261115"
    final["purpose"] = "Coverage instrumentation of C99 with valid scenario inputs"
    final["cases"] = all_cases
    with DEST.open("x", encoding="utf-8") as output:
        json.dump(final, output, indent=2, ensure_ascii=False)
        output.write("\n")
    print("GENERATED", DEST, "CASES", len(all_cases))


if __name__ == "__main__":
    main()
