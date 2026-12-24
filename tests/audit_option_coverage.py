#!/usr/bin/env python3
"""Audit real ADDA CLI option coverage against the pinned official source.

This static inventory does NOT claim execution. Its `observed` entries are
grounded exclusively in completed independent reference-vs-CUDA results.json.
Run from any working directory; no repository/build/result is modified.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OPTION_RE = re.compile(r"\{PAR\(([A-Za-z_][A-Za-z_0-9]*)\),")
REFERENCE = ROOT / "adda-8f550a7/src/param.c"
CUDA = ROOT / "src/param.c"
DEFAULT_MANIFESTS = (
    "tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json",
    "tests/results_validation_cuda_ocl_official_8f550a7_full_fortran_reconciled_20261115/results.json",
    "tests/results_validation_cuda_ocl_official_8f550a7_combined_split_20261115/results.json",
    "tests/results_validation_cuda_ocl_official_8f550a7_combined_force_split_20261115/results.json",
    "tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json",
    "tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json",
    "tests/results_validation_cuda_ocl_official_options_checkpoint_single_20261115/results.json",
)
OFFICIAL_SHA = "8f550a7786bd4cff5abf3cb2f2180690a08e1157"


def options(path: Path) -> set[str]:
    return set(OPTION_RE.findall(path.read_text(encoding="utf-8", errors="replace")))


def extract_flags(tokens: list[str], supported: set[str]) -> set[str]:
    # Negative numeric parameters are not CLI options; e.g. -0.3, -1.
    return {x[1:] for x in tokens if x.startswith("-") and x[1:] in supported}


def analyze(paths: list[Path]) -> dict:
    ref, cuda = options(REFERENCE), options(CUDA)
    universe = ref | cuda
    executed = defaultdict(list)
    all_scenarios = set()
    loaded = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if payload["opencl_reference_provenance"]["upstream_commit"] != OFFICIAL_SHA:
            raise ValueError(f"Unpinned official reference: {path}")
        cases = payload.get("cases", [])
        for case in cases:
            flags = extract_flags(case.get("resolved_flags", case.get("args", [])), universe)
            for variant, comparison in case.get("comparisons", {}).items():
                if comparison.get("status") != "PASS":
                    continue
                reference = case["runs"].get("ocl", {})
                candidate = case["runs"].get(variant, {})
                # Both engines must be proven and have produced data, never
                # merely declared as supported or deliberately skipped.
                if not (reference.get("gpu_verified") and candidate.get("gpu_verified")
                        and reference.get("status") == candidate.get("status") == "PASS"):
                    continue
                # The runner always appends a unique -dir to both actual
                # commands, even though it must never appear in case.flags.
                # Record this only if it is present in both executed calls.
                if ("-dir" in reference.get("command", []) and
                        "-dir" in candidate.get("command", [])):
                    flags.add("dir")
                for flag in flags:
                    executed[flag].append({"campaign": str(path.relative_to(ROOT)),
                                           "case": case["id"], "cuda_variant": variant})
            all_scenarios.add((str(path), case["id"]))
        loaded.append({"path": str(path), "cases": len(cases)})
    result = []
    for key in sorted(universe, key=str.lower):
        samples = executed.get(key, [])
        official = key in ref
        build_specific = ("official_only" if official and key not in cuda else
                          "cuda_only" if not official else "common_source_option")
        kind = ("metadata_or_output_control" if key in {"h", "V", "dir", "so_buf", "test"} else
                "official_opencl_device_selector" if key == "gpu" else
                "cuda_extension_not_in_official" if not official else "scientific_or_run_option")
        result.append({"option": "-" + key,
                       "source_availability": build_specific,
                       "classification": kind,
                       "numerical_pass_comparison_count": len(samples),
                       "validated_at_least_once": bool(samples),
                       "evidence": samples[:4]})
    return {"official_commit": OFFICIAL_SHA,
            "official_option_count": len(ref), "cuda_option_count": len(cuda),
            "shared_option_count": len(ref & cuda),
            "observed_independent_campaigns": loaded,
            "distinct_scenarios_inspected": len(all_scenarios),
            "options": result,
            "summary": {
                "official_options_with_independent_numeric_PASS": sum(
                    x["validated_at_least_once"] and x["option"][1:] in ref for x in result),
                "official_options_without_independent_numeric_PASS": sorted(
                    x["option"] for x in result
                    if x["option"][1:] in ref and not x["validated_at_least_once"]),
                "cuda_only_options": sorted("-" + x for x in cuda - ref),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Optional new JSON audit file (no overwrite)")
    parser.add_argument("--manifest", action="append", type=Path,
                        help="Additional independent results.json (repeat)")
    args = parser.parse_args()
    files = [ROOT / name for name in DEFAULT_MANIFESTS]
    files.extend(args.manifest or [])
    output = analyze(files)
    summary = output["summary"]
    print("OFFICIAL_OPTIONS", output["official_option_count"])
    print("COMMON_SOURCE_OPTIONS", output["shared_option_count"])
    print("OFFICIAL_NUMERICALLY_EXERCISED_OPTIONS", summary["official_options_with_independent_numeric_PASS"])
    print("NOT_YET_EXERCISED", " ".join(summary["official_options_without_independent_numeric_PASS"]))
    print("CUDA_ONLY", " ".join(summary["cuda_only_options"]))
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        with args.results.open("x", encoding="utf-8") as dest:
            json.dump(output, dest, indent=2, ensure_ascii=False)
            dest.write("\n")
        print("AUDIT_JSON", args.results.resolve())


if __name__ == "__main__":
    main()
