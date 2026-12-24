"""Benchmark CUDA vs C99 free-space point-dipole illumination in the same ADDA exe.

Uses -beam dipole, -int poi, no substrate, no Cpr, and disables all unrelated
GPU paths. Checks every complex IncBeam-X/Y component and CrossSec-X/Y before
reporting CPU/CUDA speedup. Alternates run order on successive repetitions to
reduce warm-up and drift bias. Results are written incrementally and existing
campaigns are never overwritten.

Requires the J8 CUDA point-dipole backend and frontend opt-in flag.
Example:
  python -B tests/bench_dipole_illumination_cuda.py --exe \
    build_farfield_cuda_debug/bin/adda_cuda.exe \
    --results tests/results_dipole_benchmark_v1
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import statistics

from validate_dipole_illumination_cuda import (
    ROOT, compare_beam, compare_cross, one_run,
)


BEAM_TIMING = re.compile(
    r"^\s*incident beam:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
    re.MULTILINE,
)


def incident_beam_seconds(logpath: Path) -> float | None:
    text = logpath.read_text(encoding="utf-8", errors="replace")
    values = [float(x) for x in BEAM_TIMING.findall(text)]
    return sum(values) if values else None


def median(items: list[float | None]) -> float | None:
    found = [float(x) for x in items if x is not None]
    return statistics.median(found) if found else None


def ratio(old: float | None, new: float | None) -> float | None:
    if old is None or new is None or new <= 0:
        return None
    return old / new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--grid", type=int, nargs="+", default=[16, 32, 48, 96])
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()
    if (not args.grid or len(set(args.grid)) != len(args.grid)
            or any(x < 8 or x > 128 for x in args.grid)):
        ap.error("--grid values must be unique integers between 8 and 128")
    if args.repeat < 1:
        ap.error("--repeat must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be finite and positive")

    exe = args.exe.resolve(strict=True)
    single = "single" in exe.stem or exe.stem == "adda_low_mem"
    dest = args.results.resolve() / exe.stem
    if dest.exists():
        raise FileExistsError(f"Refusing benchmark overwrite: {dest}")
    dest.mkdir(parents=True)
    summary = {
        "purpose": "Point-dipole C99 vs CUDA opt-in",
        "executable": str(exe),
        "precision": "FP32" if single else "FP64",
        "configuration": {
            "grid": args.grid, "repeat": args.repeat,
            "other_cuda_features": "off",
            "beam": "dipole", "interaction": "poi",
        },
        "records": [],
    }

    for n in args.grid:
        case = dest / f"dipole_sphere_{n}"
        case.mkdir(exist_ok=False)
        flags = (
            "-grid", str(n), "-shape", "sphere",
            "-beam_center", "0.2", "-0.3", "0.7",
            "-prop", "1", "2", "3",
        )
        trials = []
        for rep in range(args.repeat):
            trial = case / f"repeat_{rep}"
            trial.mkdir(exist_ok=False)
            order = ("0", "1") if rep % 2 == 0 else ("1", "0")
            observations = {}
            for mode in order:
                print("DIPOLE_BENCH_RUN", exe.name, n, rep, mode, flush=True)
                details = one_run(exe, trial, mode, flags, args.timeout)
                details["incident_beam_s"] = incident_beam_seconds(
                    Path(details["log"])
                )
                observations[mode] = details
            comparisons = {}
            for pol in ("X", "Y"):
                comparisons["IncBeam-" + pol] = compare_beam(
                    trial / "0" / ("IncBeam-" + pol),
                    trial / "1" / ("IncBeam-" + pol), single,
                )
                comparisons["CrossSec-" + pol] = compare_cross(
                    trial / "0" / ("CrossSec-" + pol),
                    trial / "1" / ("CrossSec-" + pol), single,
                )
            passed = all(x["passed"] for x in comparisons.values())
            trials.append({
                "repeat": rep, "cpu": observations["0"],
                "gpu": observations["1"],
                "metrics": comparisons, "passed": passed,
            })
            # Publish even on failure, preserving useful diagnostic evidence.
            (dest / "summary.json").write_text(
                json.dumps(summary | {
                    "in_progress": {
                        "grid": n, "repetition": rep,
                        "measurements": trials,
                    },
                }, indent=2), encoding="utf-8",
            )
            if not passed:
                raise AssertionError(
                    f"Point-dipole benchmark output mismatch: {exe.name}/{n}/{rep}"
                )

        old_wall = median([r["cpu"]["wall_s"] for r in trials])
        new_wall = median([r["gpu"]["wall_s"] for r in trials])
        old_beam = median([r["cpu"]["incident_beam_s"] for r in trials])
        new_beam = median([r["gpu"]["incident_beam_s"] for r in trials])
        row = {
            "grid": n, "measurements": trials,
            "passed": True, "cpu_wall_median_s": old_wall,
            "gpu_wall_median_s": new_wall,
            "wall_speedup": ratio(old_wall, new_wall),
            "cpu_incident_beam_median_s": old_beam,
            "gpu_incident_beam_median_s": new_beam,
            "incident_beam_speedup": ratio(old_beam, new_beam),
        }
        summary["records"].append(row)
        (dest / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("DIPOLE_BENCH_RESULT", n, "PASS", row["passed"],
              "wall_speedup", row["wall_speedup"],
              "incident_speedup", row["incident_beam_speedup"], flush=True)
    print("DIPOLE_BENCH_ALL_PASS", len(summary["records"]), flush=True)


if __name__ == "__main__":
    main()
