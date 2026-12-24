"""Measure legacy and 3-component-batched FFT Z on CUDA SLICE/LOW_MEM.

Uses the immutable pre-change split executables/DLLs and current split DLLs,
with exactly the same flags, GPU, solver, numerical data and scattering
quantities. Reports host wall, ADDA wall, MatVec processor time and iteration
count; validates every CrossSec, amplitude and Mueller matrix after each pair.
Measurements are paired, order-reversed across repetitions, and explicitly
separate structural change (six -> two cuFFT-Z launches per MatVec) from the
observed wall-time speedup, which may be small or even negative.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from validate_fft_z_batched_cuda import (
    ROOT, LEGACY, VARIANTS, compare_outputs, run,
)


def measured_matvec(result):
    times = result.get("matvec_seconds_per_solution", [])
    # ADDA's first "matvec products:" timing is the aggregate for one
    # solution, whereas subsequent entries are nested iteration subtotals.
    return times[0] if times else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--grid", nargs="+", type=int, default=(48, 64, 96))
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--variants", nargs="+",
                        choices=[v[0] for v in VARIANTS],
                        default=[v[0] for v in VARIANTS])
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if (args.repeat < 1 or not args.grid or len(set(args.grid)) != len(args.grid)
            or any(n < 8 or n > 128 for n in args.grid)):
        parser.error("--repeat must be positive and grid must be unique between 8 and 128")
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be finite and positive")
    legacy = (LEGACY / "split").resolve(strict=True)
    candidate = (ROOT / "build_farfield_cuda_debug/bin").resolve(strict=True)
    result_root = args.results.resolve()
    if result_root.exists():
        raise FileExistsError(f"Benchmark already exists: {result_root}")
    result_root.mkdir(parents=True)
    records = []
    run_meta = {"schema": 1,
                "purpose": "CUDA SLICE/LOW_MEM old-vs-batched-Z",
                "old_bin_dir": str(legacy), "new_bin_dir": str(candidate),
                "configuration": {"grid": args.grid, "repeat": args.repeat,
                                  "variants": args.variants},
                "records": records}
    variants = {name: single for name, single in VARIANTS}
    for exe_name in args.variants:
        is_single = variants[exe_name]
        for grid in args.grid:
            label = f"{exe_name.removesuffix('.exe')}/sphere_{grid}"
            folder = result_root / label
            folder.mkdir(parents=True, exist_ok=False)
            options = ["-grid", str(grid), "-shape", "sphere",
                       "-m", "1.5", "0.1"]
            timings = []
            for rep in range(args.repeat):
                directory = folder / f"rep_{rep}"
                directory.mkdir(parents=True, exist_ok=False)
                # Reverse execution order on alternating repetitions.
                ordering = ("old", "new") if rep % 2 == 0 else ("new", "old")
                observations = {}
                for mode in ordering:
                    exe = (legacy if mode == "old" else candidate) / exe_name
                    kernels = (LEGACY / "kernels" if mode == "old"
                               else ROOT / "cuda-backend/kernels")
                    print("FFT_Z_BENCH", exe_name, grid, rep, mode, flush=True)
                    observations[mode] = run(exe, kernels, options,
                                             directory / mode, args.timeout)
                compared = compare_outputs(directory / "old",
                                           directory / "new", is_single)
                if not all(item["passed"] for item in compared.values()):
                    raise AssertionError(f"FFT-Z output parity failed: {label}/{rep}")
                if (abs(observations["old"]["matvec_count"] -
                        observations["new"]["matvec_count"]) > 8):
                    raise AssertionError(f"FFT-Z solver MatVec counts diverged: {label}/{rep}")
                result = {"repeat": rep, "old": observations["old"],
                          "new": observations["new"], "numerical": compared,
                          "passed": True}
                timings.append(result)
                records.append({"executable": exe_name, "grid": grid,
                                "single": is_single, "measurements": timings.copy(),
                                "passed": True})
                (result_root / "summary.json").write_text(
                    json.dumps(run_meta, indent=2, ensure_ascii=False),
                    encoding="utf-8")
                records.pop()
            def metric(mode, field):
                values = [float(m[mode][field]) for m in timings
                          if m[mode].get(field) is not None]
                return statistics.median(values) if values else None
            old_matvec = [measured_matvec(m["old"]) for m in timings]
            new_matvec = [measured_matvec(m["new"]) for m in timings]
            old_matvec = [x for x in old_matvec if x is not None]
            new_matvec = [x for x in new_matvec if x is not None]
            m_old = statistics.median(old_matvec) if old_matvec else None
            m_new = statistics.median(new_matvec) if new_matvec else None
            old_wall, new_wall = (metric("old", "elapsed_wall_s"),
                                  metric("new", "elapsed_wall_s"))
            row = {"executable": exe_name, "grid": grid, "single": is_single,
                   "measurements": timings, "passed": True,
                   "old_wall_median_s": old_wall,
                   "new_wall_median_s": new_wall,
                   "wall_speedup": old_wall/new_wall if new_wall else None,
                   "old_matvec_median_s": m_old,
                   "new_matvec_median_s": m_new,
                   "matvec_speedup": m_old/m_new if m_new else None}
            records.append(row)
            (result_root / "summary.json").write_text(
                json.dumps(run_meta, indent=2, ensure_ascii=False),
                encoding="utf-8")
            print("FFT_Z_BENCH_RESULT", exe_name, grid,
                  "wall", round(old_wall, 4), round(new_wall, 4),
                  "matvec", m_old, m_new, "PASS", flush=True)
    print("FFT_Z_BENCH_ALL_PASS", len(records), flush=True)


if __name__ == "__main__":
    main()
