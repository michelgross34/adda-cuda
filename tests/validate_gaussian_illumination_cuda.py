"""Validate all three Gaussian incident-field CUDA ports against original C99.

For each case, the SAME ADDA executable is run with
ADDA_CUDA_ILLUMINATION_GAUSSIAN=0 then =1. Compare every complex value of
IncBeam-X/Y, the full scalar cross sections, logs, and solver outcomes.
The original CPU branch is never altered; results directories are immutable.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SCALAR = re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*([-+0-9.eE]+)\s*$", re.M)
MARKER = "Incident field backend: CUDA (Gaussian beam, model "
MODELS = (("lminus", 1), ("davis3", 3), ("barton5", 5))
VARIANTS = (
    ("centered8", ["-grid", "8", "-beam_center", "0", "0", "0"]),
    ("oblique12", ["-grid", "12", "-beam_center", "0.2", "-0.3", "0.7",
                   "-prop", "1", "2", "3"]),
)
ALL_GPU_OFF = (
    "ADDA_CUDA_GREEN_FUSED", "ADDA_CUDA_GREEN_POINT", "ADDA_CUDA_GREEN_FFT",
    "ADDA_CUDA_ILLUMINATION", "ADDA_CUDA_FARFIELD",
    "ADDA_CUDA_CROSSSECTIONS", "ADDA_CUDA_FORCE",
)


def numeric_table(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith("x y z "):
        raise ValueError(f"Malformed incident beam header: {path}")
    rows = [list(map(float, line.split())) for line in lines[1:] if line.strip()]
    if not rows or any(len(row) != 10 for row in rows):
        raise ValueError(f"Malformed incident beam numeric columns: {path}")
    if not all(math.isfinite(x) for row in rows for x in row):
        raise ValueError(f"Nonfinite incident beam value in {path}")
    return rows


def compare_table(a: Path, b: Path, single: bool):
    left, right = numeric_table(a), numeric_table(b)
    if len(left) != len(right):
        raise AssertionError(f"Different beam row count: {len(left)}, {len(right)}")
    metrics = []
    for col in range(10):
        pairs = [(x[col], y[col]) for x, y in zip(left, right)]
        absolute = max(abs(x-y) for x, y in pairs)
        scale = max(max(abs(x), abs(y)) for x, y in pairs)
        threshold = 3e-4 if single else 3e-6
        # Coordinate columns have independent tighter absolute criteria.
        tol_abs = (1e-8 if single else 1e-10) if col < 3 else (
            2e-6 if single else 2e-10)
        relative = absolute / max(scale, 1e-20)
        metrics.append({
            "column": col, "absolute": absolute, "scale": scale,
            "normalized_linf": relative, "threshold": threshold,
            "absolute_floor": tol_abs,
            "passed": relative <= threshold or absolute <= tol_abs,
        })
    return {"rows": len(left), "columns": metrics,
            "passed": all(m["passed"] for m in metrics)}


def compare_cross(a: Path, b: Path, single: bool):
    def values(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        return {label: float(value) for label, value in SCALAR.findall(
            path.read_text(encoding="utf-8", errors="replace"))}
    left, right = values(a), values(b)
    if not left or left.keys() != right.keys():
        raise ValueError(f"Invalid CrossSec fields in {a} / {b}")
    required = {"Cext", "Qext", "Cabs", "Qabs"}
    if not required.issubset(left):
        raise ValueError(f"Missing required CrossSec fields {required-left.keys()} in {a}")
    results = {}
    for key in left:
        x, y = left[key], right[key]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Nonfinite CrossSec {key}")
        diff = abs(x-y)
        scale = max(abs(x), abs(y), 1e-12)
        tol = 3e-4 if single else 3e-6
        results[key] = {"cpu": x, "gpu": y, "absolute": diff,
                        "relative": diff/scale,
                        "passed": diff/scale <= tol or
                        diff <= (2e-6 if single else 2e-10)}
    return results


def run(exe, flags, case, mode, model_number, timeout):
    dest = case / mode
    if dest.exists():
        raise FileExistsError(f"Refuse overwrite: {dest}")
    env = os.environ.copy()
    env.update({key: "0" for key in ALL_GPU_OFF})
    env["ADDA_CUDA_ILLUMINATION_GAUSSIAN"] = mode
    env["PATH"] = os.pathsep.join((
        str(exe.parent), str(ROOT / "cuda-backend/kernels"),
        str(ROOT / "cuda-backend/release"),
        str(ROOT.parent / "if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin", env.get("PATH", "")))
    cmd = [str(exe), "-shape", "sphere", "-m", "1.5", "0.1",
           "-eps", "4", "-iter", "bcgs2", "-int", "poi", "-pol", "ldr",
           "-sym", "no", "-scat_matr", "none", "-store_beam",
           *flags, "-dir", str(dest)]
    start = time.perf_counter()
    out = subprocess.run(cmd, cwd=case, env=env, capture_output=True,
                         encoding="utf-8", errors="replace", timeout=timeout)
    elapsed = time.perf_counter() - start
    (case / f"{mode}.stdout.txt").write_text(
        out.stdout + "\n" + out.stderr, encoding="utf-8")
    if out.returncode:
        raise RuntimeError(f"{exe.name}/{case.name}/{mode} rc={out.returncode}: "
                           f"{(out.stdout+out.stderr)[-3500:]}")
    log = (dest / "log").read_text(encoding="utf-8", errors="replace")
    marker = f"{MARKER}{model_number})."
    expected_markers = 2 if mode == "1" else 0
    if log.count(marker) != expected_markers:
        raise AssertionError(f"Incorrect Gaussian route markers: {mode}/{marker}")
    return {"wall_s": elapsed, "command": cmd,
            "gaussian_markers": log.count(marker)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--quick", action="store_true",
                    help="Centered sphere8 for all three Gaussian models only")
    args = ap.parse_args()
    exe = args.exe.resolve(strict=True)
    single = ("single" in exe.stem or exe.stem == "adda_low_mem")
    dest = args.results.resolve() / exe.stem
    dest.mkdir(parents=True, exist_ok=True)
    summary = {"executable": str(exe), "single": single, "cases": []}
    for beam, model in MODELS:
        for variant, geometry in VARIANTS[:1 if args.quick else 2]:
            label = f"{beam}_{variant}"
            case = dest / label
            if case.exists():
                raise FileExistsError(f"Refuse overwrite: {case}")
            case.mkdir()
            opts = [*geometry, "-beam", beam, "4"]
            print("GAUSSIAN_CASE", exe.name, label, flush=True)
            cpu = run(exe, opts, case, "0", model, args.timeout)
            gpu = run(exe, opts, case, "1", model, args.timeout)
            checks = {}
            for pol in ("X", "Y"):
                checks[f"IncBeam-{pol}"] = compare_table(
                    case / "0" / f"IncBeam-{pol}",
                    case / "1" / f"IncBeam-{pol}", single)
                checks[f"CrossSec-{pol}"] = compare_cross(
                    case / "0" / f"CrossSec-{pol}",
                    case / "1" / f"CrossSec-{pol}", single)
            passed = all(v["passed"] if "passed" in v else
                         all(x["passed"] for x in v.values())
                         for v in checks.values())
            summary["cases"].append({"beam": beam, "variant": variant,
                                     "model_number": model, "cpu": cpu,
                                     "gpu": gpu, "metrics": checks,
                                     "passed": passed})
            (dest / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
            print("GAUSSIAN_RESULT", label, "PASS", passed,
                  "CPU", round(cpu["wall_s"], 4),
                  "GPU", round(gpu["wall_s"], 4), flush=True)
            if not passed:
                raise AssertionError(f"Gaussian numeric mismatch: {label}")
    print("GAUSSIAN_ALL_PASS", exe.name, len(summary["cases"]), flush=True)


if __name__ == "__main__":
    main()
