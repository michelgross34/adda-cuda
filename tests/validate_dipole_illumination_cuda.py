"""Compare historical C99 and optional CUDA point-dipole illumination.

For each case, run the SAME ADDA executable with only
ADDA_CUDA_ILLUMINATION_DIPOLE switched 0 -> 1. The geometry, physical
interaction (poi), solver, other CUDA options and output format are unchanged.
Compare all 10 numeric columns of IncBeam-X/Y for every dipole, CrossSec-X/Y,
solver status and backend route markers. Never overwrite an old campaign.

Requires a compiled backend with the J8 point-dipole C ABI and opt-in route.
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
GPU_FLAGS_OFF = (
    "ADDA_CUDA_GREEN_FUSED",
    "ADDA_CUDA_GREEN_POINT",
    "ADDA_CUDA_GREEN_FFT",
    "ADDA_CUDA_ILLUMINATION",
    "ADDA_CUDA_ILLUMINATION_GAUSSIAN",
    "ADDA_CUDA_FARFIELD",
    "ADDA_CUDA_CROSSSECTIONS",
    "ADDA_CUDA_FORCE",
)
MARKER = re.compile(r"Incident field backend:\s*CUDA[^\r\n]*\bdipole\b",
                    re.IGNORECASE)
FIELD = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)\s*$",
    re.MULTILINE,
)
REQUIRED = {"Cext", "Qext", "Cabs", "Qabs"}
CASES = (
    ("sphere8_oblique", (
        "-grid", "8", "-shape", "sphere",
        "-beam_center", "0.2", "-0.3", "0.7",
        "-prop", "1", "2", "3",
    )),
    ("ellipsoid12_offset", (
        "-grid", "12", "-shape", "ellipsoid", "0.8", "1.2",
        "-beam_center", "-0.35", "0.12", "0.55",
        "-prop", "-1", "2", "1",
    )),
)


def beam_table(path: Path) -> list[list[float]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith("x y z "):
        raise ValueError(f"Malformed IncBeam header: {path}")
    rows = [list(map(float, line.split())) for line in lines[1:] if line.strip()]
    if not rows or any(len(row) != 10 for row in rows):
        raise ValueError(f"Malformed 10-column IncBeam table: {path}")
    if not all(math.isfinite(x) for row in rows for x in row):
        raise ValueError(f"Non-finite incident beam: {path}")
    return rows


def cross_sections(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(path)
    fields = {key: float(value) for key, value in FIELD.findall(
        path.read_text(encoding="utf-8", errors="replace")
    )}
    if not REQUIRED.issubset(fields):
        raise ValueError(f"Required fields missing in {path}: {REQUIRED - fields.keys()}")
    if not all(math.isfinite(x) for x in fields.values()):
        raise ValueError(f"Non-finite CrossSec: {path}")
    return fields


def compare_beam(cpu: Path, gpu: Path, single: bool) -> dict[str, object]:
    a, b = beam_table(cpu), beam_table(gpu)
    if len(a) != len(b):
        raise AssertionError(f"Different number of dipoles: {cpu}, {gpu}")
    metrics = []
    for j in range(10):
        diffs = [abs(x[j] - y[j]) for x, y in zip(a, b)]
        absolute = max(diffs)
        scale = max(max(abs(x[j]), abs(y[j])) for x, y in zip(a, b))
        normalized = absolute / max(scale, 1e-20)
        tolerance = 3e-4 if single else 3e-6
        abs_floor = ((1e-8 if single else 1e-10) if j < 3 else
                     (2e-6 if single else 2e-10))
        metrics.append({
            "column": j, "max_abs": absolute,
            "normalized_linf": normalized, "relative_tol": tolerance,
            "absolute_floor": abs_floor,
            "passed": normalized <= tolerance or absolute <= abs_floor,
        })
    return {
        "dipoles": len(a), "columns": metrics,
        "passed": all(x["passed"] for x in metrics),
    }


def compare_cross(cpu: Path, gpu: Path, single: bool) -> dict[str, object]:
    a, b = cross_sections(cpu), cross_sections(gpu)
    if a.keys() != b.keys():
        raise AssertionError("CrossSec keys differ between CPU and CUDA")
    tol_rel, tol_abs = ((3e-4, 2e-6) if single else (3e-6, 2e-10))
    metrics = {}
    for key in a:
        delta = abs(a[key] - b[key])
        rel = delta / max(abs(a[key]), abs(b[key]), 1e-12)
        metrics[key] = {
            "cpu": a[key], "gpu": b[key],
            "max_abs": delta, "normalized_linf": rel,
            "relative_tol": tol_rel, "absolute_floor": tol_abs,
            "passed": rel <= tol_rel or delta <= tol_abs,
        }
    return {
        "fields": metrics,
        "passed": all(x["passed"] for x in metrics.values()),
    }


def one_run(exe: Path, case: Path, mode: str, flags: tuple[str, ...],
            timeout: float) -> dict[str, object]:
    output = case / mode
    if output.exists():
        raise FileExistsError(f"Refusing overwrite: {output}")
    env = os.environ.copy()
    env.update({name: "0" for name in GPU_FLAGS_OFF})
    env["ADDA_CUDA_ILLUMINATION_DIPOLE"] = mode
    env["PATH"] = os.pathsep.join((
        str(exe.parent), str(ROOT / "cuda-backend/kernels"),
        str(ROOT / "cuda-backend/release"),
        str(ROOT.parent / "if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin", env.get("PATH", ""),
    ))
    cmd = [
        str(exe), "-beam", "dipole",
        "-m", "1.5", "0.1", "-eps", "4", "-iter", "bcgs2",
        "-int", "poi", "-pol", "ldr", "-sym", "no",
        "-scat_matr", "none", "-store_beam",
        *flags, "-dir", str(output),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=case, env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )
    wall = time.perf_counter() - t0
    (case / f"{mode}.stdout.txt").write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ADDA dipole {exe.name}/{case.name}/{mode} rc={proc.returncode}: "
            f"{(proc.stdout + proc.stderr)[-3500:]}"
        )
    logpath = output / "log"
    if not logpath.is_file():
        raise FileNotFoundError(logpath)
    log = logpath.read_text(encoding="utf-8", errors="replace")
    markers = len(MARKER.findall(log))
    if mode == "0" and markers:
        raise AssertionError(f"CPU opt-out unexpectedly used CUDA: {logpath}")
    if mode == "1" and markers != 2:
        raise AssertionError(
            f"GPU dipole route must run for X/Y polarizations: "
            f"expected 2 markers, found {markers} in {logpath}"
        )
    return {
        "command": cmd, "wall_s": wall, "route_markers": markers,
        "log": str(logpath),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be positive and finite")
    exe = args.exe.resolve(strict=True)
    single = "single" in exe.stem or exe.stem == "adda_low_mem"
    dest = args.results.resolve() / exe.stem
    if dest.exists():
        raise FileExistsError(f"Results exist: {dest}")
    dest.mkdir(parents=True)
    summary: dict[str, object] = {
        "executable": str(exe), "precision": "FP32" if single else "FP64",
        "cases": [],
    }
    for label, flags in CASES[:1 if args.quick else 2]:
        case = dest / label
        case.mkdir(exist_ok=False)
        print("DIPOLE_CASE", exe.name, label, flush=True)
        cpu = one_run(exe, case, "0", flags, args.timeout)
        gpu = one_run(exe, case, "1", flags, args.timeout)
        comparisons: dict[str, dict[str, object]] = {}
        for pol in ("X", "Y"):
            comparisons["IncBeam-" + pol] = compare_beam(
                case / "0" / ("IncBeam-" + pol),
                case / "1" / ("IncBeam-" + pol), single,
            )
            comparisons["CrossSec-" + pol] = compare_cross(
                case / "0" / ("CrossSec-" + pol),
                case / "1" / ("CrossSec-" + pol), single,
            )
        passed = all(x["passed"] for x in comparisons.values())
        row = {
            "case": label, "cpu": cpu, "gpu": gpu,
            "metrics": comparisons, "passed": passed,
        }
        summary["cases"].append(row)
        (dest / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("DIPOLE_INTEGRATED", exe.name, label, "PASS", passed, flush=True)
        if not passed:
            raise AssertionError(f"Dipole CPU/GPU discrepancy: {exe.name}/{label}")
    print("DIPOLE_INTEGRATED_ALL_PASS", exe.name, len(summary["cases"]), flush=True)


if __name__ == "__main__":
    main()
