"""Profile remaining ADDA costs with all validated GPU stages enabled.

Compare the SAME executable with every optional CUDA stage disabled/enabled,
but without -Cpr (the direct radiation-force O(N**2) benchmark is separate).
Retain numeric CrossSec and full angular amplitude/Mueller outputs. Never
overwrite a previous case directory.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
FEATURES = (
    "ADDA_CUDA_GREEN_FUSED", "ADDA_CUDA_ILLUMINATION",
    "ADDA_CUDA_FARFIELD", "ADDA_CUDA_CROSSSECTIONS",
)
OFF = {"ADDA_CUDA_GREEN_POINT": "0", "ADDA_CUDA_GREEN_FFT": "0",
       "ADDA_CUDA_FORCE": "0", "ADDA_CUDA_ILLUMINATION_GAUSSIAN": "0"}
MARKERS = (
    "Green backend: CUDA fused (point dipoles + FFT).",
    "Incident field backend: CUDA",
    "Far-field backend: CUDA",
    "Cross-section backend: CUDA reduction (mode 0).",
)
TIMES = ("Total wall time", "Initialization time", "init Dmatrix",
         "FFT setup", "make particle", "Internal fields",
         "one solution", "matvec products", "Scattered fields",
         "one plane", "one alldir", "Other sc.quantities",
         "Integration", "File I/O")
CROSS = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*([-+0-9.eE]+)\s*$",
    flags=re.MULTILINE)


def module(script: str, modname: str):
    spec = importlib.util.spec_from_file_location(modname, ROOT / "tests" / script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def timings(log: str):
    result = {}
    for key in TIMES:
        matches = re.findall(
            r"^\s*" + re.escape(key) + r":\s*([0-9.]+)\s*$",
            log, flags=re.MULTILINE)
        if matches:
            result[key] = [float(v) for v in matches]
    return result


def scalar_cross(path: Path):
    fields = {key: [float(value)] for key, value in CROSS.findall(
        path.read_text(encoding="utf-8", errors="replace"))}
    if not fields:
        raise ValueError(f"No scalar sections parsed in {path}")
    required = {"Cext", "Cabs", "Qext", "Qabs"}
    if not required.issubset(fields):
        raise ValueError(f"Missing scalar sections {required-fields.keys()} in {path}")
    return fields


def run(exe: Path, flags: list[str], mode: str, case: Path, timeout: int):
    target = case / mode
    if target.exists():
        raise FileExistsError(f"Not overwriting previous output: {target}")
    env = os.environ.copy()
    env.update(OFF)
    env.update({f: mode for f in FEATURES})
    env["PATH"] = os.pathsep.join((
        str(exe.parent), str(ROOT / "cuda-backend/kernels"),
        str(ROOT / "cuda-backend/release"),
        str(ROOT.parent / "if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin", env.get("PATH", ""),
    ))
    cmd = [str(exe), *flags, "-dir", str(target)]
    begin = time.perf_counter()
    proc = subprocess.run(cmd, cwd=case, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          timeout=timeout)
    wall = time.perf_counter() - begin
    (case / f"{mode}.stdout.txt").write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"{exe.name} mode={mode} rc={proc.returncode}: "
                           f"{(proc.stdout + proc.stderr)[-3500:]}")
    log = (target / "log").read_text(encoding="utf-8", errors="replace")
    for marker in MARKERS:
        if (marker in log) != (mode == "1"):
            raise AssertionError(f"marker mismatch for {mode}: {marker}")
    return {"wall_s": wall, "timings_s": timings(log), "command": cmd,
            "warnings": re.findall(r"^.*(?:not converge|WARNING).*?$",
                                   log, flags=re.MULTILINE | re.IGNORECASE)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path,
                    default=ROOT / "build_farfield_cuda_debug/bin/adda_cuda.exe")
    ap.add_argument("--grid", type=int, nargs="+", default=[48, 64],
                    choices=(16, 24, 32, 48, 64, 96))
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    exe = args.exe.resolve(strict=True)
    root = args.results.resolve() / exe.stem
    root.mkdir(parents=True, exist_ok=True)
    force = module("validate_force_cuda.py", "force_valid")
    farfield = module("validate_farfield_cuda.py", "ff_valid")
    single = ("single" in exe.stem or exe.stem == "adda_low_mem")
    rows = []
    for grid in args.grid:
        case = root / f"sphere_{grid}"
        if case.exists():
            raise FileExistsError(f"Case already exists: {case}")
        case.mkdir()
        flags = ["-grid", str(grid), "-shape", "sphere",
                 "-m", "1.5", "0.1", "-eps", "4", "-iter", "bcgs2",
                 "-pol", "rrc", "-sym", "no", "-ntheta", "36",
                 "-scat_matr", "both", "-Csca",
                 "-alldir_inp", str(ROOT / "tests/2exec/adp.dat")]
        print("PROFILE", exe.name, grid, "CPU optional steps", flush=True)
        cpu = run(exe, flags, "0", case, args.timeout)
        print("PROFILE", exe.name, grid, "all GPU optional steps", flush=True)
        gpu = run(exe, flags, "1", case, args.timeout)
        comparisons = {}
        for pol in ("X", "Y"):
            filename = "CrossSec-" + pol
            ref = scalar_cross(case / "0" / filename)
            got = scalar_cross(case / "1" / filename)
            if ref.keys() != got.keys():
                raise AssertionError(f"CrossSec key mismatch {filename}")
            for label in ref:
                comparisons[f"{filename}/{label}"] = force.compare_vectors(
                    [ref[label]], [got[label]], single, "CrossSec")
        for filename in ("ampl", "mueller"):
            comparisons[filename] = farfield.compare_file(
                case / "0" / filename, case / "1" / filename, single)
        failures = []
        for name, comparison in comparisons.items():
            for entry in comparison if isinstance(comparison, list) else [comparison]:
                if not entry.get("passed", entry.get("pass", False)):
                    failures.append((name, entry))
        row = {"grid": grid, "executable": str(exe), "cpu": cpu,
               "gpu": gpu, "comparisons": comparisons, "failures": failures}
        rows.append(row)
        (root / "benchmark.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print("PROFILE_RESULT", grid, "CPU", round(cpu["wall_s"], 4),
              "CUDA", round(gpu["wall_s"], 4), "failures", len(failures),
              flush=True)
        if failures:
            raise AssertionError(f"Numeric comparisons failed: {failures[:3]}")
    print("PIPELINE_PROFILE_ALL_PASS", len(rows), flush=True)


if __name__ == "__main__":
    main()
