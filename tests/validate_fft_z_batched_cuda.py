"""Regress CUDA SLICE/LOW_MEM Z-batched cuFFT against immutable old binaries.

The legacy snapshot holds the sixth-milestone executables, backend DLLs and
split kernel DLLs. The candidate uses the seventh-milestone backend. Both
perform the same CUDA physical calculation, including every solver iteration.
No CPU/GPU physics toggles, artificial shortcuts or numerical retuning.

Example:
  python tests/validate_fft_z_batched_cuda.py --backend split \
    --results tests/results_fft_z_batched_split_v1
  python tests/validate_fft_z_batched_cuda.py --backend mono \
    --candidate-bin-dir tests/fft_z_mono_batched_shim_v1 \
    --results tests/results_fft_z_batched_mono_v1

For monolithic tests, the caller supplies a shim directory containing the
original 4 SLICE/LOW_MEM executables and the 2 monolithic candidate DLLs;
this is ABI-equivalent to compiling an additional set of frontend executables.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "tests/fft_z_reference_binaries_v1"
VARIANTS = (
    ("adda_cuda_slice.exe", False),
    ("adda_low_mem_double.exe", False),
    ("adda_single_slice.exe", True),
    ("adda_low_mem.exe", True),
)
CASES = (
    ("sphere16", ["-grid", "16", "-shape", "sphere", "-m", "1.5", "0.1"]),
    ("ellipsoid24_oblique", ["-grid", "24", "-shape", "ellipsoid", "0.7", "1.3",
                            "-prop", "1", "2", "3", "-m", "1.65", "0.12"]),
    ("sphere48_igt_so", ["-grid", "48", "-shape", "sphere",
                         "-m", "1.4", "0.05", "-scat", "igt_so"]),
)
BASE_FLAGS = ("-int", "poi", "-iter", "bcgs2", "-eps", "4",
              "-pol", "rrc", "-sym", "no",
              "-scat_matr", "both", "-ntheta", "24")
FEATURES_OFF = ("ADDA_CUDA_GREEN_FUSED", "ADDA_CUDA_GREEN_POINT",
                "ADDA_CUDA_GREEN_FFT", "ADDA_CUDA_ILLUMINATION",
                "ADDA_CUDA_ILLUMINATION_GAUSSIAN",
                "ADDA_CUDA_FARFIELD", "ADDA_CUDA_CROSSSECTIONS",
                "ADDA_CUDA_FORCE")
SCALAR = re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*([-+0-9.eE]+)\s*$", re.M)
TIMING = re.compile(r"^\s*matvec products:\s*([\d.]+)\s*$", re.M)
COUNTER = re.compile(r"^Total number of matrix-vector products:\s*(\d+)\s*$", re.M)
ITER = re.compile(r"^Total number of iterations:\s*(\d+)\s*$", re.M)


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with path.open("rb") as handle:
        for piece in iter(lambda: handle.read(1 << 20), b""):
            d.update(piece)
    return d.hexdigest()


def parse_cross(path: Path):
    fields = {name: float(val) for name, val in SCALAR.findall(
        path.read_text(encoding="utf-8", errors="replace"))}
    required = {"Cext", "Qext", "Cabs", "Qabs"}
    if not required.issubset(fields):
        raise ValueError(f"Missing {required-fields.keys()} in {path}")
    if not all(math.isfinite(value) for value in fields.values()):
        raise ValueError(f"Nonfinite CrossSec values in {path}")
    return fields


def parse_matrix(path: Path):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3 or not lines[0].strip():
        raise ValueError(f"Missing matrix header/data in {path}")
    header = tuple(lines[0].split())
    rows = []
    for number, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        try:
            values = tuple(float(field) for field in line.split())
        except ValueError as exc:
            raise ValueError(f"Bad row {path}:{number}") from exc
        if len(values) != len(header) or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Matrix dimensions/finiteness {path}:{number}")
        rows.append(values)
    if not rows:
        raise ValueError(f"Empty matrix in {path}")
    return header, rows


def compare_arrays(left, right, single: bool, *, kind: str):
    if len(left) != len(right) or not left:
        raise AssertionError(f"{kind} array dimension mismatch")
    if any(len(x) != len(y) for x, y in zip(left, right)):
        raise AssertionError(f"{kind} array column mismatch")
    pairs = [(a, b) for row_a, row_b in zip(left, right)
             for a, b in zip(row_a, row_b)]
    abs_err = max(abs(a - b) for a, b in pairs)
    scale = max(max(abs(a), abs(b)) for a, b in pairs)
    norm = abs_err / max(scale, 1e-20)
    rel_tol = 5e-4 if single else 5e-6
    abs_tol = 2e-6 if single else 1e-9
    return {"rows": len(left), "columns": len(left[0]),
            "max_abs": abs_err, "max_data": scale,
            "normalized_linf": norm,
            "threshold": rel_tol, "absolute_floor": abs_tol,
            "passed": bool(norm <= rel_tol or abs_err <= abs_tol)}


def compare_outputs(old: Path, new: Path, single: bool, fields: bool = False):
    outcome = {}
    for pol in ("X", "Y"):
        filename = "CrossSec-" + pol
        a, b = parse_cross(old / filename), parse_cross(new / filename)
        if a.keys() != b.keys():
            raise AssertionError(f"{filename}: keys differ")
        for name in a:
            outcome[f"{filename}/{name}"] = compare_arrays(
                [[a[name]]], [[b[name]]], single, kind=filename)
    for filename in ("ampl", "mueller"):
        ah, a = parse_matrix(old / filename)
        bh, b = parse_matrix(new / filename)
        if ah != bh:
            raise AssertionError(f"{filename} headers differ")
        outcome[filename] = compare_arrays(a, b, single, kind=filename)
    if fields:
        # Independent voxel-by-voxel, component-by-component check: the
        # Krylov solution and dipole polarization must survive the new FFT
        # scratch memory ordering, including their phases and small values.
        for name in ("IntField-X", "IntField-Y", "DipPol-X", "DipPol-Y"):
            ah, a = parse_matrix(old / name)
            bh, b = parse_matrix(new / name)
            if ah != bh or len(ah) != 10:
                raise AssertionError(f"{name} field format mismatch")
            outcome[name] = compare_arrays(a, b, single, kind=name)
    return outcome


def run(exe: Path, kernel_dir: Path, flags, directory: Path, timeout: float):
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite: {directory}")
    env = os.environ.copy()
    env.update({feature: "0" for feature in FEATURES_OFF})
    env["PATH"] = os.pathsep.join((
        str(exe.parent), str(kernel_dir),
        str(ROOT / "cuda-backend/release"), r"F:\mingw64_11.2\bin",
        str(ROOT.parent / "if-dda-master/fftw"), env.get("PATH", ""),
    ))
    command = [str(exe), *BASE_FLAGS, *flags, "-dir", str(directory)]
    start = time.perf_counter()
    proc = subprocess.run(command, cwd=directory.parent, env=env,
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    elapsed = time.perf_counter() - start
    (directory.parent / (directory.name + ".stdout.txt")).write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"{exe} rc={proc.returncode}: {(proc.stdout + proc.stderr)[-4000:]}")
    log = (directory / "log").read_text(encoding="utf-8", errors="replace")
    match_count, match_iter = COUNTER.search(log), ITER.search(log)
    if not match_count or not match_iter:
        raise RuntimeError(f"Missing solver iteration information: {directory}")
    matvec = int(match_count.group(1))
    if matvec < 1:
        raise RuntimeError(f"No MatVec executed: {directory}")
    matvec_times = [float(x) for x in TIMING.findall(log)]
    log_wall = re.search(r"^Total wall time:\s*([\d.]+)\s*$", log, re.M)
    return {"exe": str(exe), "exe_sha256": sha256(exe),
            "backend_dll_sha256": sha256(exe.parent / (
                "adda_cuda_backend_single.dll" if "single" in exe.name
                or exe.name == "adda_low_mem.exe" else "adda_cuda_backend.dll")),
            "command": command, "elapsed_wall_s": elapsed,
            "log_wall_s": float(log_wall.group(1)) if log_wall else None,
            "matvec_count": matvec, "iterations": int(match_iter.group(1)),
            "matvec_seconds_per_solution": matvec_times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("split", "mono"), required=True)
    parser.add_argument("--candidate-bin-dir", type=Path,
                        default=ROOT / "build_farfield_cuda_debug/bin")
    parser.add_argument("--legacy-bin-dir", type=Path,
                        help="Existing snapshot or ABI-compatible legacy monolithic shim")
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--store-fields", action="store_true",
                        help="Also compare all per-dipole complex IntField and DipPol values; use with --quick")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    if args.store_fields and not args.quick:
        parser.error("--store-fields requires --quick to avoid unnecessarily large output")
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be finite and positive")
    candidate = args.candidate_bin_dir.resolve(strict=True)
    legacy = (args.legacy_bin_dir if args.legacy_bin_dir
              else LEGACY / args.backend).resolve(strict=True)
    results = args.results.resolve()
    if results.exists():
        raise FileExistsError(f"Results destination already exists: {results}")
    old_kernels = LEGACY / "kernels"
    new_kernels = ROOT / "cuda-backend/kernels"
    variants = VARIANTS
    cases = CASES[:1] if args.quick else CASES
    for name, _ in variants:
        if not (legacy / name).is_file() or not (candidate / name).is_file():
            raise FileNotFoundError(f"Missing old/new executable for {name}")
    results.mkdir(parents=True)
    summary = {"backend": args.backend, "cases": [], "legacy": str(legacy),
               "candidate": str(candidate), "kernel_dll_dir_old": str(old_kernels),
               "kernel_dll_dir_new": str(new_kernels)}
    for name, single in variants:
        for case, flags in cases:
            folder = results / name.removesuffix(".exe") / case
            folder.mkdir(parents=True, exist_ok=False)
            print("FFT_Z_VALIDATE", args.backend, name, case, flush=True)
            run_flags = [*flags, *(("-store_int_field", "-store_dip_pol")
                                   if args.store_fields else ())]
            old = run(legacy / name, old_kernels, run_flags, folder / "old", args.timeout)
            new = run(candidate / name, new_kernels, run_flags, folder / "new", args.timeout)
            comparison = compare_outputs(folder / "old", folder / "new", single,
                                         fields=args.store_fields)
            passed = all(result["passed"] for result in comparison.values())
            if abs(old["iterations"] - new["iterations"]) > 2:
                passed = False
            if abs(old["matvec_count"] - new["matvec_count"]) > 8:
                passed = False
            row = {"executable": name, "physical_case": case, "single": single,
                   "old": old, "new": new, "numerical": comparison,
                   "passed": bool(passed)}
            summary["cases"].append(row)
            (results / "summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print("FFT_Z_RESULT", args.backend, name, case, "PASS", passed,
                  "OLD", round(old["elapsed_wall_s"], 4),
                  "NEW", round(new["elapsed_wall_s"], 4), flush=True)
            if not passed:
                raise AssertionError(f"FFT Z mismatch: {args.backend} {name} {case}")
    print("FFT_Z_BATCHED_ALL_PASS", args.backend, len(summary["cases"]), flush=True)


if __name__ == "__main__":
    main()
