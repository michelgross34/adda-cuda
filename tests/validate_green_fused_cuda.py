"""Validate CPU, sequential CUDA and fused CUDA point-dipole Green pipelines.

The SAME executable and physical case are run three times, varying only:

    cpu         ADDA_CUDA_GREEN_POINT=0 GREEN_FFT=0 GREEN_FUSED=0
    sequential  ADDA_CUDA_GREEN_POINT=1 GREEN_FFT=1 GREEN_FUSED=0
    fused       ADDA_CUDA_GREEN_POINT=0 GREEN_FFT=0 GREEN_FUSED=1

Here GREEN_* abbreviates ADDA_CUDA_GREEN_*. The fused backend is activated
by ADDA_CUDA_GREEN_FUSED=1 and calls adda_cuda_green_point_fft_reduced().
This test requires a distinct fused-route marker in ADDA's native log:
    Green backend: CUDA fused (point dipoles + FFT).

All other optional CUDA post-processing routes are disabled, so differences
in CrossSec-X/Y, complex scattering amplitudes and Mueller matrices measure
the initial Green construction. The interaction remains `-int poi` in every
case; `-scat igt_so` tests the independent IGT_SO scattering correction.

Default: test both FP64 adda_cuda.exe and FP32 adda_cuda_single.exe.
Use --exe repeatedly for additional CUDA variants or --quick for two cases.
The script never overwrites earlier results; use a new --results directory.

Example (after rebuilding the fused backend and executables):
    python tests/validate_green_fused_cuda.py --results tests/results_green_fused_v1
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
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "tests" / "2exec"
DEFAULT_EXECUTABLES = (
    ROOT / "build_farfield_cuda_debug" / "bin" / "adda_cuda.exe",
    ROOT / "build_farfield_cuda_debug" / "bin" / "adda_cuda_single.exe",
)

COMMON = [
    "-int", "poi", "-pol", "rrc", "-sym", "no", "-eps", "4",
    "-iter", "bcgs2", "-scat_matr", "both", "-store_scat_grid",
    "-scat_grid_inp", str(INPUT / "sp.dat"),
    "-alldir_inp", str(INPUT / "adp.dat"), "-Csca",
]

# Explicitly exercise both discretizations, an oblique orientation, and the
# second-order IGT_SO scattering prescription without changing Green's model.
CASES = (
    ("sphere8_plane", [
        "-grid", "8", "-shape", "sphere", "-m", "1.5", "0.1", "-ntheta", "27",
    ], False),
    ("ellipsoid16_oblique", [
        "-grid", "16", "-shape", "ellipsoid", "0.7", "1.3", "-m", "1.65", "0.12",
        "-prop", "1", "2", "3", "-ntheta", "37",
    ], False),
    ("sphere8_igt_so", [
        "-grid", "8", "-shape", "sphere", "-m", "1.4", "0.05",
        "-scat", "igt_so", "-ntheta", "27",
    ], True),
    ("ellipsoid16_oblique_igt_so", [
        "-grid", "16", "-shape", "ellipsoid", "0.7", "1.3", "-m", "1.4", "0.05",
        "-prop", "1", "2", "3", "-scat", "igt_so", "-ntheta", "37",
    ], True),
)

MODES = {
    "cpu": {"POINT": "0", "FFT": "0", "FUSED": "0"},
    "sequential": {"POINT": "1", "FFT": "1", "FUSED": "0"},
    "fused": {"POINT": "0", "FFT": "0", "FUSED": "1"},
}
COMPARISONS = (("cpu", "sequential"), ("cpu", "fused"), ("sequential", "fused"))
FILES = ("CrossSec-X", "CrossSec-Y", "ampl_scatgrid", "mueller_scatgrid")

POINT_MARKER = "Spatial Green backend: CUDA (point dipoles, 6 tensor components)."
FFT_MARKER = "Initial Green FFT backend: CUDA (6 components, reduced free-space)."
FUSED_MARKER = "Green backend: CUDA fused (point dipoles + FFT)."
EXPECTED_MARKERS = {
    "cpu": set(),
    "sequential": {POINT_MARKER, FFT_MARKER},
    "fused": {FUSED_MARKER},
}
ALL_MARKERS = {POINT_MARKER, FFT_MARKER, FUSED_MARKER}
GREEN_ROUTE_PREFIX = re.compile(
    r"^(?:Spatial Green backend|Initial Green FFT backend|Green backend): CUDA", re.I
)

# Respect existing numerical tolerances used by the project's end-to-end
# Green validators, with an additional per-cross-section absolute floor.
TOLERANCES = {
    "float64": {"matrix_rel": 5e-6, "cross_rel": 8e-6, "cross_abs": 1e-10},
    "float32": {"matrix_rel": 5e-4, "cross_rel": 5e-4, "cross_abs": 1e-6},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def precision_of(exe: Path) -> str:
    name = exe.name.lower()
    if "single" in name or name in ("adda_low_mem.exe",):
        return "float32"
    return "float64"


def read_cross_sections(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    for line_number, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or "=" not in line:
            continue  # section headings, e.g. "Integration"
        key, literal = (part.strip() for part in line.split("=", 1))
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", key):
            raise ValueError(f"{path}:{line_number}: invalid cross section key {key!r}")
        if key in values:
            raise ValueError(f"{path}:{line_number}: duplicate cross section key {key}")
        try:
            value = float(literal)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: invalid number {literal!r}") from exc
        if not math.isfinite(value):
            raise ValueError(f"{path}:{line_number}: nonfinite {key}={value}")
        values[key] = value
    for required in ("Cext", "Cabs", "Csca", "Qext", "Qabs", "Qsca"):
        if required not in values:
            raise ValueError(f"{path}: missing {required}: {sorted(values)}")
    return values


def read_matrix(path: Path) -> tuple[tuple[str, ...], list[list[float]]]:
    """Require a consistent numeric table, including finite angle columns."""
    header: list[str] = []
    rows: list[list[float]] = []
    width = None
    for line_number, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        try:
            values = [float(token) for token in tokens]
        except ValueError as exc:
            if rows:
                raise ValueError(f"{path}:{line_number}: unexpected nonnumeric data") from exc
            header.append(line)
            continue
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"{path}:{line_number}: NaN or infinity")
        if width is not None and len(values) != width:
            raise ValueError(f"{path}:{line_number}: row width {len(values)} != {width}")
        width = len(values)
        rows.append(values)
    if not header or not rows:
        raise ValueError(f"{path}: missing table header or numerical rows")
    return tuple(header), rows


def compare_cross_sections(left: Path, right: Path, precision: str) -> dict:
    a, b = read_cross_sections(left), read_cross_sections(right)
    if a.keys() != b.keys():
        raise ValueError(f"Cross section keys differ: {left} versus {right}")
    tolerance = TOLERANCES[precision]
    fields = {}
    for key in sorted(a):
        x, y = a[key], b[key]
        diff = abs(x - y)
        relative = diff / max(abs(x), abs(y), 1e-20)
        passed = diff <= tolerance["cross_abs"] + tolerance["cross_rel"] * max(abs(x), abs(y))
        fields[key] = {
            "reference": x, "candidate": y, "max_abs": diff,
            "relative_error": relative, "pass": passed,
        }
    return {
        "type": "cross_sections", "fields": fields,
        "relative_tolerance": tolerance["cross_rel"],
        "absolute_tolerance": tolerance["cross_abs"],
        "max_relative_error": max(x["relative_error"] for x in fields.values()),
        "pass": all(x["pass"] for x in fields.values()),
    }


def compare_matrix(left: Path, right: Path, precision: str) -> dict:
    head_a, rows_a = read_matrix(left)
    head_b, rows_b = read_matrix(right)
    if head_a != head_b or len(rows_a) != len(rows_b) or any(
        len(x) != len(y) for x, y in zip(rows_a, rows_b)
    ):
        raise ValueError(f"Matrix schema/shape mismatch: {left} versus {right}")
    pairs = [(x, y) for ra, rb in zip(rows_a, rows_b) for x, y in zip(ra, rb)]
    scale = max(max(abs(x), abs(y)) for x, y in pairs)
    max_abs = max(abs(x - y) for x, y in pairs)
    normalized = max_abs / max(scale, 1e-20)
    tol = TOLERANCES[precision]["matrix_rel"]
    return {
        "type": "numeric_matrix", "rows": len(rows_a), "columns": len(rows_a[0]),
        "max_abs": max_abs, "max_data": scale,
        "normalized_linf": normalized, "tolerance": tol, "pass": normalized <= tol,
    }


def validate_log(log_path: Path, mode: str, igt_so: bool) -> dict:
    contents = log_path.read_text(encoding="utf-8", errors="replace")
    green_lines = [line.strip() for line in contents.splitlines()
                   if GREEN_ROUTE_PREFIX.match(line.strip())]
    expected = EXPECTED_MARKERS[mode]
    found = set(green_lines)
    if found != expected or len(green_lines) != len(expected):
        raise RuntimeError(
            f"{log_path}: expected exact Green CUDA markers {sorted(expected)}, "
            f"found {green_lines}. The requested mode may not have executed."
        )
    if "Interaction term prescription: 'as Point dipoles'" not in contents:
        raise RuntimeError(f"{log_path}: point-dipole Green prescription not confirmed")
    is_igt = bool(re.search(r"Scattering quantities formulae:.*Integration of Green", contents))
    if is_igt != igt_so:
        raise RuntimeError(f"{log_path}: expected scattering IGT_SO={igt_so}, got {is_igt}")
    box_match = re.search(r"^box dimensions:\s*([^\r\n]+)", contents, re.M)
    fft_match = re.search(r"^The FFT grid is:\s*([^\r\n]+)", contents, re.M)
    occupied_match = re.search(r"^Total number of occupied dipoles:\s*(\d+)", contents, re.M)
    if not box_match or not fft_match or not occupied_match:
        raise RuntimeError(f"{log_path}: missing particle geometry or Green FFT grid in ADDA log")
    return {
        "markers": green_lines,
        "box": box_match.group(1), "fft_grid": fft_match.group(1),
        "occupied_dipoles": int(occupied_match.group(1)),
        "interaction": "point dipoles", "scattering_igt_so": is_igt,
    }


def run_mode(exe: Path, case_dir: Path, flags: list[str], name: str,
             timeout: float, igt_so: bool) -> dict:
    output = case_dir / name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing ADDA result directory: {output}")
    settings = MODES[name]
    env = os.environ.copy()
    env.update({f"ADDA_CUDA_GREEN_{key}": value for key, value in settings.items()})
    env.update({
        "ADDA_CUDA_FARFIELD": "0",
        "ADDA_CUDA_ILLUMINATION": "0",
        "ADDA_CUDA_CROSSSECTIONS": "0",
    })
    libs = [
        exe.parent,
        ROOT / "cuda-backend" / "kernels",
        ROOT / "cuda-backend" / "release",
        ROOT.parent / "if-dda-master" / "fftw",
        Path(r"F:\mingw64_11.2\bin"),
    ]
    env["PATH"] = os.pathsep.join(str(path) for path in libs) + os.pathsep + env.get("PATH", "")
    command = [str(exe), *COMMON, *flags, "-dir", str(output)]
    start = time.perf_counter()
    try:
        process = subprocess.run(command, cwd=case_dir, env=env, capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=timeout)
        elapsed = time.perf_counter() - start
        output_text = process.stdout + "\n" + process.stderr
        status = process.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - start
        stdout = exc.stdout or b""
        stderr = exc.stderr or b""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        output_text = stdout + "\n" + stderr
        status = 124
    (case_dir / f"{name}.stdout.txt").write_text(output_text, encoding="utf-8")
    if status != 0:
        raise RuntimeError(f"{exe.name} {case_dir.name} {name}: exit {status} "
                           f"after {elapsed:.2f}s\n{output_text[-2500:]}")
    log_path = output / "log"
    if not log_path.is_file():
        raise FileNotFoundError(f"Missing native ADDA log: {log_path}")
    log_evidence = validate_log(log_path, name, igt_so)
    for filename in FILES:
        if not (output / filename).is_file():
            raise FileNotFoundError(f"{name}: expected output absent: {output / filename}")
    return {
        "wall_seconds": elapsed, "exit_code": status, "command": command,
        "environment": {k: env[k] for k in (
            "ADDA_CUDA_GREEN_POINT", "ADDA_CUDA_GREEN_FFT", "ADDA_CUDA_GREEN_FUSED",
            "ADDA_CUDA_FARFIELD", "ADDA_CUDA_ILLUMINATION", "ADDA_CUDA_CROSSSECTIONS",
        )},
        "log": log_evidence, "output_dir": str(output),
    }


def compare_modes(case_dir: Path, precision: str) -> dict:
    comparisons = {}
    for first, second in COMPARISONS:
        files = {}
        for filename in FILES:
            a, b = case_dir / first / filename, case_dir / second / filename
            if filename.startswith("CrossSec-"):
                files[filename] = compare_cross_sections(a, b, precision)
            else:
                files[filename] = compare_matrix(a, b, precision)
        comparisons[f"{first}_vs_{second}"] = {
            "files": files, "pass": all(item["pass"] for item in files.values()),
        }
    return comparisons


def validate_same_geometry(runs: dict[str, dict], case: str) -> None:
    for field in ("box", "fft_grid", "occupied_dipoles", "interaction", "scattering_igt_so"):
        values = {mode: run["log"][field] for mode, run in runs.items()}
        if len(set(values.values())) != 1:
            raise RuntimeError(f"{case}: inconsistent {field}: {values}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exe", action="append", type=Path, default=None,
                        help="CUDA ADDA binary; repeat for FP64 and FP32 (default: both)")
    parser.add_argument("--quick", action="store_true", help="Run grid-8 and grid-16 baseline cases only")
    parser.add_argument("--timeout", type=float, default=240,
                        help="Timeout in seconds for each ADDA process (default 240)")
    parser.add_argument("--results", type=Path,
                        default=ROOT / "tests" / "results_green_fused_validation",
                        help="Output directory, never overwrite existing cases")
    parser.add_argument("--list-cases", action="store_true",
                        help="Print planned cases without running ADDA or writing files")
    opts = parser.parse_args()

    cases = CASES[:2] if opts.quick else CASES
    executables = tuple(path.resolve() for path in (opts.exe or DEFAULT_EXECUTABLES))
    if opts.list_cases:
        for exe in executables:
            print(f"EXECUTABLE {exe} precision={precision_of(exe)}")
            for case_name, flags, igt in cases:
                print(f"  {case_name} igt_so={igt} flags={' '.join(COMMON + flags)}")
            print(f"  routes: {', '.join(MODES)}")
        return 0

    if not math.isfinite(opts.timeout) or opts.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if len({exe.stem.lower() for exe in executables}) != len(executables):
        parser.error("--exe values must have unique filenames (output folders are keyed by stem)")
    for exe in executables:
        if not exe.is_file():
            raise FileNotFoundError(f"Rebuilt executable is missing: {exe}")
    for required in (INPUT / "sp.dat", INPUT / "adp.dat"):
        if not required.is_file():
            raise FileNotFoundError(f"Required scattering input is missing: {required}")

    results_root = opts.results.resolve()
    summary = {
        "validator": str(Path(__file__).resolve()),
        "route_markers": {k: sorted(value) for k, value in EXPECTED_MARKERS.items()},
        "tolerances": TOLERANCES,
        "executables": {},
        "passed": True,
    }
    for exe in executables:
        precision = precision_of(exe)
        target = results_root / exe.stem
        # Fail before launching anything if a requested case was previously run.
        for label, _, _ in cases:
            if (target / label).exists():
                raise FileExistsError(f"Refusing to overwrite existing case: {target / label}")
        target.mkdir(parents=True, exist_ok=True)
        exe_result = {"path": str(exe), "sha256": sha256(exe),
                      "precision": precision, "cases": []}
        summary["executables"][exe.stem] = exe_result
        for label, flags, igt_so in cases:
            case_dir = target / label
            case_dir.mkdir(parents=True, exist_ok=False)
            print(f"CASE {exe.name} {precision} {label}", flush=True)
            runs = {}
            for mode in MODES:
                runs[mode] = run_mode(exe, case_dir, flags, mode, opts.timeout, igt_so)
                print(f"  ROUTE {mode} verified {runs[mode]['wall_seconds']:.3f}s", flush=True)
            validate_same_geometry(runs, label)
            comparisons = compare_modes(case_dir, precision)
            passed = all(pair["pass"] for pair in comparisons.values())
            exe_result["cases"].append({
                "case": label, "arguments": COMMON + flags, "igt_so": igt_so,
                "runs": runs, "comparisons": comparisons, "pass": passed,
            })
            summary["passed"] = summary["passed"] and passed
            results_root.mkdir(parents=True, exist_ok=True)
            (results_root / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
            )
            worst = max(
                item["normalized_linf"]
                for pair in comparisons.values()
                for item in pair["files"].values()
                if item["type"] == "numeric_matrix"
            )
            print(f"  RESULT {'PASS' if passed else 'FAIL'} max_matrix_normalized_linf={worst:.6g}", flush=True)
            if not passed:
                return 2
    print(f"ALL PASS: {sum(len(x['cases']) for x in summary['executables'].values())} "
          f"cases, 3 routes and 3 pairwise comparisons per case", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
