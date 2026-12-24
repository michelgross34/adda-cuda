"""Benchmark Barton5 incident illumination: original C99 versus opt-in CUDA.

Uses the SAME ADDA executable for each pair; only the Gaussian illumination
environment switch changes. All other opt-in CUDA stages are forced off.
Reports ADDA's "incident beam" timing (if present), complete CrossSec-X/Y
numeric comparisons, and process wall time. No -Cpr or output overwrite.

Example (new --results directory required):
  python tests/bench_gaussian_illumination_cuda.py --results tests/results_barton5_bench_v1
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
OTHER_GPU_FLAGS = (
    "ADDA_CUDA_GREEN_FUSED",
    "ADDA_CUDA_GREEN_POINT",
    "ADDA_CUDA_GREEN_FFT",
    "ADDA_CUDA_ILLUMINATION",
    "ADDA_CUDA_FARFIELD",
    "ADDA_CUDA_CROSSSECTIONS",
    "ADDA_CUDA_FORCE",
)
GAUSSIAN_MARKER = "Incident field backend: CUDA (Gaussian beam, model 5)."
NON_GAUSSIAN_CUDA_MARKERS = (
    "Green backend: CUDA",
    "Far-field backend: CUDA",
    "Cross-section backend: CUDA",
    "Radiation force backend: CUDA",
    "Incident field backend: CUDA (plane wave",
)
FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
FLOAT_RE = re.compile(FLOAT_PATTERN)
KEYLINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*(.*?)\s*$")
BEAM_TIME_RE = re.compile(
    r"^\s*incident beam:\s*(" + FLOAT_PATTERN + r")\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)


def cross_sections(path: Path) -> dict[str, list[float]]:
    """Read every numeric CrossSec field, including vector-valued quantities."""
    if not path.is_file():
        raise FileNotFoundError(path)
    fields: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = KEYLINE_RE.match(line)
        if match is None:
            continue
        key, value = match.groups()
        if key in fields:
            raise ValueError(f"Duplicate CrossSec field {key}: {path}")
        # Refuse partially parsed rows, such as '(nan, 0, 1)' or stray text.
        # The supported CrossSec grammar is scalar or parenthesized vector.
        if FLOAT_RE.sub("", value).strip(" \t,()"):
            raise ValueError(f"Unexpected nonnumeric CrossSec data for {key}: {value}")
        numbers = [float(x) for x in FLOAT_RE.findall(value)]
        if not numbers or not all(math.isfinite(x) for x in numbers):
            raise ValueError(f"Missing/nonfinite CrossSec values for {key}: {path}")
        fields[key] = numbers
    required = {"Cext", "Cabs"}
    if not required.issubset(fields):
        raise ValueError(f"Missing expected CrossSec fields {required-fields.keys()}: {path}")
    return fields


def compare_cross_sections(
    cpu: dict[str, list[float]],
    gpu: dict[str, list[float]],
    single: bool,
) -> dict[str, list[dict[str, float | bool]]]:
    if cpu.keys() != gpu.keys():
        raise AssertionError(
            f"CrossSec keys differ: CPU-only={sorted(cpu.keys()-gpu.keys())}, "
            f"GPU-only={sorted(gpu.keys()-cpu.keys())}"
        )
    tol_rel = 3e-4 if single else 3e-6
    tol_abs = 2e-6 if single else 2e-10
    comparisons: dict[str, list[dict[str, float | bool]]] = {}
    for label, left in cpu.items():
        right = gpu[label]
        if len(left) != len(right):
            raise AssertionError(f"CrossSec vector width differs for {label}")
        metrics = []
        for a, b in zip(left, right):
            diff = abs(a - b)
            scale = max(abs(a), abs(b))
            rel = diff / max(scale, 1e-20)
            metrics.append({
                "cpu": a, "gpu": b, "absolute": diff, "scale": scale,
                "relative_linf": rel, "threshold": tol_rel,
                "absolute_floor": tol_abs,
                "passed": bool(rel <= tol_rel or diff <= tol_abs),
            })
        comparisons[label] = metrics
    return comparisons


def run_case(
    exe: Path,
    grid: int,
    mode: str,
    case_dir: Path,
    timeout: float,
) -> dict[str, object]:
    target = case_dir / mode
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite output: {target}")

    env = os.environ.copy()
    env.update({flag: "0" for flag in OTHER_GPU_FLAGS})
    env["ADDA_CUDA_ILLUMINATION_GAUSSIAN"] = mode
    env["PATH"] = os.pathsep.join((
        str(exe.parent),
        str(ROOT / "cuda-backend/kernels"),
        str(ROOT / "cuda-backend/release"),
        str(ROOT.parent / "if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",
        env.get("PATH", ""),
    ))

    # -Cpr deliberately absent: isolate Gaussian beam cost, not O(N^2) forces.
    flags = [
        "-grid", str(grid), "-shape", "sphere",
        "-m", "1.5", "0.1", "-eps", "4", "-iter", "bcgs2",
        "-int", "poi", "-pol", "ldr", "-sym", "no",
        "-beam", "barton5", "4", "-scat_matr", "none",
    ]
    command = [str(exe), *flags, "-dir", str(target)]
    started = time.perf_counter()
    proc = subprocess.run(
        command, cwd=case_dir, env=env, capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=timeout,
    )
    wall = time.perf_counter() - started
    # File is new: case_dir was created exclusively by main().
    (case_dir / f"{mode}.stdout.txt").write_text(
        proc.stdout + "\n" + proc.stderr, encoding="utf-8"
    )
    if proc.returncode:
        raise RuntimeError(
            f"Barton5 grid={grid}, CUDA_GAUSSIAN={mode}, exit={proc.returncode}: "
            f"{(proc.stdout+proc.stderr)[-3500:]}"
        )

    log_path = target / "log"
    if not log_path.is_file():
        raise FileNotFoundError(f"ADDA did not create a log: {log_path}")
    log = log_path.read_text(encoding="utf-8", errors="replace")
    expected = 2 if mode == "1" else 0  # X and Y polarizations
    actual = log.count(GAUSSIAN_MARKER)
    if actual != expected:
        raise AssertionError(
            f"Wrong Gaussian backend: grid={grid}, mode={mode}, "
            f"expected markers={expected}, observed={actual}"
        )
    for marker in NON_GAUSSIAN_CUDA_MARKERS:
        if marker in log:
            raise AssertionError(f"Unexpected other optional CUDA stage: {marker}")

    beam_times = [float(x) for x in BEAM_TIME_RE.findall(log)]
    return {
        "grid": grid,
        "cuda_gaussian_enabled": mode == "1",
        "gaussian_markers": actual,
        "command": command,
        "wall_seconds": wall,
        # These are ADDA's aggregate incident-beam timings, not kernel-only times.
        "incident_beam_times_s": beam_times,
        "incident_beam_s": sum(beam_times) if beam_times else None,
        "cross_sections": {
            pol: cross_sections(target / pol)
            for pol in ("CrossSec-X", "CrossSec-Y")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", type=Path,
        default=ROOT / "build_farfield_cuda_debug/bin/adda_cuda.exe",
        help="Previously built CUDA ADDA executable (same for CPU/GPU runs)",
    )
    parser.add_argument(
        "--grid", type=int, nargs="+", default=[16, 32, 48, 96],
        choices=(16, 32, 48, 96),
    )
    parser.add_argument(
        "--results", type=Path, required=True,
        help="NEW output root; existing <root>/<exe-stem> is refused",
    )
    parser.add_argument("--timeout", type=float, default=1200)
    args = parser.parse_args()
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--timeout must be a finite positive number of seconds")
    if len(set(args.grid)) != len(args.grid):
        parser.error("--grid values must not repeat")

    exe = args.exe.resolve(strict=True)
    if not exe.is_file():
        raise FileNotFoundError(f"No compiled ADDA executable: {exe}")
    # Fail before creating output if a built CUDA backend is missing.
    single = "single" in exe.stem or exe.stem == "adda_low_mem"
    dll_name = "adda_cuda_backend_single.dll" if single else "adda_cuda_backend.dll"
    backend_candidates = (
        exe.parent / dll_name,
        ROOT / "cuda-backend/release" / dll_name,
    )
    if not any(dll.is_file() for dll in backend_candidates):
        raise FileNotFoundError(
            f"Missing compiled CUDA backend {dll_name}; "
            "build the selected CUDA variant before benchmarking"
        )

    output_root = args.results.resolve() / exe.stem
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite previous benchmark: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    summary: list[dict[str, object]] = []
    for grid in args.grid:
        case_dir = output_root / f"barton5_sphere_{grid}"
        case_dir.mkdir(exist_ok=False)
        print(f"BARTON5_BENCH grid={grid}: C99 CPU", flush=True)
        cpu = run_case(exe, grid, "0", case_dir, args.timeout)
        print(f"BARTON5_BENCH grid={grid}: CUDA Gaussian", flush=True)
        gpu = run_case(exe, grid, "1", case_dir, args.timeout)

        checks: dict[str, dict[str, list[dict[str, float | bool]]]] = {}
        for pol in ("CrossSec-X", "CrossSec-Y"):
            checks[pol] = compare_cross_sections(
                cpu["cross_sections"][pol], gpu["cross_sections"][pol], single
            )
        failures = [
            (pol, name, i, item)
            for pol, by_name in checks.items()
            for name, entries in by_name.items()
            for i, item in enumerate(entries)
            if not item["passed"]
        ]
        cpu_beam, gpu_beam = cpu["incident_beam_s"], gpu["incident_beam_s"]
        row = {
            "grid": grid, "beam": "barton5", "beam_width": 4.0,
            "executable": str(exe), "single": single,
            "gpu_options_other_than_gaussian": "0",
            "cpu": cpu, "gpu": gpu,
            "cross_section_comparisons": checks,
            "failures": failures, "passed": not failures,
            "wall_speedup": cpu["wall_seconds"] / max(gpu["wall_seconds"], 1e-12),
            "incident_beam_speedup": (
                cpu_beam / gpu_beam
                if cpu_beam is not None and gpu_beam is not None and gpu_beam > 0
                else None
            ),
        }
        summary.append(row)
        # Exclusive file creation: do not overwrite even an unexpected prior result.
        if len(summary) == 1:
            with (output_root / "benchmark.json").open("x", encoding="utf-8") as stream:
                json.dump(summary, stream, indent=2, ensure_ascii=False)
        else:
            # The only file updated is the summary owned by this fresh invocation.
            (output_root / "benchmark.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        print(
            "BARTON5_RESULT", grid, "CPU wall", round(cpu["wall_seconds"], 4),
            "GPU wall", round(gpu["wall_seconds"], 4),
            "CPU incident beam", cpu_beam, "GPU incident beam", gpu_beam,
            "failures", len(failures), flush=True,
        )
        if failures:
            raise AssertionError(f"Barton5 CrossSec mismatch, grid={grid}: {failures[:3]}")
    print("BARTON5_BENCH_ALL_PASS", len(summary), "grids", flush=True)


if __name__ == "__main__":
    main()
