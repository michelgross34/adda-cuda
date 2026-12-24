#!/usr/bin/env python3
"""Run reproducible ADDA OpenCL-vs-CUDA validation on the same physical cases.

The PowerShell launcher forwards to this Python implementation. Each run
creates its own timestamped directory; old results cannot be overwritten.
Only OpenCL logs that name a GPU and CUDA builds that link a backend DLL
are accepted as having verifiable GPU provenance. A missing prerequisite is
reported as BLOCKED/SKIP, never counted as a numerical PASS.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from compare_results import compare_case, report_markdown

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_COMMIT = "8f550a7786bd4cff5abf3cb2f2180690a08e1157"
OFFICIAL_ROOT = ROOT / "adda-8f550a7"
OFFICIAL_BUILD = ROOT / "build_reference_adda_8f550a7"
DEFAULT_CASES = ROOT / "tests" / "validation_cases.json"
DEFAULT_CUDA_DIR = ROOT / "build_farfield_cuda_debug" / "bin"
VARIANTS = (
    "adda_cuda", "adda_cuda_single", "adda_cuda_slice",
    "adda_single_slice", "adda_low_mem_double", "adda_low_mem",
)
OFF = (
    "ADDA_CUDA_GREEN_FUSED", "ADDA_CUDA_GREEN_POINT",
    "ADDA_CUDA_GREEN_FFT", "ADDA_CUDA_ILLUMINATION",
    "ADDA_CUDA_ILLUMINATION_GAUSSIAN", "ADDA_CUDA_ILLUMINATION_DIPOLE",
    "ADDA_CUDA_FARFIELD", "ADDA_CUDA_CROSSSECTIONS",
    "ADDA_CUDA_FORCE",
)
OCL_GPU = re.compile(r"^Using OpenCL device\s+(.+?)\s+based on\s+(.+?)\s*$", re.M)
OCL_FALLBACK = re.compile(r"\b(?:OpenCL device.*CPU|fallback.*CPU)\b", re.I)
CUDA_KERNEL = re.compile(r"\bCUDA (?:slice FFT enabled|low-memory Green tensor enabled|"
                         r"MatVec GPU time|backend initialization|GPU memory breakdown)\b", re.I)
WIN_EXE = ".exe" if os.name == "nt" else ""


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_ocl(user: str | None):
    if user:
        return Path(user).expanduser().resolve()
    options = [
        OFFICIAL_BUILD / "release/bin/adda_ocl.exe",
        OFFICIAL_BUILD / "debug/bin/adda_ocl.exe",
        ROOT / "build_validation_opencl/out/bin/adda_ocl.exe",
        ROOT / "cmake-build-debug/bin/adda_ocl.exe",
        ROOT / "cmake-build-release/bin/adda_ocl.exe",
        ROOT.parent.parent / "adda-master/cmake-build-debug/bin/adda_ocl.exe",
    ]
    return next((p.resolve() for p in options if p.is_file()),
                options[0].resolve())


def verified_official_reference(exe: Path) -> dict:
    """Require a traceable unmodified upstream checkout and pinned build.

    A copy of adda_ocl.exe compiled from this CUDA-modified repository is
    unsuitable as a *scientifically independent* reference, even when it
    produces plausible numerical outputs.
    """
    candidate = exe.resolve()
    build_root = OFFICIAL_BUILD.resolve()
    if not candidate.is_relative_to(build_root):
        raise ValueError(
            "OpenCL reference is NOT built in build_reference_adda_8f550a7. "
            "Use the official adda-team/adda SHA 8f550a7 reference; "
            f"refusing potentially modified OpenCL executable: {candidate}")
    result = subprocess.run(["git", "-C", str(OFFICIAL_ROOT),
                             "rev-parse", "HEAD"], capture_output=True,
                            text=True, encoding="utf-8", check=True)
    sha = result.stdout.strip()
    if sha != OFFICIAL_COMMIT:
        raise ValueError(f"Upstream checkout changed: {sha} != {OFFICIAL_COMMIT}")
    status = subprocess.run(["git", "-C", str(OFFICIAL_ROOT),
                             "status", "--porcelain"], capture_output=True,
                            text=True, encoding="utf-8", check=True)
    if status.stdout.strip():
        raise ValueError("Official ADDA reference checkout is dirty")
    build_dir = candidate.parent.parent
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        raise ValueError(f"No CMake provenance cache for reference: {cache}")
    content = cache.read_text(encoding="utf-8", errors="replace")
    expected_root = str(OFFICIAL_ROOT.resolve()).replace("\\", "/").lower()
    if f"adda_reference_root:path={expected_root}" not in content.lower().replace("\\", "/"):
        raise ValueError("Reference CMakeCache does not use exact upstream checkout")
    for required in ("ADDA_BUILD_OCL:BOOL=ON",
                     "ADDA_USE_BUNDLED_APPLE_CLFFT:BOOL=ON"):
        if required not in content:
            raise ValueError(f"Reference build feature missing: {required}")
    return {
        "verified": True,
        "repository": "https://github.com/adda-team/adda.git",
        "upstream_commit": sha,
        "checkout": str(OFFICIAL_ROOT.resolve()),
        "git_clean": True,
        "build_directory": str(build_dir),
        "cmake_cache": str(cache),
        "cmake_cache_sha256": digest(cache),
        "cmake_build_type": "Release" if build_dir.name.lower() == "release"
                            else "Debug" if build_dir.name.lower() == "debug"
                            else build_dir.name,
    }


def executable_version(path: Path):
    if not path.is_file():
        return {"path": str(path), "exists": False}
    return {"path": str(path), "exists": True, "bytes": path.stat().st_size,
            "sha256": digest(path),
            "modified_utc": datetime.fromtimestamp(
                path.stat().st_mtime, timezone.utc).isoformat()}


def allowed_flags(flags):
    if not isinstance(flags, list) or not all(isinstance(t, str) and t for t in flags):
        raise ValueError("case.flags must be nonempty list of command-line tokens")
    for token in flags:
        if token == "-dir":
            raise ValueError("Output directory must be assigned by the runner")
        if "\x00" in token or "\n" in token:
            raise ValueError("Unsafe character in command-line token")


def resolve_fixture_flags(flags):
    """Preserve the exact physics and convert only existing relative files."""
    out = []
    missing = []
    for token in flags:
        value = token.replace("\\", "/")
        if value.startswith(("tests/", "sample/", "input/")):
            path = (ROOT / value).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError(f"Fixture escapes project root: {token}")
            if not path.is_file():
                missing.append(str(path))
            out.append(str(path))
        else:
            out.append(token)
    return out, missing


def env_for(exe: Path, is_cuda: bool, enabled_features=()):
    env = os.environ.copy()
    env.update({key: "0" for key in OFF})
    if is_cuda:
        env.update({key: "1" for key in enabled_features})
    extra = [exe.parent, ROOT / "cuda-backend/kernels",
             ROOT / "cuda-backend/release",
             ROOT.parent / "if-dda-master/fftw",
             ROOT.parent.parent / "adda-master/fftw",
             Path(r"F:\mingw64_11.2\bin")]
    # The OpenCL executable from a separate CLion build may depend on its own
    # clFFT.dll. Favor the folder alongside that executable before all others.
    env["PATH"] = os.pathsep.join(
        [str(folder) for folder in extra if folder.is_dir()] +
        [env.get("PATH", "")])
    return env


def inspect_gpu_log(engine, exe: Path, log: str, exe_data: dict):
    if engine == "ocl":
        match = OCL_GPU.search(log)
        if match and not OCL_FALLBACK.search(log):
            return True, f"OpenCL GPU: {match.group(1).strip()}, platform {match.group(2).strip()}"
        return False, "OpenCL GPU device line absent or CPU fallback suspected"
    # ADDA_CUDA variants have no CPU MatVec in this build: the compiled C99
    # entry points invoke the loaded CUDA backend. Prove the exact runtime
    # DLL plus the executable, not just the filename containing 'cuda'.
    backend = ("adda_cuda_backend_single.dll" if
               "single" in engine or engine == "adda_low_mem" else
               "adda_cuda_backend.dll")
    lib = exe.parent / backend
    if not lib.is_file():
        return False, f"CUDA backend missing: {lib}"
    # Build metadata and library checksum are traceable in run_manifest.
    exe_data["backend"] = executable_version(lib)
    if "CUDA" in log or CUDA_KERNEL.search(log):
        return True, f"CUDA backend DLL {backend}, SHA256 {digest(lib)}; CUDA log markers"
    # The ADDA_CUDA executable is a separate build whose MatVec implementation
    # calls the mandatory CUDA ABI and fails on backend errors. It does not
    # have a CPU MatVec fallback. Preserve this distinction in the evidence:
    # linked CUDA backend is proven, but runtime kernel telemetry is absent.
    if exe.name in {name + ".exe" for name in VARIANTS}:
        return True, ("CUDA-only MatVec target, mandatory backend DLL "
                      f"{backend} SHA256 {digest(lib)}; runtime CUDA timing "
                      "markers unavailable without ADDA_CUDA_INFO")
    return False, "Unknown CUDA executable and no runtime GPU evidence"


def execute(engine, exe: Path, case, folder: Path, flags, timeout: float,
            enabled_features=()):
    result = {"engine": engine, "status": "BLOCKED", "reason": "",
              "gpu_verified": False, "output_dir": str(folder),
              "log_path": str(folder / "log"),
              "executable": executable_version(exe)}
    if not exe.is_file():
        result["reason"] = f"Executable not found: {exe}"
        return result
    backend = (exe.parent / ("adda_cuda_backend_single.dll" if
                            "single" in engine or engine == "adda_low_mem"
                            else "adda_cuda_backend.dll")) if engine != "ocl" else None
    if backend is not None and not backend.is_file():
        result["reason"] = f"CUDA backend DLL not found beside executable: {backend}"
        return result
    command = [str(exe), *flags, "-dir", str(folder)]
    result["command"] = command
    env = env_for(exe, engine != "ocl", enabled_features)
    result["environment_features"] = {key: env[key] for key in OFF}
    try:
        started = time.perf_counter()
        # OpenCL can be compiled with OCL_READ_SOURCE_RUNTIME, in which case
        # oclcore.c opens the exact relative path 'oclkernels.cl'. Its CLion
        # build copies that file alongside adda_ocl.exe. Run from that bin
        # directory; all user fixtures and -dir outputs have absolute paths.
        proc = subprocess.run(command, cwd=exe.parent if engine == "ocl" else ROOT,
                              env=env, timeout=timeout,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        result["wall_s"] = time.perf_counter() - started
        result["exit_code"] = proc.returncode
        (folder.parent / (folder.name + ".stdout.txt")).write_text(
            proc.stdout, encoding="utf-8")
        (folder.parent / (folder.name + ".stderr.txt")).write_text(
            proc.stderr, encoding="utf-8")
        if proc.returncode:
            result.update(status="FAIL", reason=f"Nonzero ADDA exit code {proc.returncode}")
        else:
            result["status"] = "PASS"
    except subprocess.TimeoutExpired as exc:
        result["wall_s"] = time.perf_counter() - started
        result.update(status="FAIL", reason=f"Execution timed out after {timeout:g}s",
                      timeout_s=timeout)
        (folder.parent / (folder.name + ".timeout.txt")).write_text(
            str(exc), encoding="utf-8")
    except (FileNotFoundError, PermissionError, OSError) as exc:
        result.update(status="FAIL", reason=f"Process launch failed: {exc}")
    if (folder / "log").is_file():
        log = (folder / "log").read_text(encoding="utf-8-sig", errors="replace")
        result["gpu_verified"], result["device_evidence"] = inspect_gpu_log(
            engine, exe, log, result["executable"])
    else:
        result["device_evidence"] = "ADDA logfile absent"
    return result


def select_cases(data: dict, profile: str, ids: set[str]):
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError("Missing cases list")
    levels = {"Smoke": {"Smoke"}, "Core": {"Smoke", "Core"},
              "Full": {"Smoke", "Core", "Full"}}
    selected = [case for case in cases if case.get("tier") in levels[profile]
                and (not ids or case.get("id") in ids)]
    all_ids = [case.get("id") for case in selected]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate case IDs in selection")
    if ids - set(all_ids):
        raise ValueError(f"Requested case IDs not selected: {sorted(ids-set(all_ids))}")
    return selected


def blocked_capabilities(case: dict, ocl_exe: Path, granted: set[str]):
    """Skip a capability only when we have an explicit negative build fact.

    The isolated build_validation_opencl bootstrap uses NO_FORTRAN. Fortran
    beam/surface modes are therefore outside its validated executable
    contract, not failed numerical comparisons. Other requested capabilities
    are executed and verified rather than optimistically marked supported.
    """
    requires = set(case.get("require_capabilities", []))
    no_fortran = (
        (ROOT / "build_validation_opencl/bootstrap/CMakeLists.txt").is_file()
        and "NO_FORTRAN" in
        (ROOT / "build_validation_opencl/bootstrap/CMakeLists.txt").read_text(
            encoding="utf-8", errors="replace")
        and ocl_exe.resolve().is_relative_to(
            (ROOT / "build_validation_opencl").resolve())
    )
    unavailable = set()
    # The official upstream 8f550a7 reports its supported -iter methods as
    # bcgs2|bicg|bicgstab|cgnr|csym|qmr|qmr2. Later CUDA-only methods have no
    # equivalent implementation at this exact scientific reference revision.
    # Do not mislabel an unsupported CLI option as a CUDA numerical defect.
    if ocl_exe.resolve().is_relative_to(OFFICIAL_BUILD.resolve()):
        official_solvers = {
            "bcgs2", "bicg", "bicgstab", "cgnr", "csym", "qmr", "qmr2"
        }
        # The runner moves user flags to 'args' before capability checks.
        flags = case.get("args", case.get("flags", ()))
        if "-iter" in flags:
            index = flags.index("-iter")
            if index + 1 < len(flags):
                method = flags[index + 1]
                if method not in official_solvers:
                    unavailable.add(f"official-upstream-solver:{method}")
    if no_fortran:
        for cap in requires:
            if (cap == "build:fortran_enabled" or
                    cap.startswith("surface:som") or
                    cap.startswith("substrate:finite_index") or
                    cap.startswith("beam:bessel")):
                unavailable.add(cap)
    unavailable -= granted
    return sorted(unavailable)


def run(args):
    data = json.loads(args.cases.read_text(encoding="utf-8-sig"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported validation_cases.json version")
    ocl = find_ocl(args.opencl_exe)
    provenance = verified_official_reference(ocl)
    cuda_dir = args.cuda_bin_dir.expanduser().resolve()
    variants = [item.removesuffix(".exe") for item in args.cuda_variants]
    if len(set(variants)) != len(variants) or any(v not in VARIANTS for v in variants):
        raise ValueError(f"CUDA variants must be unique and among {VARIANTS}")
    unknown_features = set(args.enable_cuda_feature) - set(OFF)
    if unknown_features:
        raise ValueError(f"Unknown CUDA feature switch(es): {sorted(unknown_features)}")
    selected = select_cases(data, args.profile, set(args.case_ids))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.results if args.results else
              ROOT / "tests" / "results_validation_cuda_ocl" /
              (timestamp + "_" + args.profile.lower())).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite validation directory: {output}")
    output.mkdir(parents=True)
    run_manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(output), "profile": args.profile,
        "cases_definition": executable_version(args.cases),
        "opencl_executable": executable_version(ocl),
        "opencl_reference_provenance": provenance,
        "cuda_bin_dir": str(cuda_dir),
        "cuda_executables": {variant: executable_version(cuda_dir / (variant+".exe"))
                             for variant in variants},
        "cases": [],
        "strict_gpu_proof": not args.allow_unverified_gpu,
        "capability_overrides": sorted(args.capability),
        "cuda_enabled_features": sorted(set(args.enable_cuda_feature)),
    }

    def save():
        path = output / "run_manifest.json"
        serialized = json.dumps(run_manifest, indent=2,
                                ensure_ascii=False, allow_nan=False)
        # Windows antivirus/indexing can intermittently intercept repeated
        # opens of the same growing JSON file. Write a fresh sibling and
        # replace atomically so the previous complete manifest survives.
        temporary = output / "run_manifest.json.partial"
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, path)
        if run_manifest["cases"]:
            other = output / "results.json"
            temporary_other = output / "results.json.partial"
            temporary_other.write_text(serialized, encoding="utf-8")
            os.replace(temporary_other, other)

    save()
    for idx, config in enumerate(selected, 1):
        case = dict(config)
        case["args"] = list(case.pop("flags"))
        case["outputs"] = [name for name in
                           case.get("expected_outputs", {}).get("required_files", [])
                           if name != "log"]
        case["runs"] = {}
        case["comparisons"] = {}
        ident = case.get("id")
        if not isinstance(ident, str) or not re.fullmatch(r"[a-zA-Z0-9_\-]{2,96}", ident):
            raise ValueError(f"Unsafe case ID: {ident!r}")
        allowed_flags(case["args"])
        flags, missing = resolve_fixture_flags(case["args"])
        case["resolved_flags"] = flags
        directory = output / ident
        directory.mkdir(parents=True)
        print(f"[{idx}/{len(selected)}] {ident}", flush=True)
        blocked = blocked_capabilities(case, ocl, set(args.capability))
        if missing or blocked:
            reasons = []
            if missing:
                reasons.append("Missing fixture(s): " + ", ".join(missing))
            if blocked:
                reasons.append("Unsupported by this OpenCL build: " +
                               ", ".join(blocked))
            for engine in ["ocl", *variants]:
                case["runs"][engine] = {
                    "status": "SKIP", "reason": "; ".join(reasons),
                    "gpu_verified": False}
            case["skip_reason"] = "; ".join(reasons)
        else:
            for engine in ["ocl", *variants]:
                # This is a documented architectural exclusion, not a
                # numerical failure: LOW_MEM requires reduced FFT symmetry.
                # Retain the reference run, but never claim this CUDA mode
                # was exercised for the non-reduced case.
                if (engine in {"adda_low_mem", "adda_low_mem_double"}
                        and "-no_reduced_fft" in flags):
                    case["runs"][engine] = {
                        "status": "SKIP",
                        "reason": "CUDA LOW_MEM explicitly requires reduced FFT symmetry; -no_reduced_fft is unsupported",
                        "gpu_verified": False,
                    }
                    print(f"  {engine}: SKIP unsupported -no_reduced_fft", flush=True)
                    continue
                # The existing SLICE/LOW_MEM MatVec v1 has no reflected
                # surface convolution, unlike CUDA FULL. Record coverage
                # exclusion instead of invoking a deliberately unsupported
                # mode and calling its expected rejection a numerical FAIL.
                if (engine in {"adda_cuda_slice", "adda_single_slice",
                               "adda_low_mem", "adda_low_mem_double"}
                        and any(flag in flags for flag in ("-surf", "-surface"))):
                    case["runs"][engine] = {
                        "status": "SKIP",
                        "reason": "CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection",
                        "gpu_verified": False,
                    }
                    print(f"  {engine}: SKIP unsupported surface mode", flush=True)
                    continue
                exe = ocl if engine == "ocl" else cuda_dir / (engine + ".exe")
                destination = directory / engine
                if destination.exists():
                    raise FileExistsError(destination)
                timeout = float(case.get("budget", {}).get("timeout_s", args.timeout))
                if args.timeout is not None:
                    timeout = min(timeout, args.timeout)
                if not math.isfinite(timeout) or timeout <= 0:
                    raise ValueError(f"Invalid timeout for {ident}: {timeout}")
                entry = execute(engine, exe, case, destination, flags, timeout,
                                args.enable_cuda_feature)
                case["runs"][engine] = entry
                print(f"  {engine}: {entry['status']} "
                      f"GPU={entry.get('gpu_verified')} {entry.get('reason','')}", flush=True)
        run_manifest["cases"].append(case)
        save()
        compare_case(case, strict_gpu_proof=not args.allow_unverified_gpu)
        save()
        (output / "REPORT.md").write_text(report_markdown(run_manifest), encoding="utf-8")
        if args.stop_on_fail and any(x["status"] == "FAIL"
                                     for x in case["comparisons"].values()):
            print("STOP_ON_FAIL", ident, flush=True)
            break
    counts = Counter(m["status"] for c in run_manifest["cases"]
                     for m in c.get("comparisons", {}).values())
    print("VALIDATION_RESULTS", dict(counts), flush=True)
    print("MANIFEST", output / "run_manifest.json")
    print("REPORT", output / "REPORT.md")
    if counts["FAIL"]:
        return 1
    if counts["SKIP"]:
        return 2
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("Smoke", "Core", "Full"), default="Smoke")
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--case-id", action="append", dest="case_ids", default=[],
                   help="Run only the selected case; repeat to select more")
    p.add_argument("--opencl-exe", help="Absolute location of compiled adda_ocl.exe")
    p.add_argument("--cuda-bin-dir", type=Path, default=DEFAULT_CUDA_DIR)
    p.add_argument("--cuda-variants", nargs="+", default=["adda_cuda"])
    p.add_argument("--results", type=Path)
    p.add_argument("--timeout", type=float, default=None,
                   help="Optional ceiling on each case's configured timeout")
    p.add_argument("--allow-unverified-gpu", action="store_true",
                   help="Diagnostic only; does not prove both backends are GPU")
    p.add_argument("--capability", action="append", default=[],
                   help="Explicitly enable a capability omitted by build detection")
    p.add_argument("--enable-cuda-feature", action="append", default=[],
                   help="Enable an ADDA_CUDA_* optional path for CUDA only; OpenCL remains official baseline")
    p.add_argument("--stop-on-fail", action="store_true")
    args = p.parse_args()
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        p.error("timeout ceiling must be positive")
    if not args.cases.is_file():
        p.error(f"Case specification not found: {args.cases}")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"VALIDATION_ERROR: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
