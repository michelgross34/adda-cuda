#!/usr/bin/env python3
"""Independent official ADDA OpenCL vs split CUDA, CUDA-only CLI options.

No existing campaign is modified. A fresh --output is mandatory. PASS requires
the established numerical comparator AND independent runtime activation proof.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from compare_results import compare_case  # type: ignore
from run_validation_cuda_ocl import (  # type: ignore
    execute, verified_official_reference, executable_version,
)

OFFICIAL = ROOT / "build_reference_adda_8f550a7/release/bin/adda_ocl.exe"
CUDA_DIR = ROOT / "build_validation_bessel_fortran/bin"
OUTPUT = ROOT / "tests/results_validation_cuda_only_options_20261115"
CASES = (
    ("precon_none", ["-precon", "none"], "none"),
    ("precon_lanier", ["-precon", "lanier"], "lanier"),
    ("reliable_resid", ["-reliable_resid"], "reliable"),
    ("reliable_resid_force_restart", ["-reliable_resid_force_restart"], "force_restart"),
)
FLAGS = [
    "-grid", "16", "-shape", "sphere", "-m", "2.0", "0.5",
    "-eps", "6", "-maxiter", "300", "-iter", "bcgs2",
    "-int", "poi", "-pol", "ldr", "-sym", "no", "-scat_matr", "none",
    "-store_int_field",
]


def sha256(file: Path) -> str:
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def logtext(run: dict) -> str:
    p = Path(run["log_path"])
    return p.read_text(encoding="utf-8-sig", errors="replace") if p.is_file() else ""


def activation(kind: str, text: str, plain_text: str, *, precision: str) -> tuple[bool, str]:
    low = text.lower()
    if kind == "lanier":
        found = re.search(r"CUDA right preconditioner: homogeneous Chan/Lanier reference", text, re.I)
        no_reference = not re.search(r"CUDA right preconditioner: homogeneous Chan/Lanier reference", plain_text, re.I)
        return bool(found and no_reference), "Lanier initialization marker with no corresponding baseline marker" if found and no_reference else "Lanier initialization marker absent or present in baseline"
    if kind == "none":
        disabled = "CUDA right preconditioner:" not in text and "CUDA right preconditioner:" not in plain_text
        return disabled, "Explicit none parses and no CUDA preconditioner activation marker (negative control)" if disabled else "Unexpected preconditioner marker"
    if precision != "fp32":
        return False, "Reliable-residual controller exists only in CUDA FP32; FP64 is not an applicable activation"
    checks = re.findall(r"reliable residual at iteration\s+\d+:.*", text, re.I)
    plain_checks = re.findall(r"reliable residual at iteration\s+\d+:.*", plain_text, re.I)
    if not checks or plain_checks:
        return False, "No unique reliable true-residual marker, or baseline also executes controller"
    if kind == "force_restart":
        forced = [ln for ln in checks if re.search(r"; restarted\s*$", ln, re.I)]
        if not forced:
            return False, "True-residual checks observed, but no actual '; restarted' event"
        return True, f"{len(checks)} true-residual checks; {len(forced)} observed Krylov restarts"
    return True, f"{len(checks)} true-residual checks unique to -reliable_resid"


def make_case(case_id: str, variant: str, ref: dict, cuda: dict) -> dict:
    # Reuse the exact established 20261115 manifest tolerances, not ad-hoc thresholds.
    source = json.loads((ROOT / "tests/validation_cases.json").read_text(encoding="utf-8"))
    original = next(c for c in source["cases"] if c["id"] == "smoke_qmr_sphere8_fields")
    return {
        "id": case_id,
        "flags": FLAGS,
        "outputs": ["CrossSec-X", "CrossSec-Y", "IntField-X", "IntField-Y"],
        "tolerances": original["tolerances"],
        "expected_outputs": {"required_files": ["log", "CrossSec-X", "CrossSec-Y",
                                              "IntField-X", "IntField-Y"],
                             "crosssec_scalar_fields": ["Cext", "Cabs", "Qext", "Qabs"]},
        "baseline_requirements": {"require_successful_solver_convergence": True},
        "runs": {"ocl": dict(ref), variant: dict(cuda)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--official", type=Path, default=OFFICIAL)
    parser.add_argument("--cuda-dir", type=Path, default=CUDA_DIR)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--mreal", type=float, default=2.0)
    parser.add_argument("--mimag", type=float, default=0.5)
    parser.add_argument("--eps", type=int, default=6)
    parser.add_argument("--precision", choices=("both", "fp32", "fp64"), default="both")
    parser.add_argument("--only", choices=("all", *(name for name, _, _ in CASES)), default="all")
    args = parser.parse_args()
    FLAGS[1] = str(args.grid)
    FLAGS[5], FLAGS[6] = str(args.mreal), str(args.mimag)
    FLAGS[8] = str(args.eps)
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Refuse overwrite of existing results directory: {out}")
    if not out.is_relative_to(ROOT / "tests"):
        parser.error("Result directory must be a new directory under tests/")
    out.mkdir(parents=True)
    doc = {"date_utc": datetime.now(timezone.utc).isoformat(),
           "official_commit": "8f550a7786bd4cff5abf3cb2f2180690a08e1157",
           "physics_flags": FLAGS, "results": [], "errors": []}
    try:
        doc["official_provenance"] = verified_official_reference(args.official.resolve())
    except Exception as exc:
        doc["errors"].append(f"Official reference provenance BLOCKED: {exc}")
    engines = {"ocl": args.official.resolve(),
               "fp64": args.cuda_dir.resolve() / "adda_cuda.exe",
               "fp32": args.cuda_dir.resolve() / "adda_cuda_single.exe"}
    doc["binaries"] = {k: executable_version(v) for k, v in engines.items()}
    cache = args.cuda_dir.parent / "CMakeCache.txt"
    doc["split_fortran_cache"] = {
        "path": str(cache), "sha256": sha256(cache) if cache.is_file() else None,
        "split_on": "ADDA_CUDA_SPLIT_BACKEND:UNINITIALIZED=ON" in cache.read_text(errors="replace") if cache.is_file() else False,
        "fortran_on": "ADDA_NO_FORTRAN:BOOL=OFF" in cache.read_text(errors="replace") if cache.is_file() else False,
    }
    try:
        if doc["errors"] or not all(x.get("exists") for x in doc["binaries"].values()):
            raise RuntimeError("Missing official provenance or binary")
        if not doc["split_fortran_cache"]["split_on"] or not doc["split_fortran_cache"]["fortran_on"]:
            raise RuntimeError("CUDA build is not proven split + Fortran enabled")
        # One independent official run shared by all CUDA-only option trials;
        # no CUDA-only flag ever reaches the upstream executable.
        reference = execute("ocl", engines["ocl"], {}, out / "official_ocl", FLAGS, args.timeout)
        doc["official_run"] = reference
        plain = {}
        for precision, variant in (("fp64", "adda_cuda"), ("fp32", "adda_cuda_single")):
            if args.precision not in ("both", precision):
                continue
            plain[precision] = execute(variant, engines[precision], {},
                                       out / (precision + "_plain"),
                                       FLAGS, args.timeout)
        doc["cuda_plain_runs"] = plain
        for precision, variant in (("fp64", "adda_cuda"), ("fp32", "adda_cuda_single")):
            if args.precision not in ("both", precision):
                continue
            for name, option, kind in CASES:
                if args.only not in ("all", name):
                    continue
                run = execute(variant, engines[precision], {},
                              out / (precision + "_" + name),
                              FLAGS + option, args.timeout)
                case = make_case(precision + "_" + name, variant, reference, run)
                compared = compare_case(case)
                comparison = compared["comparisons"][variant]
                observed, evidence = activation(kind, logtext(run),
                                                logtext(plain[precision]), precision=precision)
                base = make_case(precision + "_plain", variant, reference, plain[precision])
                plain_comp = compare_case(base)["comparisons"][variant]
                status = "PASS" if (
                    run["status"] == "PASS" and comparison["status"] == "PASS"
                    and plain_comp["status"] == "PASS" and observed
                ) else "SKIP" if precision == "fp64" and kind in ("reliable", "force_restart") else "FAIL"
                doc["results"].append({
                    "case": precision + "_" + name, "precision": precision,
                    "option": option, "status": status,
                    "activation_proven": observed, "activation_evidence": evidence,
                    "run": run, "comparison": comparison, "plain_comparison": plain_comp,
                })
    except Exception as exc:
        doc["errors"].append(f"BLOCKED: {type(exc).__name__}: {exc}")
    finally:
        counts = Counter(r["status"] for r in doc["results"])
        doc["counts"] = dict(counts)
        (out / "summary.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        lines = ["# CUDA-only options — isolated scientific checks", "",
                 f"Official OpenCL commit: `{doc['official_commit']}`", "",
                 "Same physical flags on official OpenCL, plain CUDA, and CUDA-only trial. "
                 "The established scientific comparator checks CrossSec, complex internal fields "
                 "and final solver residuals; PASS also requires a unique runtime activation marker.", "",
                 "| Test | Status | Activation evidence | Comparison |",
                 "|---|---|---|---|"]
        for r in doc["results"]:
            lines.append(f"| {r['case']} | **{r['status']}** | {r['activation_evidence']} | "
                         f"{r['comparison']['status']} |")
        lines += ["", "Counts: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
                  "", "Errors: " + ("; ".join(doc["errors"]) or "none"), "",
                  "Exact executable SHA256, commands, stdout/stderr, device evidence, "
                  "per-output tolerance metrics and residuals: `summary.json` and individual run directories.", ""]
        (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"Results {out}: {dict(counts)}; errors: {doc['errors']}")
    return 1 if doc["errors"] or any(r["status"] == "FAIL" for r in doc["results"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
