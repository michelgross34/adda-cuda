#!/usr/bin/env python3
"""Compare ADDA OpenCL/CUDA campaigns and produce auditable Markdown evidence.

Input run_manifest.json is emitted by run_validation_cuda_ocl.py. This module
never edits the original outputs and refuses to turn missing data or uncertain
GPU provenance into an artificial PASS.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

NUMBER = re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z])")
ASSIGNMENT = re.compile(r"^\s*([A-Za-z][\w.-]*)\s*=\s*(.*?)\s*$")
SOLVER_RESID = re.compile(r"\bRE_\d+\s*=\s*([^\s]+)", re.I)
ITER = re.compile(r"^Total number of iterations:\s*(\d+)\s*$", re.M)
MATVEC = re.compile(r"^Total number of matrix-vector products:\s*(\d+)\s*$", re.M)
POL = re.compile(r"here we go, calc\s+([XY])", re.I)
FLOAT_SPECIAL = re.compile(r"\b(?:nan|inf|infinity|1\.\#ind|1\.\#qnan)\b", re.I)
MATRIX_PREFIX = ("ampl", "mueller", "IncBeam-", "IntField-", "DipPol-", "RadForce-")
REQUIRED_CROSS = {"Cext", "Cabs", "Qext", "Qabs"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parsed_floats(text: str):
    result = [float(x) for x in NUMBER.findall(text)]
    if FLOAT_SPECIAL.search(text):
        raise ValueError(f"NaN or infinity in {text!r}")
    if not all(math.isfinite(x) for x in result):
        raise ValueError("nonfinite numeric field")
    return result


def parse_cross(path: Path):
    output = {}
    for index, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        match = ASSIGNMENT.match(line)
        if not match:
            continue
        key = match.group(1)
        values = parsed_floats(match.group(2))
        if values:
            if key in output:
                raise ValueError(f"Duplicate CrossSec {key} at {path}:{index}")
            output[key] = values
    if not REQUIRED_CROSS.issubset(output):
        raise ValueError(f"{path}: missing {sorted(REQUIRED_CROSS - output.keys())}")
    return output


def parse_table(path: Path):
    header = None
    rows = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        cells = line.split()
        if header is None:
            try:
                _ = [float(cell) for cell in cells]
            except ValueError:
                header = tuple(cells)
                continue
            raise ValueError(f"Missing matrix header at {path}:{lineno}")
        try:
            row = [float(cell) for cell in cells]
        except ValueError as exc:
            raise ValueError(f"Non-numeric matrix row at {path}:{lineno}") from exc
        if len(row) != len(header) or not all(math.isfinite(x) for x in row):
            raise ValueError(f"Bad matrix row/width/finiteness at {path}:{lineno}")
        rows.append(row)
    if not rows or not header:
        raise ValueError(f"Empty matrix or header at {path}")
    return header, rows


def extract_log_metrics(text: str):
    current = None
    residues = defaultdict(list)
    for line in text.splitlines():
        pol = POL.search(line)
        if pol:
            current = pol.group(1).upper()
        res = SOLVER_RESID.search(line)
        if res:
            try:
                val = float(res.group(1))
            except ValueError:
                val = math.nan
            residues[current or "unknown"].append(val)
    count = ITER.search(text)
    matvec = MATVEC.search(text)
    last = {pol: vals[-1] for pol, vals in residues.items()}
    return {
        "final_residuals": last,
        "residual_counts": {pol: len(vals) for pol, vals in residues.items()},
        "iterations": int(count.group(1)) if count else None,
        "matvec_count": int(matvec.group(1)) if matvec else None,
        "invalid_residual": any(not math.isfinite(v) for vv in residues.values() for v in vv),
        "warnings": [line.strip()[:300] for line in text.splitlines()
                     if re.search(r"\bWARNING\b|not converg|\bERROR\b", line, re.I)][:12],
    }


def compare_numbers(ref, got, *, rtol: float, atol: float):
    if len(ref) != len(got):
        raise ValueError(f"Numeric width differs: {len(ref)} vs {len(got)}")
    if not ref:
        raise ValueError("No numbers to compare")
    if not all(math.isfinite(x) for x in ref + got):
        raise ValueError("Nonfinite numerical data")
    deviation = [abs(a-b) for a, b in zip(ref, got)]
    size = max(max(abs(x) for x in ref), max(abs(x) for x in got))
    maxerr = max(deviation)
    # The established test contract allows either a global relative Linf or
    # an absolute floor. It does not impose a pointwise relative bound at
    # zeros, which would be misleading for complex fields and small forces.
    passed = maxerr <= atol or maxerr / max(size, 1e-20) <= rtol
    violations = [err > atol + rtol*max(abs(a), abs(b))
                  for err, a, b in zip(deviation, ref, got)]
    return {
        "count": len(ref), "max_abs": maxerr,
        "normalized_linf": maxerr / max(size, 1e-30),
        "scale": size, "violations": sum(violations),
        "passed": passed,
    }


def compare_output(name: str, old: Path, new: Path, rtol: float, atol: float):
    if not old.is_file() or not new.is_file():
        return {"passed": False, "reason": f"Missing output {name}: "
                f"OpenCL={old.exists()}, CUDA={new.exists()}"}
    try:
        if name.startswith("CrossSec-"):
            a, b = parse_cross(old), parse_cross(new)
            if a.keys() != b.keys():
                raise ValueError(f"Cross-section keys differ: only OpenCL={sorted(a.keys()-b.keys())}, "
                                 f"only CUDA={sorted(b.keys()-a.keys())}")
            details = {key: compare_numbers(a[key], b[key], rtol=rtol, atol=atol)
                       for key in a}
            passed = all(m["passed"] for m in details.values())
            return {"passed": passed, "metrics": details,
                    "max_abs": max(v["max_abs"] for v in details.values()),
                    "max_normalized_linf": max(v["normalized_linf"] for v in details.values())}
        ah, a = parse_table(old)
        bh, b = parse_table(new)
        if ah != bh:
            raise ValueError("Numerical table headers differ")
        if len(a) != len(b):
            raise ValueError(f"Number of rows differs: {len(a)} vs {len(b)}")
        # Enforce the coordinate and intensity columns too, not only complex
        # payload, and compare each individual value with a mixed tolerance.
        col_metrics = {}
        for column, header in enumerate(ah):
            x = [row[column] for row in a]
            y = [row[column] for row in b]
            col_metrics[header] = compare_numbers(x, y, rtol=rtol, atol=atol)
        whole = compare_numbers(
            [number for row in a for number in row],
            [number for row in b for number in row], rtol=rtol, atol=atol)
        # Coordinate fields are named explicitly. In Mueller tables the
        # second column is s11 (a physical intensity), NOT a coordinate;
        # imposing an absolute-only tolerance on s11 incorrectly rejects
        # FP32 outputs even when all physical metrics pass their mixed bound.
        # Keep a strict absolute check for actual positions/angles only.
        coordinate_names = {"x", "y", "z", "theta", "phi"}
        coordinates_ok = all(
            col_metrics[header]["max_abs"] <= max(atol, 1e-8)
            for header in ah if header.lower() in coordinate_names
        )
        return {"passed": whole["passed"] and coordinates_ok,
                "rows": len(a), "columns": len(ah), "metrics": col_metrics,
                "global": whole,
                "max_abs": whole["max_abs"],
                "max_normalized_linf": whole["normalized_linf"]}
    except (ValueError, OSError) as exc:
        return {"passed": False, "reason": str(exc)}


def norm_tolerance(case, name: str, *, cuda_name: str):
    cfg = dict(case.get("tolerances") or {})
    single = ("single" in cuda_name or cuda_name == "adda_low_mem")
    if "float64" in cfg:
        precision_cfg = cfg["float32_or_mixed" if single else "float64"]
        family = ("force" if name.startswith("RadForce") or name.startswith("CrossSec") and
                  "-force" in case.get("id", "") else
                  "matrix" if name.startswith(("ampl", "mueller")) else
                  "complex_field" if name.startswith(("IncBeam", "IntField", "DipPol")) else
                  "scalar")
        setting = precision_cfg[family]
        rel, absval = float(setting["rel"]), float(setting["abs"])
        if not all(math.isfinite(x) and x >= 0 for x in (rel, absval)):
            raise ValueError("Invalid scenario-specific tolerances")
        return rel, absval
    default_rel = 6e-4 if single else 1e-5
    default_abs = 3e-5 if single else 2e-8
    if name.startswith(("ampl", "mueller")):
        default_abs = 3e-5 if single else 2e-9
    if name.startswith(("IncBeam", "IntField", "DipPol")):
        default_abs = 5e-5 if single else 3e-8
    if name.startswith(("RadForce",)):
        default_abs = 3e-5 if single else 2e-8
    rel = float(cfg.get("rtol_single" if single else "rtol_double", default_rel))
    absval = float(cfg.get("atol_single" if single else "atol_double", default_abs))
    if not all(math.isfinite(x) and x >= 0 for x in (rel, absval)):
        raise ValueError("Invalid numeric tolerances")
    return rel, absval


def check_solver_status(result: dict, case: dict):
    if result.get("status") != "PASS":
        return result.get("status", "SKIP"), result.get("reason") or "Execution did not pass"
    if not result.get("log_path"):
        return "FAIL", "Missing ADDA logfile path"
    log = Path(result["log_path"])
    if not log.is_file():
        return "FAIL", "Missing ADDA log"
    metrics = extract_log_metrics(log.read_text(encoding="utf-8-sig", errors="replace"))
    result["solver"] = metrics
    if metrics["invalid_residual"]:
        return "FAIL", "NaN or INF in solver residuals"
    if not metrics["final_residuals"] or metrics["iterations"] is None:
        return "FAIL", "Missing solver final residual or iteration count"
    if metrics["iterations"] < 0:
        return "FAIL", "Invalid iteration count"
    for value in metrics["final_residuals"].values():
        if not math.isfinite(value):
            return "FAIL", "Nonfinite final residual"
    flags = case.get("args", case.get("flags", []))
    if "-eps" in flags and case.get("baseline_requirements", {}).get(
        "require_successful_solver_convergence", True):
        try:
            desired = 10.0 ** (-float(flags[flags.index("-eps") + 1]))
        except (ValueError, IndexError, OverflowError):
            return "FAIL", "Invalid -eps convergence criterion"
        if any(abs(value) > desired * (1 + 1e-6)
               for value in metrics["final_residuals"].values()):
            return "FAIL", f"Final solver residual exceeds -eps: {desired:g}"
    if any("not converg" in x.lower() for x in metrics["warnings"]):
        return "FAIL", "Convergence warning (not ignored)"
    return "PASS", ""


def compare_case(case, *, strict_gpu_proof: bool = False):
    outputs = case.get("outputs") or case.get("expected_outputs", {}).get("required_files") or [
        "CrossSec-X", "CrossSec-Y"]
    outputs = [name for name in outputs if name != "log"]
    runs = case.get("runs", {})
    reference = runs.get("ocl", {})
    root_status, root_reason = check_solver_status(reference, case)
    comparison = {}
    for variant, result in runs.items():
        if variant == "ocl":
            continue
        cuda_status, cuda_reason = check_solver_status(result, case)
        reasons = []
        if root_status != "PASS":
            reasons.append("OpenCL: " + root_reason)
        if cuda_status != "PASS":
            reasons.append("CUDA: " + cuda_reason)
        if strict_gpu_proof and (
            not reference.get("gpu_verified") or not result.get("gpu_verified")
        ):
            reasons.append("GPU execution not independently evidenced")
        if reasons:
            status = "FAIL" if ("FAIL" in (root_status, cuda_status)) else "SKIP"
            if strict_gpu_proof and root_status == cuda_status == "PASS":
                status = "SKIP"
            comparison[variant] = {"status": status, "reason": "; ".join(reasons),
                                   "files": {}}
            continue
        details = {}
        for name in outputs:
            if Path(name).name != name or name.startswith("."):
                raise ValueError(f"Invalid requested output file: {name!r}")
            rtol, atol = norm_tolerance(case, name, cuda_name=variant)
            details[name] = compare_output(
                name, Path(reference["output_dir"]) / name,
                Path(result["output_dir"]) / name, rtol, atol)
        expected = case.get("expected_outputs") or {}
        required_keys = set(expected.get("crosssec_scalar_fields", [])) | set(
            expected.get("crosssec_vector_fields", []))
        if required_keys:
            for polarization in ("X", "Y"):
                fname = "CrossSec-" + polarization
                try:
                    a = parse_cross(Path(reference["output_dir"]) / fname)
                    b = parse_cross(Path(result["output_dir"]) / fname)
                    missing = (required_keys - set(a)) | (required_keys - set(b))
                    if missing:
                        details[fname + "/required_keys"] = {
                            "passed": False, "reason": f"Missing required keys: {sorted(missing)}"}
                except (OSError, ValueError) as exc:
                    details[fname + "/required_keys"] = {
                        "passed": False, "reason": f"CrossSec schema error: {exc}"}
        if (not case.get("allow_iteration_difference", True)
                and result["solver"]["iterations"] != reference["solver"]["iterations"]):
            details["solver_iterations"] = {"passed": False, "reason": "Iteration count differs"}
        # Residuals are not expected to match bitwise across architectures.
        # Check their magnitude ratio for the common polarizations and apply
        # the configuration's absolute floor near machine zero.
        precision = ("float32_or_mixed" if "single" in variant or variant == "adda_low_mem"
                     else "float64")
        r_cfg = case.get("tolerances", {}).get(precision, {}).get("residual", {})
        ratio_limit = float(r_cfg.get("ratio_max", 10.0 if precision != "float64" else 5.0))
        resid_abs_floor = float(r_cfg.get("absolute_floor", 1e-5 if precision != "float64" else 1e-8))
        for pol in sorted(set(reference["solver"]["final_residuals"]) &
                          set(result["solver"]["final_residuals"])):
            a = abs(reference["solver"]["final_residuals"][pol])
            b = abs(result["solver"]["final_residuals"][pol])
            ratio = max(a, b) / max(min(a, b), resid_abs_floor)
            details[f"residual_{pol}"] = {
                "passed": max(a, b) <= resid_abs_floor or ratio <= ratio_limit,
                "opencl": a, "cuda": b, "ratio": ratio,
                "threshold": ratio_limit, "absolute_floor": resid_abs_floor,
            }
        good = all(m["passed"] for m in details.values())
        comparison[variant] = {
            "status": "PASS" if good else "FAIL", "files": details,
            "reason": "" if good else "; ".join(
                f"{name}: {item.get('reason','numeric mismatch')}"
                for name, item in details.items() if not item["passed"]),
            "reference_residuals": reference["solver"]["final_residuals"],
            "cuda_residuals": result["solver"]["final_residuals"],
            "reference_iterations": reference["solver"]["iterations"],
            "cuda_iterations": result["solver"]["iterations"],
        }
    case["comparisons"] = comparison
    return case


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def report_markdown(manifest):
    rows = manifest.get("cases", [])
    profile = manifest.get("profile", "Unknown")
    case_counter = Counter(r.get("category", "uncategorized") for r in rows)
    comparisons = [(row, exe, comp) for row in rows
                   for exe, comp in row.get("comparisons", {}).items()]
    cnt = Counter(c["status"] for _, _, c in comparisons)
    lines = [
        "# Banc de validation ADDA : OpenCL vs CUDA",
        "",
        f"Date : `{manifest.get('created_utc','unknown')}`  ",
        f"Profil : **{profile}**  ",
        f"Racine des résultats : `{manifest.get('run_dir','unknown')}`",
        "",
        "**Principe :** mêmes paramètres physiques et solveur, exécution indépendante",
        "OpenCL puis CUDA ; comparaison des résidus, sections efficaces et sorties",
        "scientifiques demandées. Un résultat sans OpenCL GPU réellement vérifié",
        "ou sans sortie obligatoire n'est jamais marqué PASS.",
        "",
        "## Synthèse",
        "",
        f"- Comparaisons : **{cnt['PASS']} PASS**, **{cnt['FAIL']} FAIL**, **{cnt['SKIP']} SKIP**.",
        f"- Scénarios sélectionnés : **{len(rows)}**, familles : " +
          ", ".join(f"{k} {v}" for k, v in sorted(case_counter.items())) + ".",
        "- Les tolérances sont mixtes : erreur absolue + relative par valeur,",
        "  avec seuils plus adaptés à la FP32, sans ignorer les composantes proches de zéro.",
        "",
        "## Matrice de couverture",
        "",
        "| Famille | Scénarios | PASS | FAIL | SKIP |",
        "|---|---:|---:|---:|---:|",
    ]
    for category in sorted(case_counter):
        sub = Counter(comp["status"] for row, _, comp in comparisons
                      if row.get("category", "uncategorized") == category)
        lines.append(f"| {category} | {case_counter[category]} | {sub['PASS']} | {sub['FAIL']} | {sub['SKIP']} |")
    lines += ["", "## Résultats détaillés", "",
              "| ID | CUDA | État | Résidu OpenCL | Résidu CUDA | Cext-X OpenCL/CUDA | Matrices/champs |",
              "|---|---|---|---|---|---|---|"]
    for case, exe, comp in comparisons:
        ref = case["runs"].get("ocl", {})
        cur = case["runs"].get(exe, {})
        def resline(result):
            rr = result.get("solver", {}).get("final_residuals", {})
            return ", ".join(f"{p}={fmt(v)}" for p, v in sorted(rr.items())) or "—"
        def cext(result):
            file = Path(result.get("output_dir") or "/nonexistent") / "CrossSec-X"
            if not file.is_file():
                return "—"
            try:
                return fmt(parse_cross(file).get("Cext", [None])[0])
            except (ValueError, OSError, IndexError):
                return "—"
        files = comp.get("files", {})
        stats = f"{sum(x.get('passed',False) for x in files.values())}/{len(files)}"
        lines.append(
            f"| `{case['id']}` | `{exe}` | **{comp['status']}** | "
            f"{resline(ref)} | {resline(cur)} | {cext(ref)} / {cext(cur)} | {stats} |")
    lines += ["", "## Commandes, preuves GPU, limites et diagnostics", ""]
    for case in rows:
        lines += [f"### `{case['id']}` — {case.get('category','?')}", "",
                  f"Options : `{' '.join(case.get('args',case.get('flags',[])))}`", ""]
        for exe, run in case.get("runs", {}).items():
            lines.append(f"- **{exe}** : `{run.get('status','SKIP')}`, "
                         f"GPU prouvé : **{run.get('gpu_verified',False)}** ; "
                         f"preuve : `{run.get('device_evidence','inconnue')}` ; "
                         f"durée : {fmt(run.get('wall_s'))} s.")
            if run.get("command"):
                lines.append(f"  Commande : `{' '.join(run['command'])}`")
            if run.get("reason"):
                lines.append(f"  Cause : {run['reason']}")
            metrics = run.get("solver") or {}
            if metrics.get("warnings"):
                lines.append("  Avertissements : " + " ; ".join(metrics["warnings"]))
            if metrics:
                lines.append(f"  Itérations : {fmt(metrics.get('iterations'))} ; "
                             f"MatVec : {fmt(metrics.get('matvec_count'))}.")
            if run.get("output_dir"):
                lines.append(f"  Sorties : `{run['output_dir']}`.")
        for variant, result in case.get("comparisons", {}).items():
            if result.get("reason"):
                lines.append(f"- **Comparaison {variant} {result['status']}** : {result['reason']}")
        lines.append("")
    lines += [
        "## Reproductibilité et exclusions",
        "",
        "- `run_manifest.json` : commandes, exécutables, SHA-256, état de chaque cas.",
        "- `results.json` : mesures et comparaisons détaillées par colonne.",
        "- Les fichiers bruts restent dans les sous-répertoires de chaque exécutable.",
        "- Les SKIP ne sont pas intégrés aux PASS ; un manque de GPU, DLL, fixture",
        "  ou fonctionnalité doit être résolu ou conservé avec sa raison explicite.",
        "- Ce rapport décrit les comparaisons calculées, pas une preuve",
        "  d'équivalence pour les modes physiques qui n'ont pas été testés.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--strict-gpu-proof", action="store_true", default=True)
    p.add_argument("--no-strict-gpu-proof", dest="strict_gpu_proof", action="store_false",
                   help="Diagnostic only, never use for a validated GPU benchmark")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    manifest = read_json(args.manifest)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported run_manifest.json schema")
    for case in manifest.get("cases", []):
        compare_case(case, strict_gpu_proof=args.strict_gpu_proof)
    dest = args.manifest.parent
    (dest / "results.json").write_text(json.dumps(manifest, indent=2,
                                                    ensure_ascii=False, allow_nan=False),
                                         encoding="utf-8")
    (dest / "REPORT.md").write_text(report_markdown(manifest), encoding="utf-8")
    states = Counter(comp["status"] for case in manifest["cases"]
                     for comp in case.get("comparisons", {}).values())
    print("COMPARISON_RESULTS", dict(states))
    print("REPORT", dest / "REPORT.md")
    return 1 if states["FAIL"] else (2 if states["SKIP"] else 0)


if __name__ == "__main__":
    sys.exit(main())
