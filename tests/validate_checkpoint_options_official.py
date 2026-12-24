#!/usr/bin/env python3
"""Two-stage checkpoint read/write against pinned ADDA OpenCL and CUDA Fortran.

Creates a *new*, never overwritten tests/results_validation_checkpoint_official_20261115.
Three runs per engine: baseline, save, resume. No numerical PASS without
checkpoint load marker and CrossSec-Y/residual agreement.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/results_validation_checkpoint_official_20261115"
REPORT = ROOT / "doc/CHECKPOINT_OPTIONS_OFFICIELLES_20261115.md"
SHA = "8f550a7786bd4cff5abf3cb2f2180690a08e1157"
ENGINES = {
    "official_ocl": ROOT / "build_reference_adda_8f550a7/release/bin/adda_ocl.exe",
    "cuda_fp64_split_fortran": ROOT / "build_validation_bessel_fortran/bin/adda_cuda.exe",
    "cuda_fp32_split_fortran": ROOT / "build_validation_bessel_fortran/bin/adda_cuda_single.exe",
}
FLAGS = ["-grid", "8", "-shape", "sphere", "-m", "1.5", "0.1", "-eps", "4", "-maxiter", "250",
         "-iter", "bcgs2", "-int", "poi", "-pol", "ldr", "-sym", "enf", "-scat_matr", "none"]
RE = re.compile(r"RE_(\d+)\s*=\s*([\d.eE+\-]+)")
VAL = re.compile(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*=\s*([+-]?[\d.eE+\-]+)", re.M)


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_run(d):
    log = (d / "log").read_text(encoding="utf-8", errors="replace") if (d / "log").exists() else ""
    cross = (d / "CrossSec-Y").read_text(encoding="utf-8", errors="replace") if (d / "CrossSec-Y").exists() else ""
    vals = {k: float(v) for k, v in VAL.findall(cross)}
    residuals = [[int(i), float(v)] for i, v in RE.findall(log)]
    return {"log_exists": bool(log), "crosssec_y": vals, "residuals": residuals,
            "opencl_gpu_marker": "Using OpenCL device NVIDIA" in log,
            "cuda_incident_marker": "Incident field backend: CUDA" in log,
            "checkpoint_save_marker": "Checkpoint (iteration) saved" in log,
            "checkpoint_load_marker": "Checkpoint (iteration) loaded" in log,
            "restart_command_marker": "Simulation is continued from a checkpoint" in log,
            "log_tail": log[-1300:]}


def run(label, exe, stage, args):
    dest = OUT / label / stage
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), *FLAGS, *args, "-dir", str(dest)]
    record = {"stage": stage, "command": subprocess.list2cmdline(cmd),
              "cwd": str(exe.parent), "output_dir": str(dest)}
    try:
        p = subprocess.run(cmd, cwd=exe.parent, capture_output=True, timeout=120)
        record.update(exit_code=p.returncode,
                      stdout=(p.stdout + b"\n" + p.stderr).decode("utf-8", errors="replace")[-1800:])
    except subprocess.TimeoutExpired as e:
        record.update(exit_code="TIMEOUT", stdout=str(e))
    except OSError as e:
        record.update(exit_code="LAUNCH_FAILED", stdout=str(e))
    record.update(read_run(dest))
    return record


def within(x, y, rel=8e-4, absolute=1e-10):
    return abs(x-y) <= max(absolute, rel * max(abs(x), abs(y)))


def compare(a, b, fp32, checkpoint_save=None):
    keys = {"Cext", "Cabs", "Qext", "Qabs"}
    if not keys.issubset(a["crosssec_y"]) or not keys.issubset(b["crosssec_y"]):
        return False, "missing Cext/Cabs/Qext/Qabs in CrossSec-Y"
    tol = 3e-4 if fp32 else 3e-7
    for key in keys:
        if not within(a["crosssec_y"][key], b["crosssec_y"][key], tol, 1e-9):
            return False, f"{key} mismatch: {a['crosssec_y'][key]} vs {b['crosssec_y'][key]}"
    if not a["residuals"]:
        return False, "missing direct residual history"
    resumed_without_iterations = bool(not b["residuals"] and b["checkpoint_load_marker"] and
                                     b["restart_command_marker"] and checkpoint_save and
                                     checkpoint_save["residuals"] and b["log_exists"] and
                                     b["crosssec_y"])
    if not b["residuals"] and not resumed_without_iterations:
        return False, "missing residual history without proven checkpoint state"
    ra = a["residuals"][-1][1]
    rb = (checkpoint_save["residuals"][-1][1] if resumed_without_iterations else b["residuals"][-1][1])
    if ra > 1e-4 or rb > 1e-4:
        return False, f"unconverged residuals: {ra}, {rb}"
    if not within(ra, rb, 0.04 if fp32 else 0.004, 1e-9):
        return False, f"final residual mismatch: {ra} vs {rb}"
    return True, ("all four CrossSec-Y quantities agree; resumed with zero new iterations, converged residual "
                  "taken from verified checkpoint save" if resumed_without_iterations else
                  "all four CrossSec-Y quantities and converged final residual agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-own-results", action="store_true",
                        help="Reassess this script's existing unique result folder and execute only missing resume runs")
    args = parser.parse_args()
    if OUT.exists() and not args.continue_own_results:
        sys.exit(f"Refusing to overwrite existing checkpoint results: {OUT}")
    if REPORT.exists() and not args.continue_own_results:
        sys.exit(f"Refusing to overwrite existing checkpoint report: {REPORT}")
    commit = subprocess.check_output(["git", "-C", str(ROOT / "adda-8f550a7"), "rev-parse", "HEAD"], text=True).strip()
    if commit != SHA:
        sys.exit(f"Official reference mismatch: {commit}")
    for name, exe in ENGINES.items():
        if not exe.is_file():
            sys.exit(f"Missing executable {name}: {exe}")
    prior = None
    if args.continue_own_results:
        if not (OUT / "results.json").is_file():
            sys.exit("Missing owned results.json for --continue-own-results")
        prior = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    else:
        OUT.mkdir(parents=True, exist_ok=False)
    results = {}
    for label, exe in ENGINES.items():
        print("Testing", label, flush=True)
        folder = OUT / label / "private_checkpoint"
        base = prior["engines"][label]["stages"]["direct"] if prior else run(label, exe, "direct", [])
        save = prior["engines"][label]["stages"]["save"] if prior else run(label, exe, "save", ["-chp_dir", str(folder), "-chp_type", "always"])
        if prior:
            base.update(read_run(OUT / label / "direct"))
            save.update(read_run(OUT / label / "save"))
        chp = folder / ("chp_single.0" if "fp32" in label else "chp.0")
        checkpoint_exists = chp.exists() and chp.stat().st_size > 0
        checkpoint_hash = hash_file(chp) if checkpoint_exists else None
        old_resume = prior["engines"][label]["stages"].get("resume") if prior else None
        resume = ((old_resume or run(label, exe, "resume", ["-chp_dir", str(folder), "-chp_load"]))
                  if checkpoint_exists and save["checkpoint_save_marker"] and save["exit_code"] == 0 else None)
        if resume is not None and old_resume:
            resume.update(read_run(OUT / label / "resume"))
        checks = []
        if base["exit_code"] != 0 or save["exit_code"] != 0:
            checks.append("direct/save returned nonzero")
        if not checkpoint_exists:
            checks.append("private chp.0 absent/empty")
        if not save["checkpoint_save_marker"]:
            checks.append("save log lacks save marker")
        gpu_field = "opencl_gpu_marker" if label == "official_ocl" else "cuda_incident_marker"
        if not all(s[gpu_field] for s in (base, save)):
            checks.append("missing engine GPU backend marker on direct/save")
        if resume is None:
            status = "FAIL"
            checks.append("resume not executed: checkpoint creation unverified")
        else:
            if resume["exit_code"] != 0:
                checks.append("resume returned nonzero")
            if not resume["checkpoint_load_marker"]:
                checks.append("resume log lacks actual LOAD marker")
            if not resume["restart_command_marker"]:
                checks.append("resume log lacks resumed-simulation marker")
            if not resume[gpu_field]:
                checks.append("resume log lacks engine GPU backend marker")
            for stage, a, b in (("save/direct", base, save), ("resume/direct", base, resume)):
                equal, why = compare(a, b, "fp32" in label, checkpoint_save=save)
                if not equal:
                    checks.append(stage + ": " + why)
            status = "PASS" if not checks else "FAIL"
        results[label] = {"status":status, "issues":checks, "binary":str(exe), "sha256":hash_file(exe),
                          "checkpoint_file":str(chp), "checkpoint_sha256":checkpoint_hash,
                          "checkpoint_size":chp.stat().st_size if checkpoint_exists else 0,
                          "stages":{"direct":base, "save":save, "resume":resume}}
        print(label, status, "; ".join(checks), flush=True)
    # Cross-backend comparison is distinct from the per-engine restart checks.
    reference = results["official_ocl"]["stages"]["direct"]
    comparisons = {}
    for key in ("cuda_fp64_split_fortran", "cuda_fp32_split_fortran"):
        candidate = results[key]["stages"]["resume"]
        eq, reason = compare(reference, candidate, "fp32" in key,
                             checkpoint_save=results[key]["stages"]["save"]) if candidate else (False, "missing resumed run")
        comparisons[key] = {"status":"PASS" if eq and results[key]["status"] == "PASS" else "FAIL",
                            "detail":reason}
    payload = {"official_commit":SHA, "created_utc":datetime.now(timezone.utc).isoformat(),
               "method":"isolated direct-save-resume per-engine; no cross-engine checkpoint load",
               "flags":FLAGS, "engines":results, "comparisons":comparisons}
    (OUT / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Validation officielle des checkpoints — 15 novembre 2026", "",
             f"Référence ADDA `8f550a7` ; commit `{SHA}`. Protocole : calcul direct, sauvegarde `-chp_type always` "
             "avec `-chp_dir` privé, reprise `-chp_load`, comparaison des quatre valeurs Cext/Qext/Cabs/Qabs "
             "de CrossSec-Y et résidu final convergé.", "",
             "| Moteur | Résultat reprise | Save marker | Load marker | Checkpoint privé | Cext direct/save/reprise | Résidu direct/save/reprise |", "|---|---|---|---|---|---|---|"]
    for key,r in results.items():
        stages=r["stages"]
        def get(stage,field,sub=None):
            d=stages.get(stage)
            if not d:return "—"
            obj=d[field]
            if sub:obj=obj.get(sub)
            if field=="residuals":obj=obj[-1][1] if obj else None
            return str(obj) if obj is not None else "—"
        lines.append(f"| `{key}` | **{r['status']}** | {get('save','checkpoint_save_marker')} | {get('resume','checkpoint_load_marker')} | `{Path(r['checkpoint_file']).name}` ({r['checkpoint_size']} octets) | "
                     + " / ".join(get(s,"crosssec_y","Cext") for s in ("direct","save","resume")) + " | "
                     + " / ".join(get(s,"residuals") for s in ("direct","save","resume")) + " |")
    lines += ["", "## Comparaison à la référence officielle OpenCL", ""]
    for key,v in comparisons.items():lines.append(f"- `{key}` : **{v['status']}** ; {v['detail']}.")
    lines += ["", "## Provenance, commandes exactes et diagnostics", ""]
    for key,r in results.items():
        lines += [f"### `{key}` — {r['status']}", "", f"EXE : `{r['binary']}` ; SHA256 `{r['sha256']}`.",
                  f"Checkpoint : `{r['checkpoint_file']}` ; SHA256 `{r['checkpoint_sha256']}`.",
                  "Anomalies : " + (" ; ".join(r["issues"]) if r["issues"] else "aucune") + ".", ""]
        for stage,entry in r["stages"].items():
            if entry is None: continue
            lines += [f"#### {stage}", "", "```powershell", "Set-Location -LiteralPath " + subprocess.list2cmdline([entry["cwd"]]),
                      entry["command"], "```", "", f"Exit code : `{entry['exit_code']}` ; "
                      f"checkpoint sauvegardé `{entry['checkpoint_save_marker']}` ; chargé `{entry['checkpoint_load_marker']}` ; "
                      f"reprise déclarée `{entry['restart_command_marker']}`.", "",
                      "```text", entry["stdout"].replace("```", "'''"), "```", ""]
    lines += ["## Interprétation", "", "Un PASS reprise exige un `chp.0` non vide, les marqueurs de sauvegarde et "
              "de chargement, une commande de reprise terminée avec code zéro, les quatre valeurs `CrossSec-Y` et des résidus "
              "numériques convergés cohérents avec le calcul direct. Sur un état déjà convergé, la reprise fait zéro "
              "itération et n'émet aucun nouveau `RE_...` : le résidu affiché par la sauvegarde est alors la seule "
              "mesure disponible, et on vérifie séparément la reprise et la concordance des quatre sections/efficacités. "
              "Le tiret dans la colonne résidu reprise signifie 'aucun nouvel historique' et non un résidu nul. "
              "Le marqueur de simple déclaration de reprise ne suffit jamais. Les checkpoints ne sont pas échangés "
              "entre OpenCL, CUDA FP64 et CUDA FP32.", "",
              "La référence OpenCL charge `oclkernels.cl` depuis son répertoire d'exécution. `-chpoint 3600s` "
              "est l'alternative temporelle explicitement suffixée ; le protocole utilise `-chp_type always` pour "
              "forcer un fichier à la fin de chaque calcul.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("RESULT", {k:v["status"] for k,v in results.items()}, comparisons, flush=True)


if __name__ == "__main__":
    main()
