#!/usr/bin/env python3
"""Probe operational ADDA 8f550a7 CLI options; save a Markdown-only audit.

Run: python tests/operational_option_probe_20261115.py
Temporary output directories are isolated from the repository and removed on exit.
The tests measure CLI behavior only, never numerical OpenCL/CUDA parity.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = "8f550a7786bd4cff5abf3cb2f2180690a08e1157"
REFERENCE = ROOT / "build_reference_adda_8f550a7/release/bin/adda_ocl.exe"
CUDA = ROOT / "build_farfield_cuda_debug/bin/adda_cuda.exe"
REPORT = ROOT / "doc/COVERAGE_OPTIONS_OPERATIONNELLES_20261115.md"
OPTIONS = set(re.findall(r"\{PAR\((\w+)\),", (ROOT / "adda-8f550a7/src/param.c").read_text(encoding="utf-8")))
BASE = ["-grid", "8", "-shape", "sphere", "-m", "1.5", "0.1", "-eps", "4", "-maxiter", "250"]


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(name, exe: Path, flags: list[str], *, expect=0, timeout=35, marker=None):
    cmd = [str(exe), *flags]
    record = {"id": name, "engine": "official OpenCL" if exe == REFERENCE else "CUDA",
              "command": subprocess.list2cmdline(cmd), "expected_code": expect}
    try:
        # The official ADDA OpenCL binary loads oclkernels.cl relative to CWD.
        p = subprocess.run(cmd, cwd=str(exe.parent), capture_output=True, timeout=timeout)
        output = (p.stdout + b"\n" + p.stderr).decode("utf-8", errors="replace")
        record.update(exit_code=p.returncode, cwd=str(exe.parent),
                      output_excerpt=(output[:500] + "\n[...TAIL...]\n" + output[-900:]).strip())
        ok = p.returncode == expect and (marker is None or marker.lower() in output.lower())
        record["status"] = "PASS" if ok else "FAIL"
        record["criterion"] = f"exit={expect}" + (f" and output contains {marker!r}" if marker else "")
    except subprocess.TimeoutExpired:
        record.update(status="FAIL", exit_code="TIMEOUT", criterion=f"completed within {timeout}s",
                      output_excerpt="Process timed out")
    except OSError as exc:
        record.update(status="FAIL", exit_code="NOT_STARTED", criterion="executable available",
                      output_excerpt=str(exc))
    return record


def main():
    # This report is owned by this probe and can be regenerated after a probe fix.
    commit = subprocess.check_output(["git", "-C", str(ROOT / "adda-8f550a7"), "rev-parse", "HEAD"], text=True).strip()
    if commit != OFFICIAL or not REFERENCE.is_file() or not CUDA.is_file():
        raise SystemExit("Pinned official checkout or executable missing; no probes run")
    records = []
    with tempfile.TemporaryDirectory(prefix="adda_options_operational_20261115_") as temporary:
        tmp = Path(temporary)
        for exe in (REFERENCE, CUDA):
            engine = "ocl" if exe == REFERENCE else "cuda"
            records.append(execute(engine + ":version", exe, ["-V"], marker="ADDA"))
            records.append(execute(engine + ":help", exe, ["-h"], marker="-grid"))
            records.append(execute(engine + ":help checkpoint", exe, ["-h", "chp_type"], marker="checkpoint"))
            for option in ("-prognosis", "-test", "-dir"):
                target = tmp / f"{engine}_{option[1:]}"
                flags = BASE + ([option] if option != "-dir" else []) + ["-dir", str(target)]
                records.append(execute(engine + ":" + option, exe, flags, timeout=50))
                # Presence of a requested output directory gives an additional
                # operational assertion; -prognosis may legitimately omit output.
                rec = records[-1]
                if option != "-prognosis" and rec["status"] == "PASS" and not target.is_dir():
                    rec.update(status="FAIL", criterion="exit 0 and requested output directory exists")
                elif option != "-prognosis" and rec["status"] == "PASS":
                    rec["criterion"] = "exit 0 and requested output directory exists"

        records.append(execute("ocl:gpu0", REFERENCE,
                               BASE + ["-gpu", "0", "-prognosis", "-dir", str(tmp / "ocl_gpu0")], timeout=50))
        # Official OpenCL -gpu must NEVER be handed to CUDA, which has a
        # separate device selection mechanism and different supported flags.
        records.append({"id":"cuda:gpu", "engine":"CUDA", "command":"NOT EXECUTED",
                        "status":"SKIP", "criterion":"-gpu is an official OpenCL-only option; not a CUDA parity test",
                        "output_excerpt":""})
        # Two-stage checkpoint simulation requires a single polarization and
        # compatible symmetry. A cheap parsing/help probe is safe here; actual
        # stop/resume requires explicit controlled interruption and GPU budget.
        for exe, label in ((REFERENCE, "ocl"), (CUDA, "cuda")):
            records.append(execute(label + ":checkpoint help", exe, ["-h", "chp_load"], marker="checkpoint"))
            records.append({"id":label + ":checkpoint resume", "engine":label,
                            "command":"NOT EXECUTED", "status":"SKIP",
                            "criterion":"Two-stage restart not attempted without validated single-polarization checkpoint fixture",
                            "output_excerpt":"-chp_dir/-chp_type/-chpoint/-chp_load require a saved compatible checkpoint"})
            records.append({"id":label + ":orient avg", "engine":label,
                            "command":"NOT EXECUTED", "status":"SKIP",
                            "criterion":"Orientation averaging is a multiple-simulation scientific workload, deferred to numerical campaign",
                            "output_excerpt":"Requires suitable averaging parameters and GPU budget"})

    lines = ["# Couverture opérationnelle des options ADDA — 15 novembre 2026", "",
             "## Provenance", "",
             f"Référence indépendante : ADDA officiel `{commit}` ; `{REFERENCE}` (SHA256 `{sha(REFERENCE)}`).  ",
             f"Candidat : `{CUDA}` (SHA256 `{sha(CUDA)}`).", "",
             f"`src/param.c` officiel déclare **{len(OPTIONS)} options** ; les sondes ci-dessous évaluent exclusivement "
             "la sémantique CLI et les sorties opérationnelles. Aucun PASS ci-dessous n'est une validation numérique : "
             "aucune concordance de section efficace, champ ou résidu n'est établie.", "",
             "## Résultats", "",
             "| Sonde | Moteur | Statut | Code retour | Critère |", "|---|---|---|---|---|"]
    from collections import Counter
    counts = Counter(x["status"] for x in records)
    for r in records:
        lines.append("| " + " | ".join(str(r.get(k, "")).replace("|", "\\|") for k in
                                   ("id", "engine", "status", "exit_code", "criterion")) + " |")
    lines.extend(["", f"**Total : {counts['PASS']} PASS opérationnels, {counts['FAIL']} FAIL, {counts['SKIP']} SKIP.**", "",
                  "## Commandes exactes et extraits de sortie", ""])
    for r in records:
        lines.extend([f"### `{r['id']}` — {r['status']}", "", "```powershell",
                      *( ["Set-Location -LiteralPath " + subprocess.list2cmdline([r["cwd"]])] if r.get("cwd") else [] ),
                      r["command"], "```", "",
                      "Critère : " + r["criterion"] + ".", ""])
        if r.get("output_excerpt"):
            lines.extend(["Extrait stdout/stderr (début et fin, tronqués) :", "", "```text",
                          r["output_excerpt"].replace("```", "'''"), "```", ""])
    lines.extend(["## Limites et suivi", "",
                  "Les **31 options absentes de la couverture numérique Full initiale** restent traitées "
                  "dans l'inventaire officiel `tests/coverage_options_official_20261115.json` et par les campagnes scientifiques "
                  "de l'agent principal. Ce rapport ne transforme jamais une option mentionnée dans `-h` en fonctionnalité "
                  "validée en calcul.", "",
                  "`-test` renomme normalement un répertoire généré automatiquement ; ici `-dir` est fourni "
                  "explicitement pour isoler les artefacts et l'observation vérifie principalement l'acceptation de l'option. "
                  "`-prognosis` implique `-test` et n'alloue pas les champs du calcul, selon la documentation officielle.", "",
                  "Les checkpoints nécessitent au moins une création suivie d'un redémarrage sur un état sauvegardé. "
                  "La simple aide de `-chp_load` ne prouve pas ce cycle. `-orient avg` est également laissé à une "
                  "campagne scientifiquement contrôlée. Toute sonde `SKIP` reste hors couverture effective.", "",
                  "L'exécutable officiel doit être lancé depuis son dossier `release/bin` pour trouver "
                  "`oclkernels.cl`. Les commandes reproduites ci-dessus indiquent leur répertoire courant. "
                  "Les sorties de simulation ont été créées dans un répertoire temporaire Windows puis supprimées. "
                  "Aucun source, ancien test, résultat historique ni ZIP n'a été modifié.", ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report":str(REPORT), "counts":dict(counts), "official_options":len(OPTIONS),
                      "failed": [x["id"] for x in records if x["status"] == "FAIL"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
