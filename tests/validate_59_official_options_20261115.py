#!/usr/bin/env python3
"""Immutable-evidence audit of exactly 59 official ADDA 8f550a7 CLI options.

Creation writes only into a new result directory. --verify checks both the
original evidence and generated manifest; it never launches ADDA or writes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from audit_option_coverage import analyze, DEFAULT_MANIFESTS, OPTION_RE

COMMIT = "8f550a7786bd4cff5abf3cb2f2180690a08e1157"
SOURCE = ROOT / "adda-8f550a7/src/param.c"
DEST = ROOT / "tests/results_validation_59_options_officielles_20261115"
CHECKPOINT = ROOT / "tests/results_validation_checkpoint_official_20261115/results.json"
GRANULE = ROOT / "tests/results_validation_granule_operational_20261115/results.json"
GRANULE_REPORT = ROOT / "tests/results_validation_granule_operational_20261115/REPORT.md"
OPERATIONS = ROOT / "doc/COVERAGE_OPTIONS_OPERATIONNELLES_20261115.md"
GCOV = ROOT / "build_coverage_c99_all_options_20261115/coverage.json"
GCOV_MANIFEST = ROOT / "tests/validation_c99_coverage_all_20261115.json"
OFFICIAL_BIN = ROOT / "build_reference_adda_8f550a7/release/bin/adda_ocl.exe"
OPS = {"V": "version", "h": "help", "gpu": "gpu0", "prognosis": "-prognosis"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise AssertionError(reason)


def document(path: Path) -> dict:
    require(path.is_file(), f"Evidence missing: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def suboptions(text: str) -> dict:
    items = {}
    for name in ("shape", "beam"):
        match = re.search(r"static const struct subopt_struct\s+" + name +
                          r"_opt\[\]\s*=\s*\{(.*?)\{NULL,NULL,NULL", text, re.S)
        require(bool(match), f"Missing {name}_opt")
        items[name] = re.findall(r'^\s*\{\s*"([^"]+)"', match.group(1), re.M)
    pol_usage = re.search(r'\{PAR\(pol\),\"\{([^}]+)\}', text)
    require(bool(pol_usage), "Missing polarization option enumeration")
    # Some polarization schemes need parameters (nloc <Rp>), retain only
    # scheme names and explicitly include avgpol as an LDR sub-mode.
    items["pol"] = [tok.strip().split()[0] for tok in pol_usage.group(1).split("|")]
    require("ldr [avgpol]" in pol_usage.group(1), "Official ldr avgpol sub-mode missing")
    items["pol"].append("ldr avgpol")
    return items


def files_checked_numeric(audit: dict) -> tuple[dict, dict]:
    report = {}
    campaign = {}
    for name in DEFAULT_MANIFESTS:
        p = ROOT / name
        j = document(p)
        require(j["opencl_reference_provenance"]["upstream_commit"] == COMMIT,
                f"Bad commit in {p}")
        require(j["opencl_reference_provenance"]["verified"] is True,
                f"Reference was not proven in {p}")
        bin_ref = j["opencl_executable"]
        require(bin_ref["exists"] is True, f"Reference binary missing historically {p}")
        require(Path(bin_ref["path"]).is_file(), f"Reference binary missing now {bin_ref['path']}")
        require(digest(Path(bin_ref["path"])) == bin_ref["sha256"],
                f"Official executable SHA mismatch {p}")
        cases = {c["id"]: c for c in j["cases"]}
        campaign[name] = (j, cases)
        report[name] = {"sha256": digest(p), "cases": len(cases),
                        "official_exe_sha256": bin_ref["sha256"]}
    numeric = {}
    for entry in audit["options"]:
        if not entry["validated_at_least_once"]:
            continue
        evidence = None
        for candidate in entry["evidence"]:
            source = candidate["campaign"].replace("\\", "/")
            j, cases = campaign[source]
            case = cases[candidate["case"]]
            variant = candidate["cuda_variant"]
            compare = case["comparisons"][variant]
            ocl = case["runs"]["ocl"]
            cuda = case["runs"][variant]
            if compare["status"] != "PASS" or ocl["status"] != "PASS" or cuda["status"] != "PASS":
                continue
            if not ocl["gpu_verified"] or not cuda["gpu_verified"]:
                continue
            for run in (ocl, cuda):
                require(Path(run["log_path"]).is_file(), f"Missing actual solver log {run['log_path']}")
                require(run["exit_code"] == 0, f"Bad exit code in {source}/{case['id']}")
                exe = run["executable"]
                require(Path(exe["path"]).is_file(), f"Missing executable {exe['path']}")
                require(digest(Path(exe["path"])) == exe["sha256"],
                        f"Changed executable {exe['path']}")
            flags = case.get("resolved_flags", case.get("args", []))
            require(entry["option"] in flags or
                    entry["option"] == "-dir" and all("-dir" in r["command"] for r in (ocl, cuda)),
                    f"Option missing from proven commands: {entry['option']}/{case['id']}")
            evidence = {"source": source, "source_sha256": report[source]["sha256"],
                        "case": case["id"], "variant": variant, "status": "PASS",
                        "reference_log": str(Path(ocl["log_path"]).relative_to(ROOT)),
                        "candidate_log": str(Path(cuda["log_path"]).relative_to(ROOT)),
                        "reference_exe_sha256": ocl["executable"]["sha256"],
                        "candidate_exe_sha256": cuda["executable"]["sha256"]}
            break
        require(evidence is not None, f"No independently verified PASS for {entry['option']}")
        numeric[entry["option"][1:]] = evidence
    require(len(numeric) == 51, f"Expected 51 numeric options; actually {len(numeric)}")
    return numeric, report


def supplemental() -> tuple[dict, dict]:
    outputs: dict[str, dict] = {}
    checkpoint = document(CHECKPOINT)
    require(checkpoint["official_commit"] == COMMIT, "Checkpoint commit mismatch")
    for name, engine in checkpoint["engines"].items():
        require(engine["status"] == "PASS" and not engine["issues"], f"Checkpoint {name} failed")
        binary = Path(engine["binary"])
        file = Path(engine["checkpoint_file"])
        require(binary.is_file() and digest(binary) == engine["sha256"], f"Checkpoint EXE SHA {name}")
        require(file.is_file() and digest(file) == engine["checkpoint_sha256"] and file.stat().st_size > 0,
                f"Missing/changed actual checkpoint data {name}")
        for stage in ("direct", "save", "resume"):
            s = engine["stages"][stage]
            require(s["exit_code"] == 0 and s["log_exists"], f"Checkpoint stage failed {name}/{stage}")
        require(engine["stages"]["resume"]["checkpoint_load_marker"] and
                engine["stages"]["resume"]["restart_command_marker"],
                f"Checkpoint not actually reloaded {name}")
    for name, cmp in checkpoint["comparisons"].items():
        require(cmp["status"] == "PASS", f"Checkpoint CrossSec-Y mismatch {name}")
    for opt in ("chp_dir", "chp_load"):
        outputs[opt] = {"status": "PASS_OPERATIONAL", "domain": "checkpoint save/resume",
                        "scenario": "independent per-engine private checkpoint + CrossSec-Y",
                        "variant": "official_ocl, cuda_fp64_split_fortran, cuda_fp32_split_fortran",
                        "source": str(CHECKPOINT.relative_to(ROOT)), "source_sha256": digest(CHECKPOINT),
                        "report": "doc/CHECKPOINT_OPTIONS_OFFICIELLES_20261115.md"}

    gran = document(GRANULE)
    require(gran["official_commit"] == COMMIT and gran["seed_logic_identical"] is True,
            "Granule provenance/seed assumptions invalid")
    require(gran["direct_random_numeric_comparisons"] == {"adda_cuda": "FAIL", "adda_cuda_single": "FAIL"},
            "Random direct results changed; never reclassify them numerically")
    for engine, value in gran["independent_random_inputs"].items():
        require(value["status"] == "PASS_OPERATIONAL_STOCHASTIC" and value["granules"] > 0,
                f"Stochastic granule proof missing {engine}")
        require(re.fullmatch(r"[0-9a-f]{64}", value["file_sha256"]) is not None,
                f"No granule file digest recorded {engine}")
        require(re.fullmatch(r"[0-9a-f]{64}", value["executable_sha256"]) is not None,
                f"No granule executable digest recorded {engine}")
        saved = (ROOT / "tests/results_validation_cuda_ocl_official_options_granul_20261115"
                 / "option_granul_store_grans" / engine / "granules")
        require(saved.is_file() and digest(saved) == value["file_sha256"],
                f"Actual stochastic granules file SHA mismatch {engine}")
        raw_campaign = document(ROOT / "tests/results_validation_cuda_ocl_official_options_granul_20261115/results.json")
        require(raw_campaign["opencl_reference_provenance"]["upstream_commit"] == COMMIT,
                "Stochastic source campaign not pinned to official commit")
        raw_case = next(c for c in raw_campaign["cases"] if c["id"] == "option_granul_store_grans")
        require(raw_case["runs"][engine]["status"] == "PASS" and
                raw_case["runs"][engine]["gpu_verified"], f"Granule process not actually executed {engine}")
        exe = Path(raw_case["runs"][engine]["executable"]["path"])
        require(exe.is_file() and digest(exe) == value["executable_sha256"],
                f"Granule engine executable SHA mismatch {engine}")
    fixture = ROOT / "tests/fixtures/granul_reference_fixed_20261115.geom"
    require(fixture.is_file() and digest(fixture) == gran["fixed_official_geometry_sha256"],
            "Granule fixed official fixture unavailable or changed")
    require(all(gran["fixed_geometry_replay_comparisons"].get(x) == "PASS"
                for x in ("adda_cuda", "adda_cuda_single")), "Granule fixed-replay parity failed")
    replay = document(ROOT / "tests/results_validation_granul_replay_official_20261115/results.json")
    require(replay["opencl_reference_provenance"]["upstream_commit"] == COMMIT,
            "Granule fixed-replay official provenance changed")
    require(all(replay["cases"][0]["comparisons"][key]["status"] == "PASS"
                for key in ("adda_cuda", "adda_cuda_single")),
            "Actual fixed-geometry numerical replay no longer PASS")
    require(GRANULE_REPORT.is_file(), "Granule operational report missing")
    for opt in ("granul", "store_grans"):
        outputs[opt] = {"status": "PASS_OPERATIONAL", "domain": "stochastic granules",
                        "scenario": "3 operational engines, two fixed-geometry numeric PASS; independent random direct FAIL retained",
                        "variant": "official_ocl, adda_cuda, adda_cuda_single",
                        "source": str(GRANULE.relative_to(ROOT)), "source_sha256": digest(GRANULE),
                        "report": str(GRANULE_REPORT.relative_to(ROOT)),
                        "exclusion": "random independent realizations are not numerically comparable"}

    ops = OPERATIONS.read_text(encoding="utf-8-sig")
    require(OPERATIONS.is_file() and COMMIT in ops, "Missing operational reference report/commit")
    require(digest(OFFICIAL_BIN) == checkpoint["engines"]["official_ocl"]["sha256"],
            "Operational official binary SHA differs from checkpoint provenance")
    for opt, label in OPS.items():
        marker = "| ocl:" + label + " |"
        require(any(marker in line and "| PASS |" in line for line in ops.splitlines()),
                f"Official operational marker PASS missing: {label}")
        outputs[opt] = {"status": "PASS_OPERATIONAL",
                        "domain": "CLI metadata" if opt in ("V", "h") else "OpenCL device" if opt == "gpu" else "dry-run estimation",
                        "scenario": f"official OpenCL ocl:{label} exit=0 with expected output marker",
                        "variant": "official_ocl",
                        "source": str(OPERATIONS.relative_to(ROOT)), "source_sha256": digest(OPERATIONS),
                        "report": str(OPERATIONS.relative_to(ROOT)),
                        "exclusion": "-gpu is OpenCL-only; no CUDA -gpu parity" if opt == "gpu" else ""}
    require(len(outputs) == 8, f"Expected 8 supplemental options, found {len(outputs)}")
    return outputs, {"checkpoint_sha256": digest(CHECKPOINT),
                     "granule_sha256": digest(GRANULE),
                     "operational_report_sha256": digest(OPERATIONS),
                     "fixed_geometry_sha256": digest(fixture)}


def construct() -> dict:
    official = subprocess.run(["git", "-C", str(SOURCE.parent.parent), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    require(official == COMMIT, "Official checkout does not match pinned commit")
    # Audit the exact official top-level option table, excluding suboption names.
    source_text = SOURCE.read_text(encoding="utf-8")
    region = source_text.split("static struct opt_struct options[]={", 1)[1].split(
        "/* TO ADD NEW COMMAND LINE OPTION", 1)[0]
    options = sorted(set(OPTION_RE.findall(region)), key=str.casefold)
    require(len(options) == 59, f"Expected 59 official CLI options, got {len(options)}")
    nested = suboptions(source_text)
    require(len(nested["shape"]) == 22 and len(nested["beam"]) == 13 and len(nested["pol"]) == 11,
            f"Unexpected official suboptions count: { {k:len(v) for k,v in nested.items()} }")
    audit = analyze([ROOT / p for p in DEFAULT_MANIFESTS])
    require(audit["official_option_count"] == 59 and
            audit["summary"]["official_options_with_independent_numeric_PASS"] == 51,
            "Historical audit count changed")
    numeric, campaigns = files_checked_numeric(audit)
    special, supplements = supplemental()
    require(not set(numeric) & set(special), "Evidence categories overlap")
    rows = []
    for option in options:
        evidence = numeric.get(option) or special.get(option)
        rows.append({"option": "-" + option, "domain": evidence.get("domain", "scientific physics/solver/output") if evidence else "uncovered",
                     "status": evidence["status"] if evidence else "SKIP",
                     "scenario": evidence.get("scenario", evidence.get("case", "")) if evidence else "",
                     "variant": evidence.get("variant", "") if evidence else "",
                     "provenance": evidence.get("source", "") if evidence else "",
                     "report": evidence.get("report", evidence.get("source", "")) if evidence else "",
                     "exclusions": evidence.get("exclusion", "") if evidence else "No validated proof",
                     "evidence": evidence or {}})
    require(sum(r["status"] == "PASS_NUMERIC" for r in rows) == 0,
            "Internal status must be assigned after cross-check")
    for row in rows:
        if row["option"][1:] in numeric:
            row["status"] = "PASS_NUMERIC"
    counts = Counter(r["status"] for r in rows)
    require(dict(counts) == {"PASS_NUMERIC": 51, "PASS_OPERATIONAL": 8},
            f"59-option accounting unexpectedly incomplete: {counts}")
    gcov = document(GCOV)
    cases = document(GCOV_MANIFEST)["cases"]
    require(len(gcov["cases"]) == len(cases) == 134, "134 C99 gcov cases not verified")
    require(set(gcov["cases"]) == {c["id"] for c in cases}, "C99 gcov cases and manifest differ")
    totals = {k: sum(int(file[k]) for file in gcov["files"])
              for k in ("lines_hit", "lines_total", "branches_hit", "branches_total")}
    require(totals == {"lines_hit": 6987, "lines_total": 8418,
                       "branches_hit": 3033, "branches_total": 4766},
            f"C99 coverage source changed: {totals}")
    return {"schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(),
            "official_commit": COMMIT, "official_source": str(SOURCE.relative_to(ROOT)),
            "official_source_sha256": digest(SOURCE),
            "official_executable_sha256": digest(OFFICIAL_BIN),
            "options": rows, "counts": dict(counts),
            "option_coverage": {"exercised": 59, "total": 59, "percent": 100.0},
            "suboptions": nested, "suboption_counts": {k: len(v) for k, v in nested.items()},
            "gcov_c99": {"cases": 134, **totals, "line_percent": round(100*6987/8418, 2),
                         "branch_percent": round(100*3033/4766, 2),
                         "source": str(GCOV.relative_to(ROOT)), "sha256": digest(GCOV)},
            "numeric_campaigns": campaigns, "supplemental_sha256": supplements,
            "excluded": {"cuda_only_not_official": ["-precon", "-reliable_resid",
                                                      "-reliable_resid_force_restart"],
                         "gpu_cuda": "-gpu official OpenCL only; CUDA does not support this parity option",
                         "random_numeric": "Independent -granul random outputs differ; direct numeric FAIL remains FAIL",
                         "line_branch": "59/59 CLI options exercised does not imply 100% C99 lines/branches or CUDA kernels"}}


def markdown(data: dict) -> str:
    lines = ["# Couverture des 59 options de l'ADDA officiel — 15 novembre 2026", "",
             f"Référence immuable : ADDA 1.5.0-alpha3, commit `{COMMIT}`, "
             f"`{data['official_source']}` (SHA256 `{data['official_source_sha256']}`).",
             "",
             "**59/59 options officielles exercées (100 % de l'inventaire CLI)** : "
             "**51 PASS_NUMERIC**, **8 PASS_OPERATIONAL**, 0 SKIP, 0 FAIL. "
             "Ces statuts sont appuyés par des résultats déjà exécutés, vérifiés sans relancer les calculs. "
             "PASS_OPERATIONAL n'est pas une preuve de parité numérique directe.",
             "",
             "| Option | Statut | Domaine | Scénario | Variante | Preuve / rapport | Exclusions |",
             "|---|---|---|---|---|---|---|"]
    for row in data["options"]:
        lines.append("| " + " | ".join(str(row[k]).replace("|", "/") for k in
                     ("option", "status", "domain", "scenario", "variant", "report", "exclusions")) + " |")
    lines += ["", "## Preuves additionnelles et limites", "",
              "- Checkpoint : `-chp_dir` et `-chp_load`, cycle save/resume réel sur OpenCL officiel, "
              "CUDA FP64/FP32 split Fortran, fichiers chp.0 et marqueurs de reprise, parité numérique CrossSec-Y.",
              "- Granules : `-granul` et `-store_grans`, trois moteurs stochastiques opérationnels "
              "et deux comparaisons physiques PASS après replay de la même géométrie officielle figée. "
              "**Les deux anciens FAIL de comparaison directe entre géométries aléatoires indépendantes restent FAIL.**",
              "- `-V`, `-h`, `-gpu`, `-prognosis` : contrôles d'exécution officiels OpenCL ; "
              "**`-gpu` n'est pas revendiqué sur CUDA**.",
              "- `-precon`, `-reliable_resid`, `-reliable_resid_force_restart` sont des extensions "
              "CUDA absentes des 59 options officielles.",
              "",
              "## Sous-options et couverture dynamique indépendante", "",
              f"Inventaire source : **{len(data['suboptions']['shape'])}** géométries "
              f"`-shape`, **{len(data['suboptions']['beam'])}** illuminations `-beam`, "
              f"**{len(data['suboptions']['pol'])}** polarisabilités `-pol`. "
              "Ces chiffres indiquent les variantes déclarées dans le code officiel, "
              "et ne constituent pas une preuve que chaque sous-option a une comparaison numérique PASS.",
              "",
              f"La campagne gcov C99 distincte comprend **134 cas**, **{data['gcov_c99']['line_percent']:.2f} % "
              f"des lignes** ({data['gcov_c99']['lines_hit']}/{data['gcov_c99']['lines_total']}) et "
              f"**{data['gcov_c99']['branch_percent']:.2f} % des branches** "
              f"({data['gcov_c99']['branches_hit']}/{data['gcov_c99']['branches_total']}). "
              "La couverture C99 CPU ne mesure pas les lignes des kernels CUDA.",
              "",
              "## Vérification reproductible sans calcul", "",
              "```powershell",
              "python tests/validate_59_official_options_20261115.py --verify",
              "```",
              "",
              "Le mode `--verify` contrôle le commit officiel, les 59 noms, les manifestes numériques, "
              "les fichiers et leurs SHA256, les marqueurs checkpoint, les contrôles stochastiques, "
              "la présence des preuves opérationnelles et l'intégrité du JSON/Markdown créé. "
              "Il ne modifie aucun résultat et ne lance aucun solveur.",
              "",
              "Les commandes et métriques par cas figurent dans les `results.json` originaux et "
              "leurs rapports associés ; le JSON consolidé expose la provenance et le scénario de chaque option.",
              ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read-only verify evidence and existing output")
    args = parser.parse_args()
    try:
        payload = construct()
        if args.verify:
            saved = document(DEST / "summary.json")
            for ephemeral in ("generated_utc",):
                saved.pop(ephemeral, None)
                payload.pop(ephemeral, None)
            require(saved == payload, "Saved summary differs from independently recomputed audit")
            require((DEST / "REPORT.md").read_text(encoding="utf-8") ==
                    markdown({**payload, "generated_utc": ""}),
                    "Existing generated Markdown altered")
            print("VERIFIED: 59/59 options, 51 numeric, 8 operational; 134 gcov cases; no writes")
            return 0
        require(not DEST.exists(), f"Result folder already exists; use --verify: {DEST}")
        DEST.mkdir(parents=True)
        with (DEST / "summary.json").open("x", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
        (DEST / "REPORT.md").write_text(markdown(payload), encoding="utf-8")
        print("CREATED", DEST, "59/59; 51 PASS_NUMERIC, 8 PASS_OPERATIONAL")
        return 0
    except (OSError, ValueError, AssertionError, subprocess.CalledProcessError) as exc:
        print(f"FAIL VERIFICATION: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
