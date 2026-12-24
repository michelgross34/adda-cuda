#!/usr/bin/env python3
"""Re-evaluate immutable Full evidence after comparator/capability corrections.

No CUDA or OpenCL executable is run. The original runs and their outputs are
left untouched; the derived manifest names and hashes its parent evidence.
Only explicit, source-verified unsupported CUDA options may become SKIP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from compare_results import compare_case, report_markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/results_validation_cuda_ocl_official_8f550a7_full_fortran_6variants_20261115"
DEST = ROOT / "tests/results_validation_cuda_ocl_official_8f550a7_full_fortran_reconciled_20261115"
SLICE = {"adda_cuda_slice", "adda_single_slice", "adda_low_mem", "adda_low_mem_double"}
LOW = {"adda_low_mem", "adda_low_mem_double"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.dest.resolve()
    src = source / "results.json"
    manifest = json.loads(src.read_text(encoding="utf-8"))
    if len(manifest["cases"]) != 43:
        raise ValueError("Full evidence is incomplete; refuse reconciliation")
    if manifest["opencl_reference_provenance"]["upstream_commit"] != \
            "8f550a7786bd4cff5abf3cb2f2180690a08e1157":
        raise ValueError("Unexpected official reference")
    corrections = []
    for case in manifest["cases"]:
        flags = case["resolved_flags"]
        for engine, run in case["runs"].items():
            if run.get("status") != "FAIL":
                continue
            surface = engine in SLICE and "-surf" in flags
            non_reduced = engine in LOW and "-no_reduced_fft" in flags
            if not (surface or non_reduced):
                raise ValueError(f"Unclassified execution FAIL: {case['id']}/{engine}")
            err = source / case["id"] / (engine + ".stderr.txt")
            actual = err.read_text(encoding="utf-8", errors="replace")
            expected = ("does not support surface mode" if surface else
                        "requires reduced FFT symmetry")
            if expected not in " ".join(actual.split()):
                raise ValueError(f"Missing explicit capability evidence: {err}")
            corrections.append({"case_id": case["id"], "engine": engine,
                                "original_status": "FAIL", "new_status": "SKIP",
                                "evidence_file": str(err), "evidence_sha256": digest(err),
                                "reason": expected})
            run["status"] = "SKIP"
            run["reason"] = ("Unsupported CUDA architecture/option: " + expected)
            run["gpu_verified"] = False
        compare_case(case, strict_gpu_proof=manifest["strict_gpu_proof"])
    if len(corrections) != 8:
        raise ValueError(f"Unexpected capability exclusions: {len(corrections)}")
    counts = {k: sum(c["comparisons"][v]["status"] == k
                     for c in manifest["cases"] for v in c["comparisons"])
              for k in ("PASS", "FAIL", "SKIP")}
    if counts != {"PASS": 212, "FAIL": 0, "SKIP": 46}:
        raise ValueError(f"Unexpected scientific result reconciliation: {counts}")
    manifest["reconciliation"] = {
        "method": "recompare recorded physical files; no tests rerun",
        "source_results": str(src), "source_results_sha256": digest(src),
        "source_report_sha256": digest(source / "REPORT.md"),
        "source_counts": {"PASS": 212, "FAIL": 8, "SKIP": 38},
        "result_counts": counts, "capability_corrections": corrections,
    }
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "results.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dest / "REPORT.md").write_text(report_markdown(manifest) +
        "\n## Reconciliation traçable des exclusions de capacité\n\n"
        "Aucun calcul nouveau n'a été effectué dans cette étape. Le dossier brut "
        f"demeure `{source}`. Ses résultats sont identifiés par SHA-256 dans "
        "`results.json` (`reconciliation`). Les huit FAIL d'exécution "
        "étaient des refus explicites documentés de surface SLICE/LOW_MEM. "
        "Ils sont classés SKIP, et non PASS. Tous les 212 PASS sont "
        "recalculés par le comparateur à partir des fichiers physiques bruts.\n", encoding="utf-8")
    print("RECONCILED_FULL", counts, "capability_corrections", len(corrections))
    print("REPORT", dest / "REPORT.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
