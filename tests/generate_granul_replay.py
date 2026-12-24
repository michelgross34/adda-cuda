#!/usr/bin/env python3
"""Test a single official-generated two-material granular voxel geometry."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/granul_reference_fixed_20261115.geom"
SHA = "0dcb1245e841e98a48727c5b2c0c869d85f126c71401cae59f29480bac221258"
DEST = ROOT / "tests/validation_granul_replay_official_20261115.json"


def main():
    if hashlib.sha256(FIXTURE.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Officially generated granular fixture differs from pinned SHA")
    previous = json.loads((ROOT / "tests/validation_cases.json").read_text(encoding="utf-8-sig"))
    case = copy.deepcopy(next(c for c in previous["cases"] if c["id"] == "smoke_plane_sphere8_bcgs2"))
    case["id"] = "option_granules_fixed_replay"
    case["tier"] = "Full"
    case["category"] = "geometry.random.granules.fixed_replay"
    case["description"] = ("Official OpenCL-generated granular geometry supplied identically to official OpenCL "
                           "and CUDA; this validates fields/solver on identical geometry, NOT stochastic seeding")
    case["flags"] = [
        "-shape", "read", "tests/fixtures/granul_reference_fixed_20261115.geom",
        "-size", "4", "-m", "1.5", "0.1", "1.2", "0",
        "-eps", "4", "-maxiter", "250", "-iter", "bcgs2",
        "-int", "poi", "-pol", "ldr", "-sym", "no", "-scat_matr", "none",
    ]
    previous["cases"] = [case]
    previous["suite_id"] = "adda_fixed_official_generated_granules_20261115"
    with DEST.open("x", encoding="utf-8") as f:
        json.dump(previous, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("WROTE", DEST)


if __name__ == "__main__":
    main()
