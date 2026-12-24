#!/usr/bin/env python3
"""Enumerate *official* ADDA shape modes as independent numeric cases.

Parameters are small, nondegenerate and respect the number of optical domains.
No source, build or previous result is modified.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/validation_cases.json"
DEST = ROOT / "tests/validation_shape_suboptions_20261115.json"

# (identifier, shape args, number of optical domains). Only geometries present
# in adda-8f550a7/src/param.c, not CUDA-only additions such as bisphere2.
SHAPES = (
    ("axisymmetric", ["axisymmetric", "tests/2exec/axis.txt"], 1),
    ("bicoated", ["bicoated", "1.6", "0.45"], 2),
    ("biellipsoid", ["biellipsoid", "1", "0.9", "1", "0.9", "1"], 2),
    ("bisphere", ["bisphere", "1.4"], 1),
    ("box", ["box", "0.85", "1.1"], 1),
    ("capsule", ["capsule", "1.2"], 1),
    ("chebyshev", ["chebyshev", "0.1", "3"], 1),
    ("coated", ["coated", "0.5"], 2),
    ("coated2", ["coated2", "0.7", "0.35"], 3),
    ("cylinder", ["cylinder", "1.2"], 1),
    ("egg", ["egg", "0.6", "0.1"], 1),
    ("ellipsoid", ["ellipsoid", "0.85", "1.2"], 1),
    ("line", ["line"], 1),
    ("onion", ["onion", "0.7", "0.35"], 3),
    ("onion_ell", ["onion_ell", "0.8", "1.1", "0.7", "0.35"], 3),
    ("plate", ["plate", "0.3"], 1),
    ("prism", ["prism", "6", "1.2"], 1),
    ("rbc", ["rbc", "0.3", "0.12", "0.7"], 1),
    ("read", ["read", "tests/2exec/ellipsoid.geom"], 1),
    ("sphere", ["sphere"], 1),
    ("spherebox", ["spherebox", "0.55"], 2),
    ("superellipsoid", ["superellipsoid", "0.9", "1.1", "0.9", "0.8"], 1),
)


def main():
    original = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    base = next(c for c in original["cases"] if c["id"] == "smoke_plane_sphere8_bcgs2")
    values = ("1.5", "0.1", "1.25", "0.02", "1.1", "0.01")
    cases = []
    for name, shape, domains in SHAPES:
        test = copy.deepcopy(base)
        test["id"] = "shape_" + name
        test["tier"] = "Full"
        test["category"] = "shape.official.suboption"
        test["description"] = "Official ADDA -shape " + name + " with physically identical geometry across engines"
        flags = ["-grid", "12", "-shape", *shape, "-m", *values[:domains*2],
                 "-eps", "4", "-maxiter", "250", "-iter", "bcgs2",
                 "-int", "poi", "-pol", "ldr", "-sym", "no", "-scat_matr", "none"]
        if name == "read":
            flags = flags[2:]
        test["flags"] = flags
        cases.append(test)
    original["suite_id"] = "adda_shape_modes_official_20261115"
    original["cases"] = cases
    with DEST.open("x", encoding="utf-8") as out:
        json.dump(original, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print("WROTE", DEST, "OFFICIAL_SHAPES", len(cases))


if __name__ == "__main__":
    main()
