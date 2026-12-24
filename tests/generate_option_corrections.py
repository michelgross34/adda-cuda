#!/usr/bin/env python3
"""Correct invalid CLI option combinations without overwriting first runs."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests/validation_cases.json"
DEST = ROOT / "tests/validation_option_corrections_20261115.json"
OPTIONS = (
    ("option_scat_plane_only", ["-scat_plane", "-scat_matr", "both", "-ntheta", "12"]),
    ("option_yz_only", ["-yz", "-scat_matr", "both", "-ntheta", "12"]),
    ("option_rect_dip_igtso", ["-rect_dip", "1", "1.2", "0.8", "-pol", "igt_so"]),
    ("option_checkpoint_time", ["-chpoint", "3600s", "-sym", "enf"]),
    ("option_checkpoint_always", ["-chp_type", "always", "-sym", "enf"]),
    ("option_asymmetry_alldir", ["-asym", "-vec", "-alldir_inp", "tests/2exec/adp.dat"]),
    ("option_phi_integr_grid", ["-phi_integr", "1", "-scat_grid_inp", "tests/scat_grid_option_20261115.dat",
                                "-scat_matr", "muel", "-store_scat_grid"]),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retry-checkpoints', action='store_true',
                        help='Separate symmetric single-polarization output contract')
    args = parser.parse_args()
    original = json.loads(REFERENCE.read_text(encoding="utf-8-sig"))
    base = next(c for c in original["cases"] if c["id"] == "smoke_plane_sphere8_bcgs2")
    spec = copy.deepcopy({k: v for k, v in original.items() if k != "cases"})
    spec["suite_id"] = "adda_ocl_official_options_corrections_20261115"
    spec["cases"] = []
    chosen = [item for item in OPTIONS if item[0].startswith('option_checkpoint_')] if args.retry_checkpoints else OPTIONS
    for name, additional in chosen:
        case = copy.deepcopy(base)
        case["id"] = name
        case["tier"] = "Full"
        case["category"] = "option.coverage.corrected"
        case["description"] = name + " with documented ADDA option compatibility"
        flags = case["flags"]
        # Override existing single-token enum settings, preserving proper
        # argument boundaries and all other scientific baseline parameters.
        extra = list(additional)
        for key in ("-sym", "-pol", "-scat_matr"):
            if key in extra:
                position = extra.index(key)
                replacement = extra[position+1]
                at = flags.index(key)
                flags[at+1] = replacement
                del extra[position:position+2]
        flags.extend(extra)
        case["flags"] = flags
        if args.retry_checkpoints:
            # The symmetry-enforced case computes Y only. Both programs
            # produce CrossSec-Y; neither is required to invent CrossSec-X.
            case['expected_outputs']['required_files'] = ['log', 'CrossSec-Y']
            case['expected_outputs']['crosssec_scalar_fields'] = []
        spec["cases"].append(case)
    path = DEST.with_name('validation_option_checkpoint_single_20261115.json') if args.retry_checkpoints else DEST
    with path.open("x", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print("WROTE", path, "CASES", len(chosen))


if __name__ == "__main__":
    main()
