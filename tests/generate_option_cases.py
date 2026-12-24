#!/usr/bin/env python3
"""Generate short independent scientific cases exercising missing CLI options.

The generator preserves the scientific comparison contract of the existing
smoke baseline, changes one independent configuration dimension at a time,
and refuses to overwrite the generated test specification.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/validation_cases.json"
DEST = ROOT / "tests/validation_option_coverage_20261115.json"

# Deliberately modest, meaningful values. Several additional options such as
# -h/-V/-gpu/-prognosis and the two-stage checkpoint protocol require a
# separate operational test, not a bogus optical-section comparison.
EXTRA = [
    ("option_dpl", ["-dpl", "12"], None),
    ("option_eq_rad", ["-eq_rad", "0.4"], None),
    ("option_lambda", ["-lambda", "0.75"], None),
    ("option_size", ["-size", "0.7"], None),
    ("option_no_vol_cor", ["-no_vol_cor"], None),
    ("option_opt_mem", ["-opt", "mem"], None),
    ("option_recalc_resid", ["-recalc_resid"], None),
    ("option_orient_euler", ["-orient", "25", "35", "15"], None),
    ("option_scat_plane_yz", ["-scat_plane", "-yz"], None),
    ("option_stdout_no_buffer", ["-so_buf", "no"], None),
    ("option_test_folder", ["-test"], None),
    ("option_jagged", ["-jagged", "2"], ["-grid", "6"]),
    ("option_rect_dip", ["-rect_dip", "1", "1.2", "0.8"], ["-pol", "cldr"]),
    ("option_init_zero", ["-init_field", "zero"], None),
    ("option_init_inc", ["-init_field", "inc"], None),
    ("option_init_wkb", ["-init_field", "wkb"], None),
    ("option_polarizability_cm", [], ["-pol", "cm"]),
    ("option_polarizability_rrc", [], ["-pol", "rrc"]),
    ("option_polarizability_cldr", [], ["-pol", "cldr"]),
    ("option_polarizability_dgf", [], ["-pol", "dgf"]),
    ("option_polarizability_lak", [], ["-pol", "lak"]),
    ("option_interaction_igt", [], ["-int", "igt", "1.5", "3"]),
    ("option_scattering_fin", [], ["-scat", "fin"]),
    ("option_scattering_igtso", [], ["-scat", "igt_so"]),
    ("option_chpoint", ["-chpoint", "3600"], None),
    ("option_chpoint_type", ["-chp_type", "always"], None),
    ("option_asymmetry", ["-asym", "-vec"], None),
    ("option_phi_integr", ["-phi_integr", "1", "-scat_grid_inp", "tests/2exec/sp.dat",
                           "-store_scat_grid"], ["-scat_matr", "muel"]),
    ("option_sg_format", ["-save_geom", "-sg_format", "ddscat7"], None),
    ("option_beam_location", ["-beam_center", "0.1", "-0.1", "0.2"], None),
]


def replace_flag(tokens, key, values):
    if key not in tokens:
        return tokens + values
    at = tokens.index(key)
    # The template uses one argument for each replaceable option except -int
    # which is one token in the baseline, and -pol. Replace exactly that token.
    return tokens[:at] + values + tokens[at + 2:]


def main():
    data = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    base = next(c for c in data["cases"] if c["id"] == "smoke_plane_sphere8_bcgs2")
    result = copy.deepcopy({k: v for k, v in data.items() if k != "cases"})
    result["suite_id"] = "adda_official_options_additional_20261115"
    result["purpose"] = "Independent numeric check of additional official ADDA command-line options"
    result["cases"] = []
    for name, extra, replacement in EXTRA:
        case = copy.deepcopy(base)
        case["id"] = name
        case["tier"] = "Full"
        case["category"] = "option.coverage"
        case["description"] = f"Official CLI alternative: {name}; scientific OpenCL-vs-CUDA comparison"
        flags = list(case["flags"])
        if replacement:
            key = replacement[0]
            flags = replace_flag(flags, key, replacement)
        flags.extend(extra)
        case["flags"] = flags
        # Keep physical cross sections as required evidence; an option-only
        # run with no numeric output must not be declared scientifically PASS.
        result["cases"].append(case)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print("WROTE", DEST, "CASES", len(EXTRA))


if __name__ == "__main__":
    main()
