#!/usr/bin/env python3
"""Every official -pol prescription and additional optical output CLI branches."""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests/validation_polarization_suboptions_20261115.json"

POLARIZABILITIES = (
    ("cldr", ["cldr"]), ("cm", ["cm"]), ("dgf", ["dgf"]),
    ("fcd", ["fcd"]), ("igt_so", ["igt_so"]), ("lak", ["lak"]),
    ("ldr", ["ldr"]), ("ldr_avgpol", ["ldr", "avgpol"]),
    ("nloc", ["nloc", "0.2"]), ("nloc_av", ["nloc_av", "0.2"]),
    ("rrc", ["rrc"]),
)


def main():
    original = json.loads((ROOT / "tests/validation_cases.json").read_text(encoding="utf-8-sig"))
    base = next(c for c in original["cases"] if c["id"] == "smoke_plane_sphere8_bcgs2")
    cases = []
    for key, values in POLARIZABILITIES:
        case = copy.deepcopy(base)
        case["id"] = "polarizability_" + key
        case["tier"] = "Full"
        case["category"] = "polarizability.official.suboption"
        case["description"] = f"Official -pol {' '.join(values)} against independent OpenCL GPU"
        flags = list(case['flags'])
        at = flags.index('-pol')
        flags[at:at+2] = ['-pol', *values]
        case['flags'] = flags
        cases.append(case)
    for key in ('ampl','muel'):
        case = copy.deepcopy(base)
        case['id'] = 'matrix_' + key
        case['tier'] = 'Full'
        case['category'] = 'output.scattering_matrix.suboption'
        at = case['flags'].index('-scat_matr')
        case['flags'][at+1] = key
        name = 'ampl' if key=='ampl' else 'mueller'
        case['expected_outputs']['required_files'].append(name)
        case['expected_outputs']['matrix_files'] = [name]
        cases.append(case)
    case = copy.deepcopy(base)
    case['id'] = 'symmetry_auto'
    case['tier'] = 'Full'
    case['category'] = 'symmetry.official.suboption'
    at = case['flags'].index('-sym')
    case['flags'][at+1] = 'auto'
    # Auto symmetry may reduce an exact sphere to one polarization. Both
    # engines must provide Y; X is physically redundant for this case.
    case['expected_outputs']['required_files'] = ['log', 'CrossSec-Y']
    case['expected_outputs']['crosssec_scalar_fields'] = []
    cases.append(case)
    original['suite_id'] = 'adda_polarization_and_output_modes_20261115'
    original['cases'] = cases
    with DEST.open('x', encoding='utf-8') as f:
        json.dump(original, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print('WROTE', DEST, 'SCENARIOS', len(cases))


if __name__ == '__main__':
    main()
