#!/usr/bin/env python3
"""Official ADDA 1.5.0-alpha3 illumination suboptions numerical coverage."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests/validation_beam_suboptions_20261115.json"

BEAMS = (
    ("barton5", ["barton5", "4"], []),
    ("besselCS", ["besselCS", "0", "15"], []),
    ("besselCSp", ["besselCSp", "0", "15"], []),
    ("besselM", ["besselM", "0", "15", "1", "0", "0", "1"], []),
    ("besselLE", ["besselLE", "0", "15"], []),
    ("besselLM", ["besselLM", "0", "15"], []),
    ("besselTEL", ["besselTEL", "0", "15"], []),
    ("besselTML", ["besselTML", "0", "15"], []),
    ("davis3", ["davis3", "4"], []),
    ("dipole", ["dipole"], ["-beam_center", "0", "0", "8"]),
    ("lminus", ["lminus", "4"], []),
    ("plane", ["plane"], []),
    ("read", ["read", "tests/fixtures/read_beam_bessel_Y_20261115.txt",
              "tests/fixtures/read_beam_bessel_X_20261115.txt"], []),
)


def main():
    originals = {
        'X': 'f976fbf8a7b22f7cd1066caa8a4cd5450375d071a8a263048878d6afbc699adc',
        'Y': 'f6cb4b3e0f08f8d829f3fae841a8ffa2d754e69bef0212e7953656e781c0c192',
    }
    for pol, sha in originals.items():
        file = ROOT / f'tests/fixtures/read_beam_bessel_{pol}_20261115.txt'
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
            raise RuntimeError(f'Pinned independent beam fixture changed: {file}')
    previous = json.loads((ROOT / "tests/validation_cases.json").read_text(encoding="utf-8-sig"))
    sample = next(c for c in previous['cases'] if c['id'] == 'smoke_plane_sphere8_bcgs2')
    cases = []
    for name, beam, extra in BEAMS:
        case = copy.deepcopy(sample)
        case['id'] = 'beam_' + name
        case['tier'] = 'Full'
        case['category'] = 'illumination.official.suboption'
        case['description'] = f'Official -beam {name} with stored complex incident fields and optical sections'
        case['flags'] = [
            '-grid', '8', '-shape', 'sphere', '-m', '1.5', '0.1',
            '-eps', '4', '-maxiter', '250', '-iter', 'bcgs2',
            '-int', 'poi', '-pol', 'ldr', '-sym', 'no', '-scat_matr', 'none',
            '-beam', *beam, *extra, '-store_beam',
        ]
        case['expected_outputs']['required_files'].extend(['IncBeam-X','IncBeam-Y'])
        case['expected_outputs']['complex_field_files'] = ['IncBeam-X','IncBeam-Y']
        cases.append(case)
    previous['suite_id'] = 'adda_official_beam_suboptions_20261115'
    previous['cases'] = cases
    with DEST.open('x', encoding='utf-8') as out:
        json.dump(previous, out, indent=2, ensure_ascii=False)
        out.write('\n')
    print('WROTE', DEST, 'OFFICIAL_BEAMS', len(cases))


if __name__ == '__main__':
    main()
