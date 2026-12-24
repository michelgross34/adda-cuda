#!/usr/bin/env python3
"""A reproducible official-ADDA granul+store_grans numeric validation case."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / 'tests/validation_cases.json').read_text(encoding='utf-8-sig'))
case = copy.deepcopy(next(x for x in spec['cases'] if x['id'] == 'smoke_plane_sphere8_bcgs2'))
case['id'] = 'option_granul_store_grans'
case['tier'] = 'Full'
case['category'] = 'option.coverage.geometry.granules'
case['description'] = 'Two optical domains with generated spherical granules; geometry, cross sections and saved granules'
case['flags'] = [
    '-grid', '12', '-size', '4', '-shape', 'sphere',
    '-m', '1.5', '0.1', '1.2', '0',
    '-granul', '0.2', '1', '-store_grans',
    '-eps', '4', '-maxiter', '250', '-iter', 'bcgs2',
    '-int', 'poi', '-pol', 'ldr', '-sym', 'no', '-scat_matr', 'none',
]
spec['cases'] = [case]
spec['suite_id'] = 'adda_ocl_official_granules_20261115'
path = ROOT / 'tests/validation_option_granul_20261115.json'
with path.open('x', encoding='utf-8') as f:
    json.dump(spec, f, indent=2, ensure_ascii=False)
    f.write('\n')
print('WROTE', path)
