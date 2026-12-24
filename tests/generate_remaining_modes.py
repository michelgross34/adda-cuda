#!/usr/bin/env python3
"""Additional official CLI enumerations, with real operational contracts."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests/validation_remaining_modes_20261115.json"
INFILES = {
    'X': '7c2b11427eba293e9d8917856d32a98919f8f9c2a759dc6b8e8f7f06044acfab',
    'Y': 'f9465c9c9580af8c6874bf8627ed0626cc8e7672c8c82d742d1ed63118afcf53',
}
MODE_CASES = (
    ('initial_field_read', ['-init_field', 'read',
                             'tests/fixtures/read_initial_field_Y_20261115.txt',
                             'tests/fixtures/read_initial_field_X_20261115.txt'], False),
    ('geometry_text_ext', ['-save_geom', '-sg_format', 'text_ext'], False),
    ('geometry_ddscat6', ['-save_geom', '-sg_format', 'ddscat6'], False),
    ('geometry_ddscat7', ['-save_geom', '-sg_format', 'ddscat7'], False),
    ('stdout_line', ['-so_buf', 'line'], False),
    ('stdout_full', ['-so_buf', 'full'], False),
    ('optimization_speed', ['-opt', 'speed'], False),
    ('checkpoint_normal', ['-chp_type','normal','-chpoint','3600s'], True),
    ('checkpoint_regular', ['-chp_type','regular','-chpoint','3600s'], True),
    ('symmetry_enforced', [], True),
)


def main():
    for pol, expected in INFILES.items():
        p = ROOT / f'tests/fixtures/read_initial_field_{pol}_20261115.txt'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'Official reference initial field altered: {p}')
    spec = json.loads((ROOT / 'tests/validation_cases.json').read_text(encoding='utf-8-sig'))
    base = next(x for x in spec['cases'] if x['id']=='smoke_plane_sphere8_bcgs2')
    cases=[]
    for key, extras, single_pol in MODE_CASES:
        test = copy.deepcopy(base)
        test['id'] = 'suboption_' + key
        test['tier'] = 'Full'
        test['category'] = 'options.secondary.modes'
        test['description'] = key + ' official ADDA numeric cross-check'
        test['flags'].extend(extras)
        if single_pol:
            i=test['flags'].index('-sym')
            test['flags'][i+1]='enf'
            test['expected_outputs']['required_files']=['log','CrossSec-Y']
            test['expected_outputs']['crosssec_scalar_fields']=[]
        cases.append(test)
    spec['suite_id'] = 'adda_official_secondary_enumerations_20261115'
    spec['cases'] = cases
    with DEST.open('x',encoding='utf-8') as f:
        json.dump(spec,f,indent=2,ensure_ascii=False)
        f.write('\n')
    print('WROTE',DEST,'SCENARIOS',len(cases))


if __name__=='__main__':
    main()
