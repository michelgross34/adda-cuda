#!/usr/bin/env python3
"""Compose broad option, geometry, beam, solver and output gcov coverage.

All included options have actually exited successfully at least once. This
does NOT count a CPU gcov run as independent CUDA/OpenCL numerical validation.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'tests/validation_c99_coverage_all_20261115.json'

SOURCES = (
    ('validation_cases.json', None),
    ('validation_option_coverage_20261115.json', 'results_validation_cuda_ocl_official_options_expanded_20261115'),
    ('validation_option_corrections_20261115.json', 'results_validation_cuda_ocl_official_options_corrections_20261115'),
    ('validation_option_granul_20261115.json', None),
    ('validation_shape_suboptions_20261115.json', 'results_validation_shape_suboptions_20261115'),
    ('validation_beam_suboptions_20261115.json', 'results_validation_beam_suboptions_20261115'),
    ('validation_polarization_suboptions_20261115.json', 'results_validation_polarization_suboptions_20261115'),
    ('validation_remaining_modes_20261115.json', 'results_validation_remaining_modes_20261115'),
    ('validation_granul_replay_official_20261115.json', 'results_validation_granul_replay_official_20261115'),
)


def main():
    base = json.loads((ROOT/'tests/validation_cases.json').read_text(encoding='utf-8-sig'))
    result = copy.deepcopy({key:value for key,value in base.items() if key!='cases'})
    cases=[]
    names=set()
    for path, validation in SOURCES:
        source = json.loads((ROOT/'tests'/path).read_text(encoding='utf-8-sig'))
        allowed = None
        if validation:
            previous=json.loads((ROOT/'tests'/validation/'results.json').read_text(encoding='utf-8-sig'))
            allowed={c['id'] for c in previous['cases']
                     if all(v['status']=='PASS' for v in c['comparisons'].values())}
        for case in source['cases']:
            if allowed is not None and case['id'] not in allowed:
                continue
            if case['id'].startswith('option_checkpoint'):
                # Separate checkpoint cycle uses per-engine private directories.
                continue
            if case['id'] in names:
                raise RuntimeError(f'duplicate source case {case["id"]}')
            names.add(case['id'])
            cases.append(copy.deepcopy(case))
    # Non-averaged cases are tested above. Orientation integration has its own
    # independent report; add one CPU coverage-only execution as well.
    orientation = copy.deepcopy(next(c for c in base['cases'] if c['id']=='smoke_plane_sphere8_bcgs2'))
    orientation['id']='coverage_orient_avg'
    orientation['tier']='Full'
    orientation['flags'] += ['-orient','avg','tests/2exec/ap.dat']
    cases.append(orientation)
    result['suite_id']='adda_c99_full_option_branch_coverage_20261115'
    result['purpose']='Dynamic C99/gcov line+branch coverage, not CUDA/OpenCL numerical parity'
    result['cases']=cases
    with DEST.open('x',encoding='utf-8') as out:
        json.dump(result,out,indent=2,ensure_ascii=False)
        out.write('\n')
    print('WROTE',DEST,'CASES',len(cases))


if __name__=='__main__':
    main()
