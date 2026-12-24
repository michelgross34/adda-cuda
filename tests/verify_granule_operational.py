#!/usr/bin/env python3
"""Classify stochastic granule CLI coverage without false numerical parity."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'tests/results_validation_cuda_ocl_official_options_granul_20261115'
REPLAY = ROOT / 'tests/results_validation_granul_replay_official_20261115'
FIXTURE = ROOT / 'tests/fixtures/granul_reference_fixed_20261115.geom'
OUTPUT = ROOT / 'tests/results_validation_granule_operational_20261115'
ENGINES = ('ocl','adda_cuda','adda_cuda_single')
OFFICIAL = '8f550a7786bd4cff5abf3cb2f2180690a08e1157'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed(path):
    text = path.read_text(encoding='utf-8',errors='replace')
    at = text.index('key[0]=(unsigned long)time(NULL);')
    return text[at:text.index('init_by_array(key,KEY_LENGTH);',at)+len('init_by_array(key,KEY_LENGTH);')]


def main():
    raw = json.loads((RAW/'results.json').read_text(encoding='utf-8'))
    fixed = json.loads((REPLAY/'results.json').read_text(encoding='utf-8'))
    for d in (raw,fixed):
        if d['opencl_reference_provenance']['upstream_commit'] != OFFICIAL:
            raise RuntimeError('Wrong official ADDA reference')
    case = raw['cases'][0]
    if ('-granul' not in case['args'] or '-store_grans' not in case['args']):
        raise RuntimeError('Wrong stochastic option case')
    if not all(x['status']=='PASS' for x in case['runs'].values()):
        raise RuntimeError('Stochastic generator did not actually execute all engines')
    if not all(x.get('gpu_verified') for x in case['runs'].values()):
        raise RuntimeError('No GPU device confirmation')
    seed_equal = seed(ROOT/'src/make_particle.c') == seed(ROOT/'adda-8f550a7/src/make_particle.c')
    if not seed_equal:
        raise RuntimeError('Candidate/reference generator seed logic differs')
    details = {}
    for name in ENGINES:
        base = RAW/case['id']/name
        saved = base/'granules'
        lines = saved.read_text(encoding='utf-8').splitlines()
        coords=[]
        for line in lines:
            if not line or line.startswith('#'):
                continue
            xyz=[float(value) for value in line.split()]
            if len(xyz)!=3 or not all(math.isfinite(x) for x in xyz):
                raise RuntimeError(f'Nonfinite malformed granules: {name}')
            coords.append(xyz)
        if not coords:
            raise RuntimeError(f'No generated granules: {name}')
        log=(base/'log').read_text(encoding='utf-8',errors='replace')
        count=re.search(r'domain\s+1\s+is filled with\s+(\d+)\s+granules',log)
        if not count or len(coords)!=int(count.group(1)):
            raise RuntimeError(f'Granule count/log inconsistent: {name}')
        details[name]={'status':'PASS_OPERATIONAL_STOCHASTIC',
                       'granules':len(coords),'file_sha256':sha(saved),
                       'max_center_radius':max(math.dist(x,(0,0,0)) for x in coords),
                       'executable_sha256':case['runs'][name]['executable']['sha256']}
    if len({d['file_sha256'] for d in details.values()}) != len(ENGINES):
        raise RuntimeError('Unexpected coincident random configurations')
    expected = ROOT/'tests/results_validation_granul_fixture_20261115/sphere_gran.geom'
    if sha(expected)!=sha(FIXTURE):
        raise RuntimeError('Saved fixed reference geometry changed')
    fixed_case=fixed['cases'][0]
    successes={name:x['status'] for name,x in fixed_case['comparisons'].items()}
    if successes != {'adda_cuda':'PASS','adda_cuda_single':'PASS'}:
        raise RuntimeError(f'Independent replay parity failed: {successes}')
    OUTPUT.mkdir(parents=True,exist_ok=False)
    result={'official_commit':OFFICIAL,'seed_logic_identical':seed_equal,
            'independent_random_inputs':details,
            'direct_random_numeric_comparisons':{
                name: value['status'] for name,value in case['comparisons'].items()},
            'direct_numeric_disagreement_reason':(
                'Random geometry uses time(NULL) and clock() process-specific seeds; '
                'different granule positions represent different physical problems'),
            'fixed_official_geometry_sha256':sha(FIXTURE),
            'fixed_geometry_replay_comparisons':successes,
            'scientific_scope':('Both stochastic options executed and produced valid files; '
                                'exact independent numerical parity is proved only on a '
                                'common fixed geometry, not on unequal random realizations')}
    (OUTPUT/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Validation des options aléatoires -granul et -store_grans', '',
           f'Référence officielle : `{OFFICIAL}`.', '',
           '**Statut : fonctionnement stochastique exécuté ; parité numérique directe non démontrable avec graines différentes.**',
           'Les deux codes utilisent le même fragment `time(NULL)` et `clock()` pour la graine.', '',
           '| Moteur | Exécution | Granules sauvegardées | SHA-256 du fichier |',
           '|---|---|---:|---|']
    for name, item in details.items():
        lines.append(f"| {name} | {item['status']} | {item['granules']} | `{item['file_sha256']}` |")
    lines += ['', 'Les positions aléatoires diffèrent, donc les écarts Cext/Cabs entre ces runs ne constituent pas un défaut CUDA démontré ; les comparaisons directes restent FAIL dans le dossier brut.',
              '', '## Contrôle physique avec géométrie figée indépendante', '',
              f'Fixture officielle `{FIXTURE}` SHA-256 `{sha(FIXTURE)}`.',
              '', 'Même géométrie `-shape read` fournie à l’OpenCL officiel et au CUDA : **2 PASS / 0 FAIL** (FP64 et FP32).',
              'Cela valide la physique du problème commun, pas les trajectoires aléatoires des graines séparées.',
              '', 'Fichiers : résultats détaillés `results.json` ici et rapport `REPORT.md` de `tests/results_validation_granul_replay_official_20261115`.']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('STOCHASTIC_OPTIONAL_OPERATIONAL_PASS',len(details),'FIXED_REPLAY_NUMERIC_PASS',len(successes))
    print('REPORT',OUTPUT/'REPORT.md')


if __name__=='__main__':
    main()
