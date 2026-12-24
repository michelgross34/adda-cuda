#!/usr/bin/env python3
"""Independent OpenCL/CUDA numerical validation of '-orient avg'.

Orientation averages produce `CrossSec` (not CrossSec-X/Y) and iterative
residuals for many orientations, so they require a distinct output contract.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from compare_results import compare_output, parse_cross
from run_validation_cuda_ocl import (ROOT, DEFAULT_CUDA_DIR, OFFICIAL_BUILD,
                                     execute, verified_official_reference)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=ROOT/'tests/results_validation_orient_avg_official_full_20261115')
    p.add_argument('--cuda-bin-dir', type=Path, default=ROOT/'build_validation_bessel_fortran/bin')
    args = p.parse_args()
    resultdir = args.results.resolve()
    resultdir.mkdir(parents=True, exist_ok=False)
    official = (OFFICIAL_BUILD/'release/bin/adda_ocl.exe').resolve()
    provenance = verified_official_reference(official)
    flags = ['-grid','8','-shape','sphere','-m','1.5','0.1',
             '-eps','4','-maxiter','250','-iter','bcgs2',
             '-int','poi','-pol','ldr','-sym','no','-scat_matr','none',
             '-orient','avg',str((ROOT/'tests/2exec/ap.dat').resolve())]
    engines = {'ocl':official}
    engines.update({name:args.cuda_bin_dir/name for name in ()})
    engines.update({name:(args.cuda_bin_dir.resolve()/(name+'.exe'))
                    for name in ('adda_cuda','adda_cuda_single')})
    collected = {}
    for engine, exe in engines.items():
        destination = resultdir/engine
        destination.mkdir()
        run = execute(engine, exe, {'id':'orient_avg','flags':flags}, destination, flags, 300)
        log = destination/'log'
        avglog = destination/'log_orient_avg'
        cross = destination/'CrossSec'
        stdout = (resultdir/(engine+'.stdout.txt')).read_text(encoding='utf-8', errors='replace')
        finite = False
        try:
            values = parse_cross(cross)
            finite = all(len(v)==1 for v in values.values()) and {'Cext','Qext','Cabs','Qabs'}<=set(values)
        except (OSError,ValueError):
            values = {}
        integrated = ('All inner integrations converged' in stdout and
                      'The outer integration converged' in stdout)
        orientations = len(re.findall(r'ORIENTATION STEP', log.read_text(errors='replace'))) if log.exists() else 0
        done = (run['status']=='PASS' and run.get('gpu_verified') and
                log.exists() and avglog.exists() and finite and integrated and orientations>=2)
        collected[engine] = {'status':'PASS' if done else 'FAIL', 'execution':run,
                             'orientation_step_count':orientations,
                             'integration_converged':integrated,
                             'crosssec':values}
        print('ORIENT',engine,collected[engine]['status'],'steps',orientations,flush=True)
    comparisons={}
    for engine in ('adda_cuda','adda_cuda_single'):
        single = engine.endswith('_single')
        tol=(0.004,3e-5) if single else (5e-5,2e-8)
        metrics=compare_output('CrossSec-Y',resultdir/'ocl/CrossSec',resultdir/engine/'CrossSec',*tol)
        status = ('PASS' if metrics['passed'] and collected['ocl']['status']=='PASS'
                  and collected[engine]['status']=='PASS' else 'FAIL')
        comparisons[engine]={'status':status,'metrics':metrics,
                             'rel_tolerance':tol[0],'abs_floor':tol[1]}
        print('COMPARE',engine,status,flush=True)
    manifest={'official_reference':provenance, 'source_commit':provenance['upstream_commit'],
              'flags':flags,'runs':collected,'comparisons':comparisons}
    (resultdir/'results.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Validation officielle ADDA -orient avg', '',
           'Référence indépendante : '+provenance['upstream_commit']+'.',
           '', 'Cas `sphere 8`, paramètres moyenne `tests/2exec/ap.dat`.',
           'Les journaux de chaque moteur attestent des multiples orientations et des convergences des intégrales.',
           'Pas de substitution de CrossSec-X/Y : la moyenne écrit `CrossSec`.', '',
           '| Moteur | Exécution | Orientations | Cext | Cabs |',
           '|---|---|---:|---:|---:|']
    for name, entry in collected.items():
        x=entry['crosssec']; lines.append(f"| {name} | {entry['status']} | {entry['orientation_step_count']} | {x.get('Cext',['—'])[0]} | {x.get('Cabs',['—'])[0]} |")
    lines += ['', '| Comparaison | Statut | Tolérance relative | Plancher absolu |',
              '|---|---|---:|---:|']
    for name, result in comparisons.items():
        lines.append(f"| OpenCL / {name} | **{result['status']}** | {result['rel_tolerance']:g} | {result['abs_floor']:g} |")
    lines += ['','Rapports, lignes de commandes, fichiers CrossSec et empreintes EXE : `results.json`.']
    (resultdir/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT',resultdir/'REPORT.md')
    return 0 if all(x['status']=='PASS' for x in comparisons.values()) else 1


if __name__=='__main__':
    raise SystemExit(main())
