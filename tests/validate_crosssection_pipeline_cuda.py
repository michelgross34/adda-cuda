"""Compare CPU and CUDA sections Cext/Cabs/decay with identical binaries.

C99 applies all physical normalizations. CUDA is opt-in and calculates only
the dipole reductions. Checks activation modes in the native ADDA log.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
COMMON=["-grid","12","-shape","sphere","-m","1.5","0.1","-eps","4",
        "-iter","bcgs2","-int","poi","-pol","ldr","-sym","no",
        "-scat_matr","none"]
CASES=[
    ("centered_plane_dr",["-beam","plane","-scat","dr"],[0]),
    ("davis3_dr",["-beam","davis3","4","-beam_center","0","0","0","-scat","dr"],[0,1]),
    ("dipole_dr",["-beam","dipole","-beam_center","0","0","6",
                  "-prop","1","0","0","-scat","dr"],[0,1,2]),
    ("dipole_fin",["-beam","dipole","-beam_center","0","0","6",
                   "-prop","1","0","0","-scat","fin"],[0,1,2]),
]
PAT=re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*([-+0-9.eE]+)\s*$",re.M)
def run(exe:Path,case:Path,params,mode,expected_modes,timeout):
    out=case/mode
    if out.exists():raise FileExistsError(out)
    env=os.environ.copy()
    env.update({
        "ADDA_CUDA_CROSSSECTIONS":mode,
        "ADDA_CUDA_FARFIELD":"0","ADDA_CUDA_ILLUMINATION":"0",
        "ADDA_CUDA_GREEN_POINT":"0","ADDA_CUDA_GREEN_FFT":"0",
    })
    env["PATH"]=os.pathsep.join([str(exe.parent),str(ROOT/"cuda-backend/kernels"),
        str(ROOT/"cuda-backend/release"),str(ROOT.parent/"if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",env.get("PATH","")])
    command=[str(exe),*COMMON,*params,"-dir",str(out)]
    start=time.perf_counter()
    p=subprocess.run(command,cwd=case,env=env,capture_output=True,
                     encoding="utf-8",errors="replace",timeout=timeout)
    elapsed=time.perf_counter()-start
    (case/f"{mode}.stdout.txt").write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"{exe.name} {case.name} mode={mode} failed {p.returncode}\n{(p.stdout+p.stderr)[-3000:]}")
    if not (out/"log").is_file():
        raise RuntimeError(f"ADDA log missing: {out/'log'}")
    log=(out/"log").read_text(encoding="utf-8",errors="replace")
    for m in (0,1,2):
        marker=f"Cross-section backend: CUDA reduction (mode {m})."
        if (marker in log)!=(mode=="1" and m in expected_modes):
            raise RuntimeError(f"Bad route, expected {m in expected_modes} got {marker in log}: {case.name}/{mode}/mode{m}")
    return {"seconds":elapsed,"exit_code":p.returncode,"command":command}
def fields(out:Path):
    values={}
    for pol in ("CrossSec-X","CrossSec-Y"):
        path=out/pol
        if not path.is_file():raise RuntimeError(f"Missing {path}")
        parsed={k:float(v) for k,v in PAT.findall(path.read_text(encoding="utf-8",errors="replace"))}
        for required in ("Cext","Cabs"):
            if required not in parsed:raise RuntimeError(f"Missing {required} in {pol}: {parsed}")
        values[pol]=parsed
    return values
def compare(a,b,single):
    results={}
    for pol in a:
        if a[pol].keys()!=b[pol].keys():
            raise RuntimeError(f"{pol} fields not identical: {a[pol].keys()}, {b[pol].keys()}")
        for key in a[pol]:
            x,y=a[pol][key],b[pol][key]
            if not (math.isfinite(x) and math.isfinite(y)):
                raise RuntimeError(f"not finite: {pol} {key}")
            scale=max(abs(x),abs(y),1e-12)
            err=abs(x-y)
            ratio=err/scale
            tol=5e-4 if single else 8e-6
            passed=ratio<tol or err<(1e-6 if single else 1e-10)
            results[f"{pol}/{key}"]={"cpu":x,"gpu":y,"max_abs":err,
                                    "rel":ratio,"passed":passed}
    return results
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",required=True,type=Path)
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--results",type=Path,default=ROOT/"tests/results_crosssection_pipeline")
    ap.add_argument("--timeout",type=float,default=180)
    opts=ap.parse_args()
    exe=opts.exe.resolve()
    assert exe.is_file(),exe
    single="single" in exe.name or exe.name=="adda_low_mem.exe"
    dest=opts.results.resolve()/exe.stem
    dest.mkdir(parents=True,exist_ok=True)
    summary={"exe":str(exe),"cases":[]}
    run_cases=CASES[:2] if opts.quick else CASES
    for name,args,expected in run_cases:
        folder=dest/name
        folder.mkdir(parents=True,exist_ok=True)
        print("CASE",exe.name,name,flush=True)
        cpu=run(exe,folder,args,"0",expected,opts.timeout)
        gpu=run(exe,folder,args,"1",expected,opts.timeout)
        metrics=compare(fields(folder/"0"),fields(folder/"1"),single)
        passed=all(x["passed"] for x in metrics.values())
        summary["cases"].append({"name":name,"cpu":cpu,"gpu":gpu,
                                 "expected_gpu_modes":expected,
                                 "values":metrics,"passed":passed})
        (dest/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("RESULT",name,"PASS",passed,"max_rel",max(x["rel"] for x in metrics.values()),
              "CPU_sec",round(cpu["seconds"],3),"GPU_sec",round(gpu["seconds"],3),flush=True)
        if not passed:raise SystemExit(2)
    print("ALL_PASS",exe.name,len(run_cases),flush=True)
if __name__=="__main__":
    main()

