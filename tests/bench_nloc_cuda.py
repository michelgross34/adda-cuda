"""Benchmark C99 vs CUDA for nonlocal spatial Green in the SAME ADDA executable.

Comparisons cover two NLOC interaction models and report native 'init Dmatrix'
timings, wall clock, and all numerical CrossSec-X/Y values. Other opt-in CUDA
features are disabled to isolate the new spatial Green kernel.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
FIELDS=re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*(.*?)\s*$",re.M)
NUMS=re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?")
def cross(path):
    parsed={}
    for match in FIELDS.finditer(path.read_text(encoding="utf-8",errors="replace")):
        values=[float(v) for v in NUMS.findall(match.group(2))]
        if values:parsed[match.group(1)]=values
    return parsed
def run(exe,grid,kind,rp,mode,parent,timeout):
    out=parent/mode
    if out.exists():raise FileExistsError(out)
    env=os.environ.copy()
    env.update({
        "ADDA_CUDA_GREEN_NLOC":"1" if mode=="1" else "0",
        "ADDA_CUDA_GREEN_NLOC_FUSED":"1" if mode=="2" else "0",
        "ADDA_CUDA_GREEN_FUSED":"0","ADDA_CUDA_GREEN_POINT":"0",
        "ADDA_CUDA_GREEN_FFT":"0","ADDA_CUDA_FARFIELD":"0",
        "ADDA_CUDA_CROSSSECTIONS":"0","ADDA_CUDA_FORCE":"0",
        "ADDA_CUDA_ILLUMINATION":"0",
        "ADDA_CUDA_ILLUMINATION_GAUSSIAN":"0",
        "ADDA_CUDA_ILLUMINATION_DIPOLE":"0",
    })
    env["PATH"]=os.pathsep.join([
        str(exe.parent),str(ROOT/"cuda-backend/kernels"),
        str(ROOT/"cuda-backend/release"),
        str(ROOT.parent/"if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",env.get("PATH",""),
    ])
    cmd=[str(exe),"-grid",str(grid),"-shape","sphere",
         "-m","1.5","0.1","-eps","4","-maxiter","250",
         "-iter","bcgs2","-int",kind,str(rp),
         "-pol","ldr","-sym","no","-scat_matr","none",
         "-dir",str(out)]
    t=time.perf_counter()
    p=subprocess.run(cmd,cwd=parent,env=env,capture_output=True,
                     encoding="utf-8",errors="replace",timeout=timeout)
    wall=time.perf_counter()-t
    (parent/(mode+".stdout.txt")).write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
    if p.returncode:raise RuntimeError(f"{kind}, grid={grid}, mode={mode}: {(p.stdout+p.stderr)[-3000:]}")
    log=(out/"log").read_text(encoding="utf-8",errors="replace")
    marker=f"Spatial Green backend: CUDA nonlocal ({kind})."
    fused_marker=f"Green backend: CUDA fused nonlocal ({kind})."
    if (marker in log)!=(mode=="1") or (fused_marker in log)!=(mode=="2"):
        raise RuntimeError(f"Incorrect backend route: expected {marker} / {fused_marker}")
    match=re.search(r"init Dmatrix:\s*([0-9.]+)",log)
    if not match:raise RuntimeError("Missing init Dmatrix timing")
    return {"grid":grid,"model":kind,"Rp":rp,"mode":mode,
            "init_Dmatrix_seconds":float(match.group(1)),"wall_seconds":wall,
            "cross_sections":{x:cross(out/x) for x in ("CrossSec-X","CrossSec-Y")},
            "command":cmd}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",type=Path,
        default=ROOT/"build_farfield_cuda_debug/bin/adda_cuda.exe")
    ap.add_argument("--grid",type=int,nargs="+",default=[32,64])
    ap.add_argument("--model",choices=("nloc","nloc_av","both"),default="both")
    ap.add_argument("--rp",type=float,default=0.1)
    ap.add_argument("--timeout",type=float,default=300)
    ap.add_argument("--results",type=Path,default=ROOT/"tests/results_nloc_benchmark")
    args=ap.parse_args()
    exe=args.exe.resolve()
    target=args.results.resolve()/exe.stem
    target.mkdir(parents=True,exist_ok=True)
    records=[]
    kinds=("nloc","nloc_av") if args.model=="both" else (args.model,)
    for kind in kinds:
        for grid in args.grid:
            folder=target/f"{kind}_{grid}"
            folder.mkdir(parents=True,exist_ok=True)
            print("BENCH",kind,grid,"CPU",flush=True)
            cpu=run(exe,grid,kind,args.rp,"0",folder,args.timeout)
            print("BENCH",kind,grid,"CUDA two-stage",flush=True)
            gpu=run(exe,grid,kind,args.rp,"1",folder,args.timeout)
            print("BENCH",kind,grid,"CUDA fused",flush=True)
            fused=run(exe,grid,kind,args.rp,"2",folder,args.timeout)
            for candidate in (gpu,fused):
                for pol in ("CrossSec-X","CrossSec-Y"):
                    a=cpu["cross_sections"][pol];b=candidate["cross_sections"][pol]
                    if a.keys()!=b.keys():raise AssertionError(f"Field mismatch {pol}")
                    for label in a:
                        if len(a[label])!=len(b[label]):raise AssertionError(f"Width mismatch {pol}/{label}")
                        for x,y in zip(a[label],b[label]):
                            if not math.isfinite(x) or not math.isfinite(y):raise ArithmeticError("Nonfinite output")
                            if abs(x-y)>max(1e-8,5e-6*max(abs(x),abs(y))):
                                raise AssertionError(f"Output mismatch {pol}/{label}: {x} vs {y}")
            speedup=cpu["init_Dmatrix_seconds"]/max(fused["init_Dmatrix_seconds"],1e-15)
            records.append({"model":kind,"grid":grid,
                            "cpu_init_s":cpu["init_Dmatrix_seconds"],
                            "cuda_init_s":gpu["init_Dmatrix_seconds"],
                            "cuda_fused_init_s":fused["init_Dmatrix_seconds"],
                            "cpu_wall_s":cpu["wall_seconds"],
                            "cuda_wall_s":gpu["wall_seconds"],
                            "cuda_fused_wall_s":fused["wall_seconds"],
                            "init_speedup":speedup,"validated":True,
                            "cpu_command":cpu["command"],"cuda_command":gpu["command"],
                            "cuda_fused_command":fused["command"]})
            (target/"benchmark.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
            print("RESULT",kind,grid,"PASS",
                  "CPU_init",cpu["init_Dmatrix_seconds"],
                  "CUDA_two_stage_init",gpu["init_Dmatrix_seconds"],
                  "CUDA_fused_init",fused["init_Dmatrix_seconds"],
                  "CPU/fused",round(speedup,3),flush=True)
    with (target/"benchmark.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=("model","grid","cpu_init_s","cuda_init_s",
                        "cuda_fused_init_s","cpu_wall_s","cuda_wall_s",
                        "cuda_fused_wall_s","init_speedup","validated"))
        writer.writeheader()
        for row in records:writer.writerow({key:row[key] for key in writer.fieldnames})
if __name__=="__main__":main()

