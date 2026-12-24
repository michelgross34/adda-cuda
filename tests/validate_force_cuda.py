"""Validate CUDA radiation force against original CPU pair summation in ADDA.

Every run uses the same executable with ADDA_CUDA_FORCE=0/1 and all other
optional CUDA stages held fixed. Checks selected route in log, cross sections,
forces per occupied voxel, and finite values. Results and commands in JSON.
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
CASES=[
    ("sphere8",["-grid","8","-shape","sphere","-store_force"],True),
    ("ellipsoid12",["-grid","12","-shape","ellipsoid","0.7","1.3","-store_force"],True),
    ("sphere12_nostore",["-grid","12","-shape","sphere"],False),
    ("sphere16",["-grid","16","-shape","sphere","-store_force"],True),
]
COMMON=["-m","1.5","0.1","-eps","4","-iter","bcgs2","-int","poi",
        "-pol","ldr","-sym","no","-scat","dr","-scat_matr","none","-Cpr"]
KEYLINE=re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*(.*?)\s*$")
FLOAT=re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?(?![A-Za-z])")
def parse_cross(path):
    fields={}
    for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
        match=KEYLINE.match(line)
        if match:
            name=match.group(1)
            vals=[float(x) for x in FLOAT.findall(match.group(2))]
            if vals: fields[name]=vals
    for key in ("Cext","Cabs","Cext.a","Csca.g","Cpr","Qpr"):
        if key not in fields:
            raise ValueError(f"Missing {key} in {path}: {fields}")
    return fields
def parse_force(path):
    lines=path.read_text(encoding="utf-8",errors="replace").splitlines()
    if not lines or "Fx" not in lines[0] or "Fy" not in lines[0] or "Fz" not in lines[0]:
        raise ValueError(f"Missing force header {path}")
    data=[]
    for line in lines[1:]:
        if line.strip():
            vals=[float(x) for x in line.split()]
            if len(vals)!=7: raise ValueError(f"Malformed force row {line}")
            data.append(vals)
    if not data:raise ValueError(f"Empty force file {path}")
    return data
def compare_vectors(a,b,single,kind):
    if len(a)!=len(b):raise ValueError(f"Count difference for {kind}")
    tol=3e-4 if single else 3e-6
    abs_floor=2e-6 if single else 2e-10
    col_count=len(a[0])
    if any(len(x)!=col_count for x in a+b):raise ValueError(f"Column mismatch {kind}")
    result=[]
    for j in range(col_count):
        maxval=max(max(abs(row[j]) for row in a),max(abs(row[j]) for row in b))
        maxdiff=max(abs(x[j]-y[j]) for x,y in zip(a,b))
        err=maxdiff/max(maxval,1e-20)
        floor=abs_floor if (kind=="CrossSec" or j>=3) else 1e-10
        passed=(err<=tol or maxdiff<=floor)
        result.append({"column":j,"absolute":maxdiff,"relative_linf":err,
                       "scale":maxval,"threshold":tol,"passed":bool(passed)})
    return result
def run(exe,flags,name,dest,mode,has_force,timeout):
    folder=dest/mode
    if folder.exists():raise FileExistsError(folder)
    env=os.environ.copy()
    env.update({
        "ADDA_CUDA_FORCE":mode,
        "ADDA_CUDA_GREEN_FUSED":"0","ADDA_CUDA_GREEN_POINT":"0",
        "ADDA_CUDA_GREEN_FFT":"0","ADDA_CUDA_FARFIELD":"0",
        "ADDA_CUDA_ILLUMINATION":"0","ADDA_CUDA_CROSSSECTIONS":"0",
    })
    env["PATH"]=os.pathsep.join([str(exe.parent),str(ROOT/"cuda-backend/kernels"),
        str(ROOT/"cuda-backend/release"),str(ROOT.parent/"if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",env.get("PATH","")])
    command=[str(exe),*flags,*COMMON,"-dir",str(folder)]
    start=time.perf_counter()
    proc=subprocess.run(command,cwd=dest,env=env,capture_output=True,
                        text=True,encoding="utf-8",errors="replace",timeout=timeout)
    wall=time.perf_counter()-start
    (dest/(mode+".stdout.txt")).write_text(proc.stdout+"\n"+proc.stderr,encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"{exe.name} {name} {mode} exit={proc.returncode}:\n"+(proc.stdout+proc.stderr)[-3000:])
    log=(folder/"log").read_text(encoding="utf-8",errors="replace")
    marker="Radiation force backend: CUDA direct pair sum."
    occurrences=log.count(marker)
    if (mode=="1" and occurrences!=2) or (mode=="0" and occurrences!=0):
        raise RuntimeError(f"{exe.name} {name}/{mode} CUDA-force marker count {occurrences} != {2 if mode=='1' else 0}")
    cross={pol:parse_cross(folder/pol) for pol in ("CrossSec-X","CrossSec-Y")}
    forces={pol:parse_force(folder/pol) for pol in ("RadForce-X","RadForce-Y")} if has_force else {}
    timing=re.search(r"Other sc.quantities:\s*([0-9.]+)",log)
    return {"command":command,"wall_seconds":wall,
            "other_scattering_s":float(timing.group(1)) if timing else None,
            "cross_sections":cross,"forces":forces,
            "force_cuda_logged":occurrences}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",required=True,type=Path)
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--timeout",type=float,default=240)
    ap.add_argument("--results",type=Path,default=ROOT/"tests/results_force_cuda_pipeline")
    args=ap.parse_args()
    exe=args.exe.resolve()
    if not exe.is_file():raise FileNotFoundError(exe)
    single=("single" in exe.name or exe.name=="adda_low_mem.exe")
    dest=args.results.resolve()/exe.stem
    dest.mkdir(parents=True,exist_ok=True)
    cases=CASES[:2] if args.quick else CASES
    summary={"exe":str(exe),"single":single,"cases":[]}
    for name,flags,has_force in cases:
        folder=dest/name
        folder.mkdir(parents=True,exist_ok=True)
        print("CASE",exe.name,name,flush=True)
        cpu=run(exe,flags,name,folder,"0",has_force,args.timeout)
        gpu=run(exe,flags,name,folder,"1",has_force,args.timeout)
        metrics={}
        for pol in ("CrossSec-X","CrossSec-Y"):
            x=cpu["cross_sections"][pol]; y=gpu["cross_sections"][pol]
            if x.keys()!=y.keys():raise ValueError(f"{pol} cross-section keys mismatch")
            for key in x:
                metrics[f"{pol}/{key}"]=compare_vectors([x[key]],[y[key]],single,"CrossSec")
            if has_force:
                metrics[f"RadForce-{pol[-1]}"]=compare_vectors(
                    cpu["forces"][f"RadForce-{pol[-1]}"],
                    gpu["forces"][f"RadForce-{pol[-1]}"],single,"RadForce")
        passed=all(item["passed"] for vals in metrics.values() for item in vals)
        result={"name":name,"passed":passed,
                "cpu_wall_s":cpu["wall_seconds"],"gpu_wall_s":gpu["wall_seconds"],
                "cpu_force_scattering_s":cpu["other_scattering_s"],
                "gpu_force_scattering_s":gpu["other_scattering_s"],
                "commands":{"cpu":cpu["command"],"gpu":gpu["command"]},
                "metrics":metrics}
        summary["cases"].append(result)
        (dest/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        maxdiff=max(item["relative_linf"] for vals in metrics.values() for item in vals)
        print("RESULT",name,"PASS",passed,"max normalized",maxdiff,
              "CPU_s",round(cpu["wall_seconds"],3),
              "GPU_s",round(gpu["wall_seconds"],3),flush=True)
        if not passed:raise SystemExit(2)
    print("ALL_PASS",exe.name,len(cases),flush=True)
if __name__=="__main__":
    main()

