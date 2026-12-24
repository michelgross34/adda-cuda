"""Compare original CPU angular fields with CUDA-batched fields.

Usage:
  python tests/validate_farfield_cuda.py --exe build_farfield_debug/bin/adda_cuda.exe
  python tests/validate_farfield_cuda.py --exe build_farfield_debug/bin/adda_cuda_single.exe --quick

Runs the SAME CUDA executable with ADDA_CUDA_FARFIELD=0 and =1, so geometry,
illumination, solver, precision, scattering conventions and output formatting
are otherwise identical. All numerical files are kept for independent review.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
ANGLES=ROOT/"tests"/"2exec"
FLOAT_PATTERN=re.compile(r"(?<![A-Za-z])[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?|nan|inf)(?![A-Za-z])",re.I)

def vectors(text):
    """Extract numerical columns from data rows, ignoring text-only headings."""
    out=[]
    for line in text.splitlines():
        stripped=line.strip()
        if not stripped: continue
        vals=[]
        for token in FLOAT_PATTERN.findall(stripped):
            try:
                vals.append(float(token))
            except ValueError: pass
        if vals:
            out.append(vals)
    return out

CASES=[
    ("sphere8", [
        "-grid","8", "-shape","sphere", "-m","1.5","0.1", "-ntheta","31",
        "-eps","4", "-iter","bcgs2", "-pol","rrc", "-sym","no",
    ]),
    ("ellipsoid16_oblique", [
        "-grid","16", "-shape","ellipsoid","0.7","1.3",
        "-m","1.65","0.12","-prop","1","2","3",
        "-ntheta","49","-eps","4", "-iter","bcgs2", "-pol","rrc", "-sym","no",
    ]),
    ("sphere12_igt", [
        "-grid","12", "-shape","sphere", "-m","1.4","0.05",
        "-ntheta","37","-eps","4", "-iter","bcgs2", "-pol","rrc",
        "-scat","igt_so", "-sym","no",
    ]),
]
COMMON=[
    "-scat_matr","both",
    "-store_scat_grid", "-scat_grid_inp",str(ANGLES/"sp.dat"),
    "-alldir_inp",str(ANGLES/"adp.dat"),"-Csca"
]
FILE_NAMES=("CrossSec-X","CrossSec-Y","ampl_scatgrid","mueller_scatgrid")

def compare_file(a:Path,b:Path, single:bool):
    x=vectors(a.read_text(encoding="utf-8",errors="replace"))
    y=vectors(b.read_text(encoding="utf-8",errors="replace"))
    if len(x)!=len(y) or any(len(t)!=len(u) for t,u in zip(x,y)):
        raise AssertionError(f"shape difference {a.name}: {list(map(len,x))[:10]} vs {list(map(len,y))[:10]}")
    flatten=[(t,u) for rowx,rowy in zip(x,y) for t,u in zip(rowx,rowy)]
    if not flatten: raise AssertionError("empty numerical data")
    if any(not(math.isfinite(t) and math.isfinite(u)) for t,u in flatten):
        raise AssertionError(f"NaN or inf in {a.name}")
    scale=max(max(abs(t),abs(u)) for t,u in flatten)
    linf=max(abs(t-u) for t,u in flatten)
    norm=linf/max(scale,1e-20)
    # In reduced precision GPU math, the summation order is different.
    tolerance=3e-4 if single else 3e-6
    return {"rows":len(x),"max_abs":linf,"max_data":scale,
            "normalized_linf":norm,"tolerance":tolerance,
            "pass":norm<=tolerance}

def run(exe:Path,args:list[str], mode:str, folder:Path,timeout:float):
    target=folder/mode
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite existing result directory: {target}")
    env=os.environ.copy()
    env["ADDA_CUDA_FARFIELD"]=mode
    # DLLs for FFTW3, MinGW and split CUDA may be staged in separate locations.
    libs=[
        exe.parent,
        ROOT/"cuda-backend"/"kernels",
        ROOT/"cuda-backend"/"release",
        ROOT.parent/"if-dda-master"/"fftw",
        Path(r"F:\mingw64_11.2\bin"),
    ]
    env["PATH"]=os.pathsep.join(str(d) for d in libs)+os.pathsep+env.get("PATH","")
    cmd=[str(exe),*args,*COMMON,"-dir",str(target)]
    start=time.perf_counter()
    try:
        p=subprocess.run(cmd,cwd=folder,env=env,encoding="utf-8",
                         errors="replace",capture_output=True,timeout=timeout)
        secs=time.perf_counter()-start
        txt=p.stdout+"\n"+p.stderr
        rc=p.returncode
    except subprocess.TimeoutExpired as exc:
        secs=time.perf_counter()-start
        txt=(exc.stdout or b"")+(exc.stderr or b"")
        if isinstance(txt,bytes):txt=txt.decode("utf-8","replace")
        rc=124
    (folder/f"{mode}.stdout.txt").write_text(txt,encoding="utf-8")
    if rc!=0:raise RuntimeError(f"{exe.name} {mode} exit {rc} after {secs:.2f}s:\n{txt[-2600:]}")
    if not target.is_dir():raise RuntimeError(f"missing ADDA output dir {target}")
    return {"seconds":secs,"exit_code":rc,"command":cmd}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",required=True,type=Path,help="An adda_cuda* executable")
    ap.add_argument("--quick",action="store_true",help="Run first two cases only")
    ap.add_argument("--timeout",type=float,default=240)
    ap.add_argument("--results",type=Path,default=ROOT/"tests"/"results_farfield_validation")
    args=ap.parse_args()
    exe=args.exe.resolve()
    if not exe.is_file():raise FileNotFoundError(exe)
    single=("single" in exe.name.lower() or exe.name.lower()=="adda_low_mem.exe")
    base=args.results.resolve()/exe.stem
    base.mkdir(parents=True,exist_ok=True)
    summary={"executable":str(exe),"float32":single,"cases":[]}
    for label,flags in (CASES[:2] if args.quick else CASES):
        case=base/label
        case.mkdir(parents=True,exist_ok=True)
        print("CASE",exe.name,label,flush=True)
        cpu=run(exe,flags,"0",case,args.timeout)
        gpu=run(exe,flags,"1",case,args.timeout)
        comparisons={}
        for file in FILE_NAMES:
            a=case/"0"/file
            b=case/"1"/file
            if not a.is_file() or not b.is_file():
                raise RuntimeError(f"Missing {file} in {a.parent} / {b.parent}")
            comparisons[file]=compare_file(a,b,single)
        passed=all(val["pass"] for val in comparisons.values())
        row={"label":label,"cpu_seconds":cpu["seconds"],
             "gpu_seconds":gpu["seconds"],
             "files":comparisons,"passed":passed,
             "commands":{"cpu":cpu["command"],"gpu":gpu["command"]}}
        summary["cases"].append(row)
        (base/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("  RESULT",label,"GPU vs CPU PASS",passed,
              "CPU_s",round(cpu["seconds"],3),
              "GPU_s",round(gpu["seconds"],3),
              "MAX_NORM_LINF",max(v["normalized_linf"] for v in comparisons.values()),
              flush=True)
        if not passed:raise SystemExit(2)
    print("ALL",exe.name,"PASS",len(summary["cases"]),"/",len(summary["cases"]),flush=True)

if __name__=="__main__":
    main()

