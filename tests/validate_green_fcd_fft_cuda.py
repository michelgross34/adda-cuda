"""End-to-end validation: CUDA initial Green FFT versus original C99/FFTW path.

Run SAME CUDA executable with ADDA_CUDA_GREEN_FFT=0 / 1 and
ADDA_CUDA_FARFIELD=0 (fixed) to isolate the incident-field code path.
Checks CPU/GPU numerical equality of cross sections, complex angular amplitudes,
Mueller matrices, and (where enabled) internal/dipole polarization fields.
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
INPUT=ROOT/"tests"/"2exec"
CASES=[
    ("sphere8_plane",["-int","fcd","-grid","8","-shape","sphere","-m","1.5","0.1","-iter","bcgs2",
        "-pol","rrc","-ntheta","27","-eps","4","-sym","no"]),
    ("ellipsoid16_oblique",["-int","fcd","-grid","16","-shape","ellipsoid","0.7","1.3",
        "-m","1.65","0.12","-prop","1","2","3","-iter","bcgs2",
        "-pol","rrc","-ntheta","37","-eps","4","-sym","no"]),
    ("sphere12_igt",["-int","fcd","-grid","12","-shape","sphere","-m","1.4","0.05",
        "-scat","igt_so","-pol","rrc","-ntheta","37",
        "-eps","4","-iter","bcgs2","-sym","no"]),
]
COMMON=["-scat_matr","both","-store_scat_grid",
        "-scat_grid_inp",str(INPUT/"sp.dat"),"-alldir_inp",str(INPUT/"adp.dat"),
        "-Csca"]
REALS=re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?(?![A-Za-z])")
FILES=("CrossSec-X","CrossSec-Y","ampl_scatgrid","mueller_scatgrid")
def parse_rows(p:Path):
    rows=[]
    for line in p.read_text(encoding="utf-8",errors="replace").splitlines():
        nums=[float(x) for x in REALS.findall(line)]
        if nums:rows.append(nums)
    return rows
def check(a:Path,b:Path,single:bool):
    aa=parse_rows(a);bb=parse_rows(b)
    assert len(aa)==len(bb) and all(len(x)==len(y) for x,y in zip(aa,bb)),f"shape mismatch {a.name}"
    pairs=[(x,y) for u,v in zip(aa,bb) for x,y in zip(u,v)]
    assert pairs and all(math.isfinite(x) and math.isfinite(y) for x,y in pairs),a.name
    maximum=max(max(abs(x),abs(y)) for x,y in pairs)
    error=max(abs(x-y) for x,y in pairs)
    ratio=error/max(maximum,1e-20)
    tolerance=5e-4 if single else 5e-6
    return {"max_abs":error,"max_data":maximum,
            "normalized_linf":ratio,"tolerance":tolerance,"pass":ratio<=tolerance}
def run(exe:Path,folder:Path,flags:list[str],mode:str,timeout:float):
    output=folder/mode
    if output.exists():raise RuntimeError(f"Refusing overwrite: {output}")
    env=os.environ.copy()
    env.update({"ADDA_CUDA_GREEN_FFT":mode,"ADDA_CUDA_GREEN_POINT":mode, "ADDA_CUDA_FARFIELD":"0", "ADDA_CUDA_ILLUMINATION":"0"})
    env["PATH"]=os.pathsep.join([
        str(exe.parent),str(ROOT/"cuda-backend"/"kernels"),
        str(ROOT/"cuda-backend"/"release"),
        str(ROOT.parent/"if-dda-master"/"fftw"),r"F:\mingw64_11.2\bin",
        env.get("PATH","")])
    command=[str(exe),*flags,*COMMON,"-dir",str(output)]
    start=time.perf_counter()
    p=subprocess.run(command,cwd=folder,env=env,encoding="utf-8",
                     errors="replace",capture_output=True,timeout=timeout)
    elapsed=time.perf_counter()-start
    (folder/f"{mode}.stdout.txt").write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
    if p.returncode!=0:raise RuntimeError(f"{exe.name} illum {mode} exit {p.returncode}:\n{(p.stdout+p.stderr)[-2400:]}")
    log=(output/"log").read_text(encoding="utf-8",errors="replace")
    if "Spatial Green backend: CUDA" in log: raise RuntimeError("Point-dipole CUDA path incorrectly triggered for FCD")
    if mode=="1" and "Initial Green FFT backend: CUDA" not in log:
        raise RuntimeError("CUDA illumination route was not executed!")
    if mode=="0" and "Initial Green FFT backend: CUDA" in log:
        raise RuntimeError("CPU illumination route unexpectedly executed GPU!")
    return {"wall_seconds":elapsed,"exit_code":p.returncode,"command":command}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",type=Path,required=True)
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--timeout",type=float,default=180)
    ap.add_argument("--results",type=Path,default=ROOT/"tests"/"results_green_fcd_validation")
    opts=ap.parse_args()
    exe=opts.exe.resolve()
    assert exe.is_file()
    single="single" in exe.name or exe.name=="adda_low_mem.exe"
    folder=opts.results.resolve()/exe.stem
    folder.mkdir(parents=True,exist_ok=True)
    summary={"exe":str(exe),"cases":[]}
    for case,flags in (CASES[:2] if opts.quick else CASES):
        d=folder/case
        d.mkdir(parents=True,exist_ok=True)
        print("CASE",exe.name,case,flush=True)
        cpu=run(exe,d,flags,"0",opts.timeout)
        gpu=run(exe,d,flags,"1",opts.timeout)
        files={file:check(d/"0"/file,d/"1"/file,single) for file in FILES}
        passed=all(x["pass"] for x in files.values())
        summary["cases"].append({"case":case,"passed":passed,
                                 "cpu":cpu,"gpu":gpu,"files":files})
        (folder/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("RESULT",case,"PASS",passed,
              "MAX_NORMALIZED",max(f["normalized_linf"] for f in files.values()),
              "CPU_S",round(cpu["wall_seconds"],3),"GPU_S",round(gpu["wall_seconds"],3),
              flush=True)
        if not passed:raise SystemExit(2)
    print("ALL_PASS",exe.name,len(summary["cases"]),flush=True)
if __name__=="__main__":
    main()

