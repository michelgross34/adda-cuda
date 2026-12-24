"""C99 NLOC / NLOC_AV Green vs new CUDA spatial Green with identical solver.

Each experiment runs the SAME CUDA executable with feature OFF (original C99)
and ON (CUDA kernel), while holding every other optional GPU feature OFF.
Verifies GPU routing from native ADDA log and compares cross sections,
complex internal fields, angular amplitudes and Mueller matrices.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/"tests"/"2exec"
CASES=(
    ("nloc_sphere8",["-grid","8","-shape","sphere","-m","1.5","0.1",
                     "-int","nloc","0.1","-pol","ldr","-sym","no"]),
    ("nlocav_sphere12",["-grid","12","-shape","sphere","-m","1.5","0.1",
                       "-int","nloc_av","0.1","-pol","ldr","-sym","no"]),
    ("nloc_ellipsoid16_oblique",["-grid","16","-shape","ellipsoid","0.7","1.3",
                                 "-prop","1","2","3","-m","1.65","0.12",
                                 "-int","nloc","0.15","-pol","ldr","-sym","no"]),
    ("nlocav_zero_width12",["-grid","12","-shape","sphere","-m","1.4","0.05",
                             "-int","nloc_av","0","-pol","ldr","-sym","no"]),
)
COMMON=(
    "-iter","bcgs2","-eps","4","-maxiter","250",
    "-scat_matr","both","-ntheta","31",
    "-scat_grid_inp",str(INPUT/"sp.dat"),"-store_scat_grid",
    "-alldir_inp",str(INPUT/"adp.dat"),"-store_int_field","-Csca",
)
FILES=("CrossSec-X","CrossSec-Y","ampl_scatgrid","mueller_scatgrid",
       "IntField-X","IntField-Y")

def compare(a:Path,b:Path,single:bool):
    # Reuse the validated numeric file comparator for the far-field milestone.
    spec=importlib.util.spec_from_file_location(
        "validate_farfield_cuda",ROOT/"tests/validate_farfield_cuda.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compare_file(a,b,single)

def run(exe:Path,flags:list[str],dest:Path,mode:str,timeout:float,
        cuda_fft:bool,fused:bool):
    target=dest/mode
    if target.exists():
        raise FileExistsError(f"Existing output directory: {target}")
    env=os.environ.copy()
    env.update({
        "ADDA_CUDA_GREEN_NLOC":"0" if fused else mode,
        "ADDA_CUDA_GREEN_NLOC_FUSED":mode if fused else "0",
        "ADDA_CUDA_GREEN_FUSED":"0","ADDA_CUDA_GREEN_POINT":"0",
        "ADDA_CUDA_GREEN_FFT":"1" if cuda_fft and mode=="1" and not fused else "0",
        "ADDA_CUDA_FARFIELD":"0","ADDA_CUDA_CROSSSECTIONS":"0",
        "ADDA_CUDA_FORCE":"0","ADDA_CUDA_ILLUMINATION":"0",
        "ADDA_CUDA_ILLUMINATION_DIPOLE":"0",
        "ADDA_CUDA_ILLUMINATION_GAUSSIAN":"0",
    })
    env["PATH"]=os.pathsep.join([
        str(exe.parent),str(ROOT/"cuda-backend/kernels"),
        str(ROOT/"cuda-backend/release"),
        str(ROOT.parent/"if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",env.get("PATH",""),
    ])
    cmd=[str(exe),*flags,*COMMON,"-dir",str(target)]
    t=time.perf_counter()
    p=subprocess.run(cmd,cwd=dest,env=env,capture_output=True,
                     encoding="utf-8",errors="replace",timeout=timeout)
    wall=time.perf_counter()-t
    (dest/f"{mode}.stdout.txt").write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"{exe.name} mode={mode} exit={p.returncode}\n{(p.stdout+p.stderr)[-3000:]}")
    if not (target/"log").is_file():raise RuntimeError(f"ADDA log not generated: {target}")
    log=(target/"log").read_text(encoding="utf-8",errors="replace")
    label="nloc_av" if "-int nloc_av " in " ".join(flags)+" " else "nloc"
    marker=(f"Green backend: CUDA fused nonlocal ({label})."
            if fused else f"Spatial Green backend: CUDA nonlocal ({label}).")
    if (marker in log)!=(mode=="1"):
        raise AssertionError(f"Wrong spatial Green execution path: {exe.name}/{target}, expected marker {marker}")
    fft_marker="Initial Green FFT backend: CUDA"
    if (fft_marker in log)!=(cuda_fft and mode=="1" and not fused):
        raise AssertionError(f"Wrong Green FFT path: {exe.name}/{target}")
    return {"wall_seconds":wall,"command":cmd,"native_backend":marker if mode=="1" else "C99"}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",required=True,type=Path)
    ap.add_argument("--quick",action="store_true")
    ap.add_argument("--cuda-fft",action="store_true",
                    help="Also enable the existing CUDA Green FFT after NLOC kernel")
    ap.add_argument("--fused",action="store_true",
                    help="Run the resident NLOC kernel and all 6 cuFFTs as one GPU stage")
    ap.add_argument("--timeout",type=float,default=240)
    ap.add_argument("--results",type=Path,default=ROOT/"tests/results_nloc_pipeline")
    args=ap.parse_args()
    if args.cuda_fft and args.fused:
        ap.error("--cuda-fft and --fused are distinct alternatives")
    exe=args.exe.resolve()
    if not exe.is_file():raise FileNotFoundError(exe)
    single="single" in exe.name or exe.name.lower()=="adda_low_mem.exe"
    out=args.results.resolve()/exe.stem
    out.mkdir(parents=True,exist_ok=True)
    data={"executable":str(exe),"precision":"single" if single else "double","cases":[]}
    cases=CASES[:2] if args.quick else CASES
    for name,flags in cases:
        folder=out/name
        folder.mkdir(parents=True,exist_ok=True)
        print("CASE",exe.name,name,flush=True)
        cpu=run(exe,flags,folder,"0",args.timeout,args.cuda_fft,args.fused)
        gpu=run(exe,flags,folder,"1",args.timeout,args.cuda_fft,args.fused)
        metrics={}
        for filename in FILES:
            a=folder/"0"/filename;b=folder/"1"/filename
            if not a.is_file() or not b.is_file():
                raise RuntimeError(f"Missing comparison file: {a} / {b}")
            metrics[filename]=compare(a,b,single)
        passed=all(value["pass"] for value in metrics.values())
        data["cases"].append({"name":name,"passed":passed,"cpu":cpu,"gpu":gpu,
                              "numerics":metrics})
        (out/"summary.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
        print("RESULT",name,"PASS",passed,
              "max_normalized",max(v["normalized_linf"] for v in metrics.values()),
              "CPU_wall",round(cpu["wall_seconds"],3),
              "GPU_wall",round(gpu["wall_seconds"],3),flush=True)
        if not passed:raise SystemExit(2)
    print("ALL_NLOC_PIPELINE_PASS",exe.name,len(data["cases"]),flush=True)

if __name__=="__main__":main()

