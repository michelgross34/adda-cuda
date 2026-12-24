"""Compare CPU, separate CUDA, and resident fused CUDA Green initialization."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
CROSS=re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*([-+0-9.eE]+)\s*$",re.M)
def run(exe, grid, mode, path, timeout):
    result=path/mode
    if result.exists():
        raise FileExistsError(result)
    env=os.environ.copy()
    env["ADDA_CUDA_GREEN_FUSED"]="1" if mode=="fused" else "0"
    env["ADDA_CUDA_GREEN_POINT"]="1" if mode=="separate" else "0"
    env["ADDA_CUDA_GREEN_FFT"]="1" if mode=="separate" else "0"
    env["ADDA_CUDA_FARFIELD"]="0"
    env["ADDA_CUDA_CROSSSECTIONS"]="0"
    env["ADDA_CUDA_ILLUMINATION"]="0"
    env["PATH"]=os.pathsep.join([
        str(exe.parent),str(ROOT/"cuda-backend/kernels"),
        str(ROOT/"cuda-backend/release"),
        str(ROOT.parent/"if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",env.get("PATH","")])
    cmd=[str(exe),"-grid",str(grid),"-shape","sphere","-m","1.5","0.1",
         "-eps","4","-iter","bcgs2","-pol","rrc","-sym","no",
         "-ntheta","36","-scat_matr","both","-Csca",
         "-alldir_inp",str(ROOT/"tests/2exec/adp.dat"),
         "-dir",str(result)]
    t=time.perf_counter()
    proc=subprocess.run(cmd,cwd=path,env=env,encoding="utf-8",errors="replace",
                        capture_output=True,timeout=timeout)
    elapsed=time.perf_counter()-t
    (path/(mode+".stdout.txt")).write_text(proc.stdout+"\n"+proc.stderr,encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"{grid} {mode} exit {proc.returncode}:\n"+proc.stdout[-2000:]+proc.stderr[-1000:])
    log=(result/"log").read_text(encoding="utf-8",errors="replace")
    m=re.search(r"init Dmatrix:\s*([0-9.]+)",log)
    if m is None:raise ValueError("No init Dmatrix timing")
    expected=("Green backend: CUDA fused" if mode=="fused" else
              "Spatial Green backend: CUDA" if mode=="separate" else None)
    if expected and expected not in log:
        raise RuntimeError(f"Expected path not taken: {grid} {mode}")
    if mode=="cpu" and "Green backend: CUDA fused" in log:
        raise RuntimeError("CPU path incorrectly used fused CUDA")
    if mode=="fused" and ("Spatial Green backend: CUDA" in log or
                           "Initial Green FFT backend: CUDA" in log):
        raise RuntimeError("Fused accidentally used old CUDA path")
    cross={}
    for pol in ("CrossSec-X","CrossSec-Y"):
        cf=result/pol
        if cf.exists():cross[pol]=dict((k,float(v)) for k,v in
                                       CROSS.findall(cf.read_text(encoding="utf-8",errors="replace")))
    return {
        "grid":grid,"mode":mode,"init_dmatrix_s":float(m.group(1)),
        "wall_s":elapsed,"output_dir":str(result),"command":cmd,
        "cross_sections":cross,
    }
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",type=Path,
                    default=ROOT/"build_farfield_cuda_debug/bin/adda_cuda.exe")
    ap.add_argument("--grid",type=int,choices=(48,64,96),nargs="+",default=[48,64])
    ap.add_argument("--timeout",type=float,default=240)
    ap.add_argument("--results",type=Path,default=ROOT/"tests/results_green_fused_performance")
    args=ap.parse_args()
    exe=args.exe.resolve()
    target=args.results.resolve()/exe.stem
    target.mkdir(parents=True,exist_ok=True)
    rows=[]
    for grid in args.grid:
        here=target/f"sphere_{grid}"
        here.mkdir(parents=True,exist_ok=True)
        for mode in ("cpu","separate","fused"):
            print("BENCH",grid,mode,flush=True)
            row=run(exe,grid,mode,here,args.timeout)
            rows.append(row)
            (target/"measurements.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
            print("RESULT",grid,mode,"Green init",row["init_dmatrix_s"],"s",
                  "wall",round(row["wall_s"],3),"s",flush=True)
        ref=rows[-3]["cross_sections"]
        for row in rows[-2:]:
            for pol in ref:
                for key,val in ref[pol].items():
                    other=row["cross_sections"][pol][key]
                    rel=abs(other-val)/max(abs(val),abs(other),1e-10)
                    if rel>5e-6:
                        raise AssertionError(f"Green benchmark observable mismatch {grid} {row['mode']} {pol}/{key}: {rel}")
        print("CROSS_SECTIONS_MATCH",grid,flush=True)
    with (target/"measurements.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(("grid","mode","init_dmatrix_s","wall_s"))
        for row in rows:
            writer.writerow([row[k] for k in ("grid","mode","init_dmatrix_s","wall_s")])
if __name__=="__main__":
    main()

