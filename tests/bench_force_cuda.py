"""Benchmark -Cpr CPU pair sum versus opt-in CUDA force for selected grids.

Fix all other optional CUDA paths to CPU. Print wall and ADDA internal
Other sc.quantities, compare every CrossSec-X/Y value and confirm CUDA marker.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
KEYLINE=re.compile(r"^\s*([A-Za-z][A-Za-z0-9.-]*)\s*=\s*(.*?)\s*$")
FLOAT=re.compile(r"(?<![A-Za-z])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?(?![A-Za-z])")
def read_cs(path):
    result={}
    for line in path.read_text(encoding="utf-8",errors="replace").splitlines():
        match=KEYLINE.match(line)
        if match:
            vec=[float(x) for x in FLOAT.findall(match.group(2))]
            if vec:result[match.group(1)]=vec
    return result
def run(exe,grid,mode,target,timeout):
    out=target/mode
    if out.exists():raise FileExistsError(out)
    env=os.environ.copy()
    env.update({"ADDA_CUDA_FORCE":mode,"ADDA_CUDA_GREEN_FUSED":"0",
                "ADDA_CUDA_GREEN_POINT":"0","ADDA_CUDA_GREEN_FFT":"0",
                "ADDA_CUDA_ILLUMINATION":"0","ADDA_CUDA_FARFIELD":"0",
                "ADDA_CUDA_CROSSSECTIONS":"0"})
    env["PATH"]=os.pathsep.join([str(exe.parent),str(ROOT/"cuda-backend/kernels"),
        str(ROOT/"cuda-backend/release"),str(ROOT.parent/"if-dda-master/fftw"),
        r"F:\mingw64_11.2\bin",env.get("PATH","")])
    cmd=[str(exe),"-grid",str(grid),"-shape","sphere",
         "-m","1.5","0.1","-eps","4","-iter","bcgs2",
         "-int","poi","-pol","ldr","-scat","dr","-sym","no",
         "-scat_matr","none","-Cpr","-dir",str(out)]
    t=time.perf_counter()
    p=subprocess.run(cmd,cwd=target,env=env,encoding="utf-8",
                     errors="replace",capture_output=True,timeout=timeout)
    wall=time.perf_counter()-t
    (target/(mode+".stdout.txt")).write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"grid={grid} mode={mode} return={p.returncode}: {(p.stdout+p.stderr)[-1500:]}")
    log=(out/"log").read_text(encoding="utf-8",errors="replace")
    marker="Radiation force backend: CUDA direct pair sum."
    if log.count(marker)!=(2 if mode=="1" else 0):
        raise RuntimeError(f"Wrong backend selected: {mode}")
    m=re.search(r"Other sc.quantities:\s*([0-9.]+)",log)
    data={
        "grid":grid,"cuda_enabled":mode=="1",
        "other_scattering_s":float(m.group(1)) if m else None,
        "wall_seconds":wall,
        "cross_sections":{
            pol:read_cs(out/pol) for pol in ("CrossSec-X","CrossSec-Y")
        },
    }
    print("FORCE_BENCH",grid,mode,"wall",round(wall,3),
          "OtherScat",data["other_scattering_s"],flush=True)
    return data
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",type=Path,
                    default=ROOT/"build_farfield_cuda_debug/bin/adda_cuda.exe")
    ap.add_argument("--grid",type=int,nargs="+",default=[8,12,16,24])
    ap.add_argument("--results",type=Path,default=ROOT/"tests/results_force_perf")
    ap.add_argument("--timeout",type=float,default=300)
    opts=ap.parse_args()
    exe=opts.exe.resolve()
    root=opts.results.resolve()/exe.stem
    root.mkdir(parents=True,exist_ok=True)
    report=[]
    for grid in opts.grid:
        folder=root/f"sphere_{grid}"
        folder.mkdir(parents=True,exist_ok=True)
        cpu=run(exe,grid,"0",folder,opts.timeout)
        gpu=run(exe,grid,"1",folder,opts.timeout)
        for pol in cpu["cross_sections"]:
            for name,a in cpu["cross_sections"][pol].items():
                b=gpu["cross_sections"][pol][name]
                if len(a)!=len(b):raise AssertionError("Cross-section vector width")
                scale=max([abs(v) for v in a+b]+[1e-12])
                diff=max(abs(x-y) for x,y in zip(a,b))
                if diff>max(scale*5e-6,1e-10):
                    raise AssertionError(f"Mismatch grid={grid} {pol}/{name}: {diff}")
        report.append({"grid":grid,"cpu":cpu,"gpu":gpu,
                       "speedup_force_stage":cpu["other_scattering_s"]/max(gpu["other_scattering_s"],1e-12)})
        (root/"benchmark.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("SPEEDUP_FORCE_STAGE",grid,round(report[-1]["speedup_force_stage"],3),
              flush=True)
if __name__=="__main__":main()

