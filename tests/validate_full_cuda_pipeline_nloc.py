"""One combined ADDA NLOC end-to-end test with all CUDA ports enabled together.

Isolates the physical solver/geometry by comparing the same executable with
all optional GPU stages disabled and enabled. Validates complex farfield,
Mueller, Csca/Cabs/Cext, Cpr/Qpr, and every force voxel.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
FLAGS=[
    "-grid","12","-shape","sphere","-m","1.5","0.1","-eps","4",
    "-iter","bcgs2","-int","nloc","0.1","-pol","ldr","-scat","dr","-sym","no",
    "-scat_matr","both","-ntheta","31",
    "-scat_grid_inp",str(ROOT/"tests/2exec/sp.dat"),"-store_scat_grid",
    "-alldir_inp",str(ROOT/"tests/2exec/adp.dat"),
    "-Csca","-Cpr","-store_force"
]
FEATURES=(
    "ADDA_CUDA_GREEN_NLOC_FUSED",
    "ADDA_CUDA_ILLUMINATION",
    "ADDA_CUDA_FARFIELD",
    "ADDA_CUDA_CROSSSECTIONS",
    "ADDA_CUDA_FORCE",
)
def get_module(fname, name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"tests"/fname)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--exe",required=True,type=Path)
    ap.add_argument("--results",type=Path,
                    default=ROOT/"tests/results_force_combined_cuda")
    ap.add_argument("--timeout",type=float,default=240)
    args=ap.parse_args()
    exe=args.exe.resolve()
    dest=args.results.resolve()/exe.stem
    dest.mkdir(parents=True,exist_ok=True)
    single="single" in exe.name or exe.stem=="adda_low_mem"
    force_utils=get_module("validate_force_cuda.py","force_utils")
    scatter_utils=get_module("validate_farfield_cuda.py","scatter_utils")
    results={}
    for mode in ("0","1"):
        folder=dest/mode
        if folder.exists():raise FileExistsError(folder)
        env=os.environ.copy()
        env.update({feature:mode for feature in FEATURES})
        env["ADDA_CUDA_GREEN_POINT"]="0"
        env["ADDA_CUDA_GREEN_FFT"]="0"
        env["ADDA_CUDA_GREEN_NLOC"]="0"
        env["ADDA_CUDA_GREEN_FUSED"]="0"
        env["ADDA_CUDA_ILLUMINATION_GAUSSIAN"]="0"
        env["ADDA_CUDA_ILLUMINATION_DIPOLE"]="0"
        env["PATH"]=os.pathsep.join([str(exe.parent),str(ROOT/"cuda-backend/kernels"),
            str(ROOT/"cuda-backend/release"),
            str(ROOT.parent/"if-dda-master/fftw"),r"F:\mingw64_11.2\bin",
            env.get("PATH","")])
        cmd=[str(exe),*FLAGS,"-dir",str(folder)]
        t=time.perf_counter()
        p=subprocess.run(cmd,cwd=dest,env=env,capture_output=True,
                         encoding="utf-8",errors="replace",timeout=args.timeout)
        elapsed=time.perf_counter()-t
        (dest/(mode+".stdout.txt")).write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
        if p.returncode:raise RuntimeError(f"{exe.name} mode {mode} exit {p.returncode}:\n{(p.stdout+p.stderr)[-3000:]}")
        log=(folder/"log").read_text(encoding="utf-8",errors="replace")
        markers=(
            "Green backend: CUDA fused nonlocal (nloc).",
            "Incident field backend: CUDA",
            "Far-field backend: CUDA",
            "Cross-section backend: CUDA reduction (mode 0).",
            "Radiation force backend: CUDA direct pair sum.",
        )
        for marker in markers:
            if (marker in log)!=(mode=="1"):
                raise AssertionError(f"{exe.name} mode {mode} marker {marker} mismatch")
        results[mode]={"wall_s":elapsed,"command":cmd}
        print("COMBINED",exe.name,"mode",mode,"wall",elapsed,flush=True)
    cpu=dest/"0"; gpu=dest/"1"
    metrics={}
    for pol in ("X","Y"):
        a=force_utils.parse_cross(cpu/("CrossSec-"+pol))
        b=force_utils.parse_cross(gpu/("CrossSec-"+pol))
        assert a.keys()==b.keys()
        for key in a:
            vals=force_utils.compare_vectors([a[key]],[b[key]],single,"CrossSec")
            metrics[f"CrossSec-{pol}/{key}"]=vals
        vals=force_utils.compare_vectors(
            force_utils.parse_force(cpu/("RadForce-"+pol)),
            force_utils.parse_force(gpu/("RadForce-"+pol)),single,"RadForce")
        metrics["RadForce-"+pol]=vals
    for file in ("ampl","mueller","ampl_scatgrid","mueller_scatgrid"):
        a=cpu/file;b=gpu/file
        if a.is_file() and b.is_file():
            metrics[file]=scatter_utils.compare_file(a,b,single)
    failures=[]
    for file,value in metrics.items():
        if isinstance(value,list):
            for entry in value:
                if not entry["passed"]:failures.append((file,entry))
        elif not value["pass"]:failures.append((file,value))
    (dest/"summary.json").write_text(json.dumps({
        "exe":str(exe),"single":single,"routes":results,
        "metrics":metrics,"failures":failures},indent=2),encoding="utf-8")
    if failures:raise AssertionError(f"{len(failures)} failures: {failures[:3]}")
    print("COMBINED_ALL_CUDA_PORTS_PASS",exe.name,len(metrics),flush=True)
if __name__=="__main__":main()

