"""One-case larger GPU-vs-CPU farfield benchmark with existing executable."""
from pathlib import Path
import sys,os,time,subprocess,json,re,math
ROOT=Path(__file__).resolve().parents[1]
exe=ROOT/"build_farfield_cuda_debug/bin/adda_cuda.exe"
out=ROOT/"tests/results_green_perf48"
out.mkdir(parents=True,exist_ok=True)
angles=ROOT/"tests/2exec/adp.dat"
base=["-grid","48","-shape","sphere","-m","1.5","0.1",
      "-eps","4","-iter","bcgs2","-pol","rrc","-sym","no",
      "-ntheta","180","-scat_matr","both","-Csca",
      "-alldir_inp",str(angles)]
env=os.environ.copy()
env["PATH"]=os.pathsep.join([
    str(exe.parent),str(ROOT/"cuda-backend/kernels"),
    str(ROOT.parent/"if-dda-master/fftw"),
    r"F:\mingw64_11.2\bin",env.get("PATH","")])
summary={}
for mode in ("0","1"):
    folder=out/mode
    env["ADDA_CUDA_FARFIELD"]="0"
    env["ADDA_CUDA_ILLUMINATION"]="0"
    env["ADDA_CUDA_GREEN_POINT"]=mode
    env["ADDA_CUDA_GREEN_FFT"]=mode
    command=[str(exe),*base,"-dir",str(folder)]
    start=time.perf_counter()
    try:p=subprocess.run(command,cwd=out,env=env,capture_output=True,
                         encoding="utf-8",errors="replace",timeout=240)
    except subprocess.TimeoutExpired as e:
        print("TIMEOUT",mode,flush=True);raise
    wall=time.perf_counter()-start
    (out/f"mode_{mode}.log").write_text(p.stdout+"\n"+p.stderr,encoding="utf-8")
    log=(folder/"log").read_text(encoding="utf-8",errors="replace") if (folder/"log").exists() else ""
    def get(regex):
        a=re.findall(regex,log)
        return float(a[-1]) if a else None
    values={"wall_seconds":wall,"internal_wall":get(r"Total wall time:\s+([0-9.]+)"),
            "green_initial_seconds":get(r"init Dmatrix:\s+([0-9.]+)"),"scattered_field_seconds":get(r"Scattered fields:\s+([0-9.]+)"),
            "one_alldir_seconds":get(r"one alldir:\s+([0-9.]+)"),
            "solver_seconds":get(r"Internal fields:\s+([0-9.]+)"),
            "status":p.returncode,"folder":str(folder)}
    summary[mode]=values
    (out/"times.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("MODE",mode,"RESULT",values,flush=True)
    if p.returncode!=0:raise SystemExit(p.returncode)
print("SPEEDUP_POSTPROC",
      summary["0"]["scattered_field_seconds"]/max(summary["1"]["scattered_field_seconds"],1e-9),
      flush=True)

