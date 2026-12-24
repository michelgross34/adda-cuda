"""Independent NLOC/NLOC_AV fused Green validation against two-step CUDA and NumPy.

Verifies the six-component reduced complex spectrum for 4 DLLs (split+mono,
FP64+FP32), 3 grid/width cases and both interaction models. Spatial Green
itself is independently checked by validate_nloc_spatial_cuda.py.
"""
from pathlib import Path
import ctypes
import importlib.util
import json
import os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DLLS=(
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend_single.dll",
)
DIRS=(
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),
    ROOT/"build_farfield_cuda_debug/bin",
    ROOT/"cuda-backend/kernels",
    ROOT/"cuda-backend/release",
    Path(r"F:\mingw64_11.2\bin"),
)
CASES=(
    (8,8,8,3,3,3,0.10,0.05),
    (12,10,14,4,3,5,0.075,0.22),
    (16,12,10,6,5,4,0.09,0.0),
)

def golden(spatial,nx,ny,nz):
    spec=importlib.util.spec_from_file_location("green_fft_reference",
                ROOT/"tests/validate_green_fft_cuda.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.golden(spatial,nx,ny,nz)

def test(dll,params,avg):
    h=[os.add_dll_directory(str(d)) for d in DIRS if d.is_dir()]
    try:
        lib=ctypes.CDLL(str(dll))
        nreal=lib.adda_cuda_backend_real_bytes
        nreal.restype=ctypes.c_int
        dtype=np.complex64 if nreal()==4 else np.complex128
        nx,ny,nz,bx,by,bz,d,rp=params
        spatial=np.full((nz//2,ny//2,nx,6),np.nan+1j*np.nan,dtype=dtype)
        step=np.full((nx,nz//2+1,ny//2+1,6),np.nan+1j*np.nan,dtype=dtype)
        fused=np.full_like(step,np.nan+1j*np.nan)
        spatial_fn=lib.adda_cuda_green_nloc_spatial
        spatial_fn.argtypes=[ctypes.c_size_t]*6+[ctypes.c_double]*5+[ctypes.c_int,ctypes.c_void_p]
        spatial_fn.restype=ctypes.c_int
        fft_fn=lib.adda_cuda_green_fft_reduced
        fft_fn.argtypes=[ctypes.c_void_p]+[ctypes.c_size_t]*3+[ctypes.c_void_p]
        fft_fn.restype=ctypes.c_int
        fused_fn=lib.adda_cuda_green_nloc_fft_reduced
        fused_fn.argtypes=[ctypes.c_size_t]*6+[ctypes.c_double]*5+[ctypes.c_int,ctypes.c_void_p]
        fused_fn.restype=ctypes.c_int
        err=lib.adda_cuda_matvec_last_error
        err.restype=ctypes.c_char_p
        if spatial_fn(nx,ny,nz,bx,by,bz,d,d,d,d,rp,avg,
                      ctypes.c_void_p(spatial.ctypes.data)):
            raise RuntimeError(f"Spatial: {err()!r}")
        if fft_fn(ctypes.c_void_p(spatial.ctypes.data),nx,ny,nz,
                  ctypes.c_void_p(step.ctypes.data)):
            raise RuntimeError(f"FFT: {err()!r}")
        if fused_fn(nx,ny,nz,bx,by,bz,d,d,d,d,rp,avg,
                    ctypes.c_void_p(fused.ctypes.data)):
            raise RuntimeError(f"Fused: {err()!r}")
        oracle=golden(spatial,nx,ny,nz)
        absolute=float(np.max(np.abs(fused.astype(np.complex128)-
                                    step.astype(np.complex128))))
        norm=float(np.max(np.abs(step)))
        relative=absolute/max(norm,1e-30)
        oracle_abs=float(np.max(np.abs(fused.astype(np.complex128)-oracle)))
        oracle_rel=oracle_abs/max(float(np.max(np.abs(oracle))),1e-30)
        tol=5e-6 if nreal()==4 else 3e-12
        passed=bool(np.all(np.isfinite(fused)) and
                    relative<=tol and oracle_rel<=tol)
        print("FUSED_NLOC",dll.name,"grid",nx,ny,nz,"rp",rp,"avg",avg,
              "realbytes",nreal(),"two_step_error",relative,
              "numpy_error",oracle_rel,"PASS",passed,flush=True)
        return dict(dll=str(dll),grid=[nx,ny,nz],width=rp,
                    average=bool(avg),real_bytes=nreal(),
                    max_abs_vs_two_step=absolute,
                    normalized_linf_vs_two_step=relative,
                    normalized_linf_vs_numpy=oracle_rel,
                    tolerance=tol,passed=passed)
    finally:
        for x in h:x.close()

def main():
    rows=[]
    for dll in DLLS:
        if not dll.is_file():raise FileNotFoundError(dll)
        for args in CASES:
            for avg in (0,1):rows.append(test(dll,args,avg))
    out=ROOT/"tests/results_nloc_fused_spectral"
    out.mkdir(exist_ok=True)
    (out/"fused_vs_two_step_and_numpy.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    if not all(item["passed"] for item in rows):raise SystemExit(2)
    print("ALL_NLOC_FUSED_SPECTRAL_PASS",len(rows),flush=True)

if __name__=="__main__":main()

