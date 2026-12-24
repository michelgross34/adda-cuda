"""Independent 6-component Green-tensor FFT test against NumPy's FFT.

C99 binary layout is tested directly using ctypes without ADDA's solver.
The GPU accepts the original reduced spatial tensor before CPU FFT,
reconstructs y/z parity, uses cuFFT, extracts and scales the 6 spectral
components. Double/single and both split/monolithic implementations tested.
"""
from __future__ import annotations
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DLLS=[
  ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
  ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
  ROOT/"cuda-backend/release/adda_cuda_backend.dll",
  ROOT/"cuda-backend/release/adda_cuda_backend_single.dll",
]
def golden(spatial,nx,ny,nz):
    result=np.empty((nx,nz//2+1,ny//2+1,6),dtype=np.complex128)
    for component in range(6):
        full=np.zeros((nz,ny,nx),dtype=np.complex128)
        for z in range(nz):
            zz=nz-z if z>nz//2 else z
            if zz>=nz//2:continue
            sz=(-1 if (z>nz//2 and component in (2,4)) else 1)
            for y in range(ny):
                yy=ny-y if y>ny//2 else y
                if yy>=ny//2:continue
                sy=(-1 if (y>ny//2 and component in (1,4)) else 1)
                full[z,y,:]=sz*sy*spatial[zz,yy,:,component]
        spectral=np.fft.fftn(full,axes=(0,1,2))
        result[:,:,:,component]=-(spectral[:nz//2+1,:ny//2+1,:].transpose(2,0,1))/(nx*ny*nz)
    return result
def run(dll,nx,ny,nz,seed=77):
    env=[Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),ROOT/"build_farfield_cuda_debug/bin",ROOT/"cuda-backend/kernels",
         ROOT/"cuda-backend/release",Path(r"F:\mingw64_11.2\bin")]
    cookies=[os.add_dll_directory(str(x)) for x in env if x.exists()]
    try:
        lib=ctypes.CDLL(str(dll))
        getsize=lib.adda_cuda_backend_real_bytes
        getsize.argtypes=[]
        getsize.restype=ctypes.c_int
        realbytes=getsize()
        dtype=np.complex64 if realbytes==4 else np.complex128
        assert realbytes in (4,8)
        func=lib.adda_cuda_green_fft_reduced
        func.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,
                       ctypes.c_size_t,ctypes.c_void_p]
        func.restype=ctypes.c_int
        error=lib.adda_cuda_matvec_last_error
        error.restype=ctypes.c_char_p
        rng=np.random.default_rng(seed)
        spatial=np.ascontiguousarray(
             rng.normal(size=(nz//2,ny//2,nx,6))+
             1j*rng.normal(size=(nz//2,ny//2,nx,6)),dtype=dtype)
        output=np.full((nx,nz//2+1,ny//2+1,6),np.nan+1j*np.nan,dtype=dtype)
        code=func(ctypes.c_void_p(spatial.ctypes.data),nx,ny,nz,
                  ctypes.c_void_p(output.ctypes.data))
        if code:raise RuntimeError(f"{dll} CUDA green FFT error {code}: {error()!r}")
        expected=golden(spatial,nx,ny,nz)
        absolute=float(np.max(np.abs(output.astype(np.complex128)-expected)))
        scale=float(np.max(np.abs(expected)))
        relative=absolute/max(scale,1e-30)
        tol=2e-5 if realbytes==4 else 2e-12
        ok=np.all(np.isfinite(output)) and relative<=tol
        print("CASE",dll.name,"grid",nx,ny,nz,"precision",realbytes,
              "max_abs",absolute,"rel_Linf",relative,"PASS",ok,flush=True)
        return dict(dll=str(dll),nx=nx,ny=ny,nz=nz,precision_bytes=realbytes,
                    max_abs=absolute,rel_linf=relative,threshold=tol,pass_status=bool(ok))
    finally:
        for c in cookies:c.close()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--quick",action="store_true")
    args=ap.parse_args()
    data=[]
    for dll in DLLS:
        assert dll.is_file(),dll
        for nx,ny,nz in ([(8,8,8)] if args.quick else [(8,8,8),(12,10,14),(16,12,10)]):
            data.append(run(dll,nx,ny,nz))
    out=ROOT/"tests/results_green_spectral"
    out.mkdir(exist_ok=True)
    (out/"cuda_green_vs_numpy.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    assert all(x["pass_status"] for x in data),"Green CUDA Fourier spectrum differs from NumPy"
    print("ALL PASS",len(data),"comparisons",flush=True)
if __name__=="__main__":main()

