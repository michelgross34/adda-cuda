"""Validate the CUDA spatial point-dipole Green tensor against C99 equations.

Tests all 6 complex dyadic entries and zero padding, with anisotropic
lattice pitches and both split/monolithic DLLs in single/double precision.
"""
from __future__ import annotations
import ctypes,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DLLS=[
  ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
  ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
  ROOT/"cuda-backend/release/adda_cuda_backend.dll",
  ROOT/"cuda-backend/release/adda_cuda_backend_single.dll",
]
def reference(nx,ny,nz,bx,by,bz,dsx,dsy,dsz,k):
    values=np.zeros((nz//2,ny//2,nx,6),dtype=np.complex128)
    for z in range(nz//2):
        for y in range(ny//2):
            for x in range(nx):
                dx=x if x<bx else x-nx
                if (bx<=x<=nx-bx) or y>=by or z>=bz or (x==0 and y==0 and z==0):
                    continue
                pos=np.array([dx*dsx,y*dsy,z*dsz],dtype=np.float64)
                rr=np.linalg.norm(pos)
                q=pos/rr
                qq=np.array([q[0]*q[0],q[0]*q[1],q[0]*q[2],
                             q[1]*q[1],q[1]*q[2],q[2]*q[2]])
                kr=k*rr
                kr2=kr*kr
                t=(3-kr2-3j*kr)*qq
                t[[0,3,5]]+=kr2-1+1j*kr
                values[z,y,x]=t*np.exp(1j*kr)/(rr**3)
    return values
def case(dll,nx,ny,nz,bx,by,bz,ds,k):
    paths=[Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),
           ROOT/"build_farfield_cuda_debug/bin",ROOT/"cuda-backend/kernels",
           ROOT/"cuda-backend/release",Path(r"F:\mingw64_11.2\bin")]
    handles=[os.add_dll_directory(str(x)) for x in paths if x.exists()]
    try:
        lib=ctypes.CDLL(str(dll))
        getsize=lib.adda_cuda_backend_real_bytes
        getsize.restype=ctypes.c_int
        nbytes=getsize()
        dtype=np.complex64 if nbytes==4 else np.complex128
        output=np.full((nz//2,ny//2,nx,6),np.nan+1j*np.nan,dtype=dtype)
        f=lib.adda_cuda_green_point_spatial
        f.argtypes=[ctypes.c_size_t]*6+[ctypes.c_double]*4+[ctypes.c_void_p]
        f.restype=ctypes.c_int
        err=lib.adda_cuda_matvec_last_error
        err.restype=ctypes.c_char_p
        status=f(nx,ny,nz,bx,by,bz,*ds,k,ctypes.c_void_p(output.ctypes.data))
        if status:raise RuntimeError(f"{dll.name} returned {status}: {err()}")
        gold=reference(nx,ny,nz,bx,by,bz,*ds,k)
        delta=np.abs(output.astype(np.complex128)-gold)
        max_abs=float(delta.max())
        scale=float(np.abs(gold).max())
        normalized=max_abs/max(scale,1e-40)
        tolerance=3e-6 if nbytes==4 else 2e-13
        passed=bool(np.isfinite(output).all() and normalized<tolerance)
        print("CASE",dll.name,nx,ny,nz,"real_bytes",nbytes,
              "max_abs",max_abs,"rel_Linf",normalized,"PASS",passed,flush=True)
        return {"dll":str(dll),"grid":[nx,ny,nz],"box":[bx,by,bz],
                "real_bytes":nbytes,"max_abs":max_abs,
                "normalized_linf":normalized,"threshold":tolerance,"passed":passed}
    finally:
        for h in handles:h.close()
results=[]
for dll in DLLS:
    for dims in [
        (8,8,8,3,3,3,(0.1,0.1,0.1),1.7),
        (12,10,14,4,3,5,(0.11,0.08,0.135),2.3),
        (16,12,10,6,5,4,(0.07,0.08,0.16),3.2),
    ]:
        results.append(case(dll,*dims))
out=ROOT/"tests/results_green_spectral"
out.mkdir(exist_ok=True)
(out/"cuda_green_spatial_vs_numpy.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
assert all(r["passed"] for r in results)
print("ALL_GREEN_SPATIAL_PASS",len(results))

