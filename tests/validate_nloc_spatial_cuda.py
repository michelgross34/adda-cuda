"""Independent test of -int nloc / -int nloc_av CUDA spatial Green dyadic.

Compares all six C99-compatible complex components against the equations of
InterTerm_nloc_both in src/interaction.c. Covers x<=1 and x>1 gamma branches,
nonlocal width Rp=0, cube averaging, zero padding, FP32/FP64 and split/mono.
"""
from pathlib import Path
import ctypes
import json
import math
import os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DLLS=(
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend_single.dll",
)
DLL_DIRS=(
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

def gamma_scaled(s,x,ex):
    ap=s
    step=sm=1.0/s
    for _ in range(128):
        ap+=1.0
        step*=x/ap
        sm+=step
        if abs(step)<=abs(sm)*np.finfo(float).eps:break
    else:
        raise ArithmeticError("gamma_scaled did not converge")
    return sm*ex

def avg_cube(pos,d,rp):
    val=abs(pos)
    y=val/(math.sqrt(2.0)*rp)
    z=d/(2*math.sqrt(2.0)*rp)
    if val<1.0:
        diff=math.erf(y+z)-math.erf(y-z)
    else:
        diff=math.erfc(y-z)-math.erfc(y+z)
    return diff/d

def ref_green(nx,ny,nz,bx,by,bz,d,rp,averaged):
    out=np.zeros((nz//2,ny//2,nx,6),dtype=np.complex128)
    for z in range(nz//2):
        for y in range(ny//2):
            for x in range(nx):
                if (bx<=x<=nx-bx) or y>=by or z>=bz or (x==0 and y==0 and z==0):
                    continue
                rx=(x if x<bx else x-nx)*d
                ry=y*d
                rz=z*d
                r=math.sqrt(rx*rx+ry*ry+rz*rz)
                invr=1/r
                ux,uy,uz=rx*invr,ry*invr,rz*invr
                q=(ux*ux,ux*uy,ux*uz,uy*uy,uy*uz,uz*uz)
                invr3=invr**3
                if rp==0:
                    t1=invr3
                    t2=0.0
                    if averaged:
                        rn=r/d
                        if rn<=math.sqrt(3)/2:
                            wt=1.0
                            for component in (ux,uy,uz):
                                side=rn*abs(component)
                                if side>0.5:
                                    wt=0.0
                                    break
                                if side==0.5:
                                    wt*=0.5
                            t2=4*math.pi/3*wt
                else:
                    invRp3=1/(rp**3)
                    sx=math.sqrt(0.5)*r/rp
                    xx=sx*sx
                    expMx=math.exp(-xx)
                    if xx>1:
                        lower=0.75*math.sqrt(math.pi)*math.erf(sx)-sx*(1.5+xx)*expMx
                        t1=(4/(3*math.sqrt(math.pi)))*lower*invr3
                    else:
                        t1=math.sqrt(2/(9*math.pi))*xx*gamma_scaled(2.5,xx,expMx)*invRp3
                    if averaged:
                        t2=math.pi/6*avg_cube(rx,d,rp)*avg_cube(ry,d,rp)*avg_cube(rz,d,rp)
                    else:
                        t2=expMx*invRp3*math.sqrt(2/(9*math.pi))
                for component in range(6):
                    out[z,y,x,component]=3*t1*q[component] - (t1+t2 if component in (0,3,5) else 0)
    return out

def check(dll,args,avg):
    handles=[os.add_dll_directory(str(d)) for d in DLL_DIRS if d.is_dir()]
    try:
        lib=ctypes.CDLL(str(dll))
        nreal=lib.adda_cuda_backend_real_bytes
        nreal.restype=ctypes.c_int
        count=nreal()
        if count not in (4,8):raise RuntimeError(f"Backend real width: {count}")
        dtype=np.complex64 if count==4 else np.complex128
        nx,ny,nz,bx,by,bz,d,rp=args
        out=np.full((nz//2,ny//2,nx,6),np.nan+1j*np.nan,dtype=dtype)
        fn=lib.adda_cuda_green_nloc_spatial
        fn.argtypes=[ctypes.c_size_t]*6+[ctypes.c_double]*5+[ctypes.c_int,ctypes.c_void_p]
        fn.restype=ctypes.c_int
        err=lib.adda_cuda_matvec_last_error
        err.restype=ctypes.c_char_p
        status=fn(nx,ny,nz,bx,by,bz,d,d,d,d,rp,avg,ctypes.c_void_p(out.ctypes.data))
        if status:
            raise RuntimeError(f"CUDA NLOC error {status}: {err()!r}")
        ref=ref_green(nx,ny,nz,bx,by,bz,d,rp,avg)
        delta=np.abs(out.astype(np.complex128)-ref)
        abs_max=float(np.max(delta))
        ref_max=float(np.max(np.abs(ref)))
        rel_max=abs_max/max(ref_max,1e-30)
        threshold=5e-6 if count==4 else 3e-12
        passed=bool(np.all(np.isfinite(out)) and rel_max<=threshold)
        row={
            "dll":str(dll),"precision_bytes":count,
            "grid":[nx,ny,nz],"box":[bx,by,bz],
            "voxel_spacing_um":d,"Rp_um":rp,"averaged":bool(avg),
            "absolute_linf":abs_max,"relative_linf":rel_max,
            "threshold":threshold,"passed":passed
        }
        print("NLOC",dll.name,row["grid"],"rp",rp,"avg",avg,
              "realbytes",count,"relative",rel_max,"PASS",passed,flush=True)
        return row
    finally:
        for h in handles:h.close()

def main():
    rows=[]
    for dll in DLLS:
        if not dll.is_file():raise FileNotFoundError(dll)
        for args in CASES:
            for avg in (0,1):
                rows.append(check(dll,args,avg))
    folder=ROOT/"tests/results_nloc_spatial_cuda"
    folder.mkdir(exist_ok=True)
    (folder/"comparison_vs_numpy.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    if not all(item["passed"] for item in rows):raise SystemExit(2)
    print("ALL_NLOC_SPATIAL_PASS",len(rows),flush=True)

if __name__=="__main__":
    main()

