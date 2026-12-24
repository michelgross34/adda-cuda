"""Independent pairwise radiation-force kernel validation against NumPy complex math.

Exercises both CUDA backend organizations, float/double packed complex ABI,
non-axis-aligned coordinates/directions, omitted Frp output, n=1, and signs
of complex products. All reference sums use FP64.
"""
from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DLLS=(
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend_single.dll",
)
LIBDIRS=(
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),
    ROOT/"build_farfield_cuda_debug/bin",
    ROOT/"cuda-backend/kernels",
    ROOT/"cuda-backend/release",
    Path(r"F:\mingw64_11.2\bin"),
)
def cpu_forces(p,einc,xyz,wave,prop):
    n=p.shape[0]
    incident=np.zeros((n,3),dtype=np.float64)
    scattering=np.zeros((n,3),dtype=np.float64)
    for j in range(n):
        incident[j]=0.5*wave*np.imag(np.sum(p[j]*np.conj(einc[j])))*prop
        pj_conj=np.conj(p[j])
        for k in range(n):
            if j==k:continue
            d=xyz[j]-xyz[k]
            r=np.linalg.norm(d)
            nr=d/r
            pr_j=np.sum(pj_conj*nr)
            pr_k=np.sum(p[k]*nr)
            inp=np.sum(p[k]*pj_conj)
            temp=-pr_j*pr_k
            c1=(5*temp+inp)*nr+pr_j*p[k]+pr_k*pj_conj
            c2=(temp+inp)*nr
            a=np.exp(1j*wave*r)
            ab1=(3/r**4-3j*wave/r**3-wave**2/r**2)*a
            ab2=(-wave**2/r**2+1j*wave**3/r)*a
            scattering[j]+=np.real(c1*ab1+c2*ab2)*0.5
    return incident,scattering
def test(dll,ndip,with_per_voxel):
    handles=[os.add_dll_directory(str(p)) for p in LIBDIRS if p.is_dir()]
    try:
        lib=ctypes.CDLL(str(dll))
        lib.adda_cuda_backend_real_bytes.restype=ctypes.c_int
        bytes_real=lib.adda_cuda_backend_real_bytes()
        dtype=np.complex64 if bytes_real==4 else np.complex128
        rng=np.random.default_rng(20261115+ndip)
        p=np.ascontiguousarray(
            (rng.normal(size=(ndip,3))+1j*rng.normal(size=(ndip,3)))*0.12,
            dtype=dtype)
        einc=np.ascontiguousarray(
            (rng.normal(size=(ndip,3))+1j*rng.normal(size=(ndip,3)))*0.2,
            dtype=dtype)
        xyz=np.ascontiguousarray(
            rng.normal(size=(ndip,3))*0.5+np.arange(ndip)[:,None]*0.01,
            dtype=np.float64)
        wave=1.7
        prop=np.array([0.4,0.7,-0.55],dtype=np.float64)
        prop/=np.linalg.norm(prop)
        force=np.full((ndip,3),np.nan,dtype=np.float64) if with_per_voxel else None
        finc=np.full(3,np.nan,dtype=np.float64)
        fsca=np.full(3,np.nan,dtype=np.float64)
        fn=lib.adda_cuda_radiation_force
        fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                     ctypes.c_size_t,ctypes.c_double,ctypes.c_void_p,
                     ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        fn.restype=ctypes.c_int
        lib.adda_cuda_matvec_last_error.restype=ctypes.c_char_p
        result=fn(ctypes.c_void_p(p.ctypes.data),
                  ctypes.c_void_p(einc.ctypes.data),
                  ctypes.c_void_p(xyz.ctypes.data),
                  ndip,wave,ctypes.c_void_p(prop.ctypes.data),
                  ctypes.c_void_p(force.ctypes.data) if force is not None else None,
                  ctypes.c_void_p(finc.ctypes.data),
                  ctypes.c_void_p(fsca.ctypes.data))
        if result:raise RuntimeError(f"{dll.name} ndip={ndip} status={result}: {lib.adda_cuda_matvec_last_error()!r}")
        p128=p.astype(np.complex128)
        einc128=einc.astype(np.complex128)
        refi,refs=cpu_forces(p128,einc128,xyz,wave,prop)
        expectedi=np.sum(refi,axis=0)
        expecteds=np.sum(refs,axis=0)
        fields={"Finc_total":(expectedi,finc),"Fsca_total":(expecteds,fsca)}
        if force is not None:
            fields["Frp"]=(refi+refs,force)
        errors={}
        passed=True
        for name,(want,got) in fields.items():
            if not np.isfinite(got).all():passed=False
            absdiff=float(np.max(np.abs(want-got)))
            scale=float(np.max(np.abs(want)))
            rel=absdiff/max(scale,1e-20)
            errors[name]={"max_abs":absdiff,"max_rel":rel}
            if rel>1e-9 and absdiff>1e-9:
                passed=False
        print("FORCE",dll.name,"ndip",ndip,"per_voxel",with_per_voxel,
              "precision",bytes_real,"errors",errors,"PASS",passed,flush=True)
        return {"dll":str(dll),"ndip":ndip,"per_voxel":with_per_voxel,
                "precision_bytes":bytes_real,"errors":errors,"passed":bool(passed)}
    finally:
        for h in handles:
            h.close()
def main():
    results=[]
    for dll in DLLS:
        if not dll.is_file():raise FileNotFoundError(dll)
        for ndip,with_per_voxel in ((1,True),(17,True),(70,False),(70,True)):
            results.append(test(dll,ndip,with_per_voxel))
    dest=ROOT/"tests/results_force_direct"
    dest.mkdir(exist_ok=True)
    (dest/"force_vs_numpy.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    assert all(r["passed"] for r in results)
    print("ALL CUDA RADIATION FORCE DIRECT PASS",len(results),flush=True)
if __name__=="__main__":main()

