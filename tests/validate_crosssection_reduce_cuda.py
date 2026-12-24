"""Independent GPU cross-section reduction check against NumPy FP64 arithmetic."""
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
def test(dll, count, mode):
    handles=[os.add_dll_directory(str(p)) for p in LIBDIRS if p.exists()]
    try:
        lib=ctypes.CDLL(str(dll))
        lib.adda_cuda_backend_real_bytes.restype=ctypes.c_int
        nbytes=lib.adda_cuda_backend_real_bytes()
        dtype=np.complex64 if nbytes==4 else np.complex128
        rng=np.random.default_rng(seed=778+count+mode)
        pvec=np.ascontiguousarray((rng.standard_normal((count,3))+
                                    1j*rng.standard_normal((count,3)))*0.7,dtype=dtype)
        einc=np.ascontiguousarray((rng.standard_normal((count,3))+
                                    1j*rng.standard_normal((count,3)))*0.3,dtype=dtype)
        mat=np.ascontiguousarray(rng.integers(0,4,count,dtype=np.uint8))
        coeff=np.ascontiguousarray(rng.standard_normal((4,3)),dtype=np.float64)
        output=ctypes.c_double()
        lib.adda_cuda_cross_sections_reduce.argtypes=[
            ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
            ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,
            ctypes.c_int,ctypes.POINTER(ctypes.c_double)]
        lib.adda_cuda_cross_sections_reduce.restype=ctypes.c_int
        lib.adda_cuda_matvec_last_error.restype=ctypes.c_char_p
        result=lib.adda_cuda_cross_sections_reduce(
            ctypes.c_void_p(pvec.ctypes.data),
            ctypes.c_void_p(einc.ctypes.data) if mode!=0 else None,
            ctypes.c_void_p(mat.ctypes.data) if mode==0 else None,
            count,
            ctypes.c_void_p(coeff.ctypes.data) if mode==0 else None,
            coeff.shape[0] if mode==0 else 0,
            mode,ctypes.byref(output))
        if result!=0:raise RuntimeError(f"{dll.name} ({mode}) GPU error: {lib.adda_cuda_matvec_last_error()!r}")
        a=pvec.astype(np.complex128)
        b=einc.astype(np.complex128)
        if mode==0:
            terms=(coeff[mat]*np.abs(a)**2)
        elif mode==1:
            terms=np.imag(a*np.conj(b))
        else:
            terms=np.imag(a*b)
        reference=float(np.sum(terms,dtype=np.float64))
        abs_err=abs(output.value-reference)
        scaled=abs_err/max(float(np.sum(np.abs(terms))),1e-20)
        passed=np.isfinite(output.value) and scaled<1e-11
        print("RESULT",dll.name,"ndip",count,"mode",mode,
              "CPU",reference,"GPU",output.value,"normalized_error",scaled,
              "PASS",passed,flush=True)
        return {"dll":str(dll),"ndip":count,"mode":mode,"CPU":reference,
                "GPU":output.value,"normalized_error":scaled,"passed":bool(passed)}
    finally:
        for h in handles:h.close()
all_results=[]
for dll in DLLS:
    assert dll.is_file(),dll
    for ndip in (257,1025,9001):
        for mode in (0,1,2):
            all_results.append(test(dll,ndip,mode))
output=ROOT/"tests/results_crosssection_cuda"
output.mkdir(exist_ok=True)
(output/"reduction_vs_numpy.json").write_text(json.dumps(all_results,indent=2))
assert all(r["passed"] for r in all_results)
print("ALL_CUDA_CROSSSECTION_REDUCTIONS_PASS",len(all_results),flush=True)

