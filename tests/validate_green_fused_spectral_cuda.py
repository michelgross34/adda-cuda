"""Independent verification of the fused CUDA point-dipole Green initialization.

Compare old two-step GPU spatial -> CPU -> GPU FFT with new all-device
spatial -> cuFFT path for 4 DLLs, 3 nontrivial grids, both precisions.
The comparison includes ALL six reduced complex spectrum components.
"""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DLLS = [
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
    ROOT/"build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend.dll",
    ROOT/"cuda-backend/release/adda_cuda_backend_single.dll",
]
LIBDIRS = [
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),
    ROOT/"build_farfield_cuda_debug/bin",
    ROOT/"cuda-backend/kernels",
    ROOT/"cuda-backend/release",
    Path(r"F:\mingw64_11.2\bin"),
]
CASES = [
    (8, 8, 8, 3, 3, 3, 0.08, 0.08, 0.08, 1.8),
    (12, 10, 14, 4, 3, 5, 0.07, 0.12, 0.09, 2.1),
    (16, 12, 10, 6, 5, 4, 0.11, 0.06, 0.15, 3.2),
]
def run(libfile: Path, dims):
    handles = [os.add_dll_directory(str(p)) for p in LIBDIRS if p.is_dir()]
    try:
        lib = ctypes.CDLL(str(libfile))
        lib.adda_cuda_backend_real_bytes.restype = ctypes.c_int
        bytes_per_real = lib.adda_cuda_backend_real_bytes()
        dtype = np.complex64 if bytes_per_real == 4 else np.complex128
        assert bytes_per_real in (4, 8), bytes_per_real
        nx, ny, nz, bx, by, bz, dx, dy, dz, wave = dims
        spatial = np.full((nz//2, ny//2, nx, 6),
                          np.nan+1j*np.nan,dtype=dtype)
        seq = np.full((nx, nz//2+1, ny//2+1, 6),
                      np.nan+1j*np.nan,dtype=dtype)
        fused = np.full_like(seq,np.nan+1j*np.nan)
        fsp = lib.adda_cuda_green_point_spatial
        fsp.argtypes = [ctypes.c_size_t]*6+[ctypes.c_double]*4+[ctypes.c_void_p]
        fsp.restype = ctypes.c_int
        fft = lib.adda_cuda_green_fft_reduced
        fft.argtypes = [ctypes.c_void_p]+[ctypes.c_size_t]*3+[ctypes.c_void_p]
        fft.restype = ctypes.c_int
        ff = lib.adda_cuda_green_point_fft_reduced
        ff.argtypes = [ctypes.c_size_t]*6+[ctypes.c_double]*4+[ctypes.c_void_p]
        ff.restype = ctypes.c_int
        err = lib.adda_cuda_matvec_last_error
        err.restype = ctypes.c_char_p
        if fsp(nx,ny,nz,bx,by,bz,dx,dy,dz,wave,
               ctypes.c_void_p(spatial.ctypes.data)):
            raise RuntimeError(f"Spatial failed {err()}")
        if fft(ctypes.c_void_p(spatial.ctypes.data),nx,ny,nz,
               ctypes.c_void_p(seq.ctypes.data)):
            raise RuntimeError(f"FFT failed {err()}")
        if ff(nx,ny,nz,bx,by,bz,dx,dy,dz,wave,
              ctypes.c_void_p(fused.ctypes.data)):
            raise RuntimeError(f"Fused failed {err()}")
        if not np.isfinite(seq).all() or not np.isfinite(fused).all():
            raise AssertionError("Non-finite CUDA Green spectrum")
        diff = np.abs(fused.astype(np.complex128) - seq.astype(np.complex128))
        absolute=float(np.max(diff))
        scale=float(np.max(np.abs(seq)))
        relative=absolute/max(scale,1e-30)
        tolerance=5e-6 if bytes_per_real==4 else 5e-13
        passed=relative <= tolerance
        print(libfile.name, dims[:6], "real bytes",bytes_per_real,
              "abs",absolute,"rel",relative,"PASS",passed,flush=True)
        return {"dll":str(libfile),"grid":list(dims[:3]),"box":list(dims[3:6]),
                "real_bytes":bytes_per_real,"absolute":absolute,
                "normalized_Linf":relative,"tolerance":tolerance,
                "passed":bool(passed)}
    finally:
        for h in handles:
            h.close()

def main():
    results=[]
    for dll in DLLS:
        if not dll.is_file():
            raise FileNotFoundError(dll)
        for dims in CASES:
            results.append(run(dll,dims))
    dest=ROOT/"tests/results_green_fused_spectral"
    dest.mkdir(exist_ok=True)
    (dest/"fused_vs_two_step.json").write_text(
        json.dumps(results,indent=2),encoding="utf-8")
    if not all(item["passed"] for item in results):
        raise SystemExit(2)
    print("ALL GREEN FUSED SPECTRAL PASS",len(results),flush=True)

if __name__=="__main__":
    main()

