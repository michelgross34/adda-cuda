"""Direct Gaussian incident-field kernel checks against independent NumPy.

Tests four backend DLLs (split and monolithic FP64/FP32), all three beam
models and on-axis, off-axis and random dipole coordinates. Does not launch
ADDA or reuse its implementation. CUDA uses the exact historical C99 beam
formulas; the NumPy oracle below spells them out independently.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DLLS = (
    ROOT / "build_farfield_cuda_debug/bin/adda_cuda_backend.dll",
    ROOT / "build_farfield_cuda_debug/bin/adda_cuda_backend_single.dll",
    ROOT / "cuda-backend/release/adda_cuda_backend.dll",
    ROOT / "cuda-backend/release/adda_cuda_backend_single.dll",
)
LIBDIRS = (
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),
    ROOT / "build_farfield_cuda_debug/bin",
    ROOT / "cuda-backend/kernels",
    ROOT / "cuda-backend/release",
    Path(r"F:\mingw64_11.2\bin"),
)


def reference(xyz, center, prop, ex, ey, wave, scale_x, scale_z, s, model):
    shift = xyz - center[None, :]
    x = (shift @ ex) * scale_x
    y = (shift @ ey) * scale_x
    z = (shift @ prop) * scale_z
    rho2 = x*x + y*y
    q = 1 / (2*z - 1j)
    psi = -1j*q*np.exp(1j*q*rho2)
    common = np.exp(1j*wave*z/scale_z)*psi
    if model == 1:
        return common[:, None] * ex[None, :]
    x2 = np.divide(x*x, rho2, out=np.zeros_like(x), where=rho2 != 0)
    q2 = q*q
    rho4 = rho2*rho2
    s2 = s*s
    t4 = s2*rho2*q2
    t5 = 1j*rho2*q
    t6 = rho4*q2
    t7 = x*s*q
    if model == 3:
        t1 = 1 - t4*(4*x2+t5)
        t2 = np.zeros_like(t1)
        t3 = 2*t7*(-1+1j*q*s2*(-4*t5+t6-2))
    elif model == 5:
        xy = np.divide(x*y, rho2, out=np.zeros_like(x), where=rho2 != 0)
        t8 = 8+2*t5
        t1 = 1+t4*(-1-2*x2-t5+t4*(2+3*t5-0.5*t6+x2*t8))
        t2 = xy*t4*(-2+t4*t8)
        t3 = t7*(-2+t4*(6+2*t5+t4*(-20-10*t5+t6)))
    else:
        raise ValueError(model)
    return common[:, None]*(t1[:, None]*ex[None, :]
                            +t2[:, None]*ey[None, :]
                            +t3[:, None]*prop[None, :])


def test_dll(dll, model, ndip, seed):
    handles = [os.add_dll_directory(str(p)) for p in LIBDIRS if p.is_dir()]
    try:
        lib = ctypes.CDLL(str(dll))
        lib.adda_cuda_backend_real_bytes.restype = ctypes.c_int
        realbytes = lib.adda_cuda_backend_real_bytes()
        if realbytes not in (4, 8):
            raise RuntimeError(f"Unsupported complex ABI: {realbytes}")
        dtype = np.complex64 if realbytes == 4 else np.complex128
        rng = np.random.default_rng(seed)
        prop = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
        prop /= np.linalg.norm(prop)
        ex = np.asarray([0.2, 0.4, -0.8], dtype=np.float64)
        ex -= np.dot(ex, prop)*prop
        ex /= np.linalg.norm(ex)
        ey = np.cross(prop, ex)
        ey /= np.linalg.norm(ey)
        center = np.asarray([0.2, -0.3, 0.7], dtype=np.float64)
        xyz = np.ascontiguousarray(
            center[None, :] + rng.normal(size=(ndip, 3))*2,
            dtype=np.float64)
        xyz[0, :] = center    # exact on-axis and zero beam-local coordinate
        if ndip > 1:
            xyz[1, :] = center + 1e-12*ex + 0.4*prop
        wave, width = 1.7, 4.0
        s = 1.0 / (wave*width)
        scale_x, scale_z = 1.0/width, s/width
        out = np.full((ndip, 3), np.nan+1j*np.nan, dtype=dtype)
        fn = lib.adda_cuda_incident_gaussian_beam
        fn.argtypes = ([ctypes.c_void_p, ctypes.c_size_t]
                       + [ctypes.c_void_p]*4
                       + [ctypes.c_double]*4
                       + [ctypes.c_int, ctypes.c_void_p])
        fn.restype = ctypes.c_int
        lib.adda_cuda_matvec_last_error.restype = ctypes.c_char_p
        status = fn(ctypes.c_void_p(xyz.ctypes.data), ndip,
                    ctypes.c_void_p(center.ctypes.data),
                    ctypes.c_void_p(prop.ctypes.data),
                    ctypes.c_void_p(ex.ctypes.data),
                    ctypes.c_void_p(ey.ctypes.data),
                    wave, scale_x, scale_z, s, model,
                    ctypes.c_void_p(out.ctypes.data))
        if status:
            raise RuntimeError(f"Backend {dll.name} returned {status}: "
                               f"{lib.adda_cuda_matvec_last_error()!r}")
        expect = reference(xyz, center, prop, ex, ey,
                           wave, scale_x, scale_z, s, model)
        if not np.isfinite(out).all():
            raise AssertionError(f"Nonfinite backend output: {dll.name}/{model}")
        diff = float(np.max(np.abs(expect-out)))
        scale = float(np.max(np.abs(expect)))
        rel = diff / max(scale, 1e-20)
        tol = 2e-5 if realbytes == 4 else 2e-10
        passed = rel <= tol or diff <= (2e-6 if realbytes == 4 else 2e-10)
        print("GAUSSIAN_DIRECT", dll.name, "mode", model, "ndip", ndip,
              "realbytes", realbytes, "relative", rel, "abs", diff,
              "PASS", passed, flush=True)
        return {"dll": str(dll), "model": model, "ndip": ndip,
                "precision_bytes": realbytes, "max_abs": diff,
                "max_rel": rel, "passed": bool(passed)}
    finally:
        for handle in handles:
            handle.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    dest = args.results.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    outfile = dest / "gaussian_vs_numpy.json"
    if outfile.exists():
        raise FileExistsError(outfile)
    results = []
    for dll in DLLS:
        if not dll.is_file():
            raise FileNotFoundError(dll)
        for model in (1, 3, 5):
            for ndip in (1, 17, 70):
                results.append(test_dll(dll, model, ndip, 20261115+ndip+model))
                outfile.write_text(json.dumps(results, indent=2),
                                   encoding="utf-8")
                if not results[-1]["passed"]:
                    raise AssertionError(f"Failed: {dll.name}/{model}/{ndip}")
    print("GAUSSIAN_DIRECT_ALL_PASS", len(results), flush=True)


if __name__ == "__main__":
    main()
