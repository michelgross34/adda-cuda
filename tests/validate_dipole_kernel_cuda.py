"""Direct CUDA point-dipole incident-beam checks against independent NumPy.

All four CUDA DLLs (split/monolithic, FP64/FP32) are tested against the
historical free-space point-dipole dyadic of interaction.c. The mathematical
reference builds the full 3x3 Green matrix independently. Never tests the
singular source location r=0: ADDA's physical source must not coincide with
a target dipole.

Designed for the J8 C ABI (subject to the frontend/backend contract):
  adda_cuda_incident_point_dipole(coords,ndip,center,prop,p0,wave_num,out)

Do not run until the new backend DLLs containing this symbol are compiled.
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
DLL_DIRS = (
    Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin"),
    ROOT / "build_farfield_cuda_debug/bin",
    ROOT / "cuda-backend/kernels",
    ROOT / "cuda-backend/release",
    Path(r"F:\mingw64_11.2\bin"),
)


def reference(coords: np.ndarray, center: np.ndarray, prop: np.ndarray,
              p0: float, wave_num: float) -> np.ndarray:
    """C99 InterParams + InterTerm_core + cSymMatrVecReal, in FP64."""
    r = np.asarray(coords, dtype=np.float64) - center
    radius = np.linalg.norm(r, axis=1)
    if not np.isfinite(radius).all() or (radius == 0).any():
        raise ValueError("Source dipole coincides with a target or bad coordinates")
    unit = r / radius[:, None]
    kr = wave_num * radius
    kr2 = kr * kr
    t1 = 3.0 - kr2
    t2 = -3.0 * kr
    t3 = kr2 - 1.0
    phase = np.exp(1j * kr) / (radius ** 3)
    # Explicit 3x3 tensor per dipole, not a copy of the CUDA implementation.
    result = np.empty((len(radius), 3, 3), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            qij = unit[:, i] * unit[:, j]
            real_part = t1 * qij
            imaginary_part = t2 * qij
            if i == j:
                real_part = real_part + t3
                imaginary_part = imaginary_part + kr
            result[:, i, j] = phase * (real_part + 1j * imaginary_part)
    dip_p = p0 * prop
    return np.einsum("nij,j->ni", result, dip_p)


def one_case(dll: Path, ndip: int, seed: int, wave_num: float,
             *, symbol: str) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    prop = np.array((1.0, -2.0, 3.0), dtype=np.float64)
    prop /= np.linalg.norm(prop)
    center = np.array((0.3, -0.2, 0.7), dtype=np.float64)
    coords = np.ascontiguousarray(
        center[None, :] + 0.4 * rng.normal(size=(ndip, 3)),
        dtype=np.float64,
    )
    coords[0] = center + np.array((0.15, -0.2, 0.05))
    if ndip > 1:
        coords[1] = center + np.array((0.0, 0.0, 0.125))
    if ndip > 2:
        coords[2] = center + np.array((-0.3, 0.0, 0.2))
    p0 = 1.0 / wave_num**3  # GenerateB.c:169, do not replace with p0=1.
    expect = reference(coords, center, prop, p0, wave_num)
    handles = []
    try:
        if hasattr(os, "add_dll_directory"):
            handles = [os.add_dll_directory(str(d)) for d in DLL_DIRS if d.is_dir()]
        lib = ctypes.CDLL(str(dll))
        lib.adda_cuda_backend_real_bytes.restype = ctypes.c_int
        real_bytes = lib.adda_cuda_backend_real_bytes()
        if real_bytes not in (4, 8):
            raise ValueError(f"{dll.name}: invalid complex ABI {real_bytes}")
        dtype = np.complex64 if real_bytes == 4 else np.complex128
        out = np.full((ndip, 3), np.nan + 1j*np.nan, dtype=dtype)
        fn = getattr(lib, symbol)
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        lib.adda_cuda_matvec_last_error.restype = ctypes.c_char_p
        status = fn(
            ctypes.c_void_p(coords.ctypes.data), ndip,
            ctypes.c_void_p(center.ctypes.data),
            ctypes.c_void_p(prop.ctypes.data),
            p0, wave_num, ctypes.c_void_p(out.ctypes.data),
        )
        if status:
            raise RuntimeError(
                f"{dll.name}: CUDA status={status} "
                f"{lib.adda_cuda_matvec_last_error()!r}"
            )
        if not np.isfinite(out).all():
            raise AssertionError(f"Nonfinite CUDA output {dll.name}")
        diff = float(np.max(np.abs(expect - out)))
        scale = float(np.max(np.abs(expect)))
        norm = diff / max(scale, 1e-20)
        # FP32 output is quantized even if GPU internal arithmetic is FP64.
        relative_tol = 2e-5 if real_bytes == 4 else 2e-10
        absolute_tol = 2e-6 if real_bytes == 4 else 2e-10
        passed = norm <= relative_tol or diff <= absolute_tol
        return {
            "dll": str(dll), "ndip": ndip, "seed": seed,
            "wave_num": wave_num, "p0": p0,
            "precision_bytes": real_bytes,
            "max_abs": diff, "max_norm": norm,
            "relative_tol": relative_tol, "absolute_floor": absolute_tol,
            "passed": bool(passed),
        }
    finally:
        for h in handles:
            h.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--symbol", default="adda_cuda_incident_point_dipole")
    args = ap.parse_args()
    dest = args.results.resolve()
    if dest.exists():
        raise FileExistsError(f"Refusing overwrite: {dest}")
    for dll in DLLS:
        if not dll.is_file():
            raise FileNotFoundError(f"Build CUDA backend before validation: {dll}")
    dest.mkdir(parents=True)
    results: list[dict[str, object]] = []
    for dll in DLLS:
        for ndip, wave_num in ((1, 1.7), (17, 1.7), (70, 0.65)):
            row = one_case(dll, ndip, 20261115 + ndip, wave_num,
                           symbol=args.symbol)
            results.append(row)
            # Only the file from this new invocation is updated.
            (dest / "dipole_vs_numpy.json").write_text(
                json.dumps(results, indent=2), encoding="utf-8"
            )
            print("DIPOLE_DIRECT", dll.name, ndip, wave_num,
                  row["max_norm"], "PASS", row["passed"], flush=True)
            if not row["passed"]:
                raise AssertionError(f"Point dipole CUDA mismatch: {row}")
    print("DIPOLE_DIRECT_ALL_PASS", len(results), flush=True)


if __name__ == "__main__":
    main()
