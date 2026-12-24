# Couverture opérationnelle des options ADDA — 15 novembre 2026

## Provenance

Référence indépendante : ADDA officiel `8f550a7786bd4cff5abf3cb2f2180690a08e1157` ; `E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe` (SHA256 `ffdb1d82e987b552637996dd1235c14501825a71b0450e1db3eda2b3ffb86f09`).  
Candidat : `E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe` (SHA256 `28896bd4efef6351df435abd3575f89f9543e65485e9a8e4ed93b246f576aca0`).

`src/param.c` officiel déclare **59 options** ; les sondes ci-dessous évaluent exclusivement la sémantique CLI et les sorties opérationnelles. Aucun PASS ci-dessous n'est une validation numérique : aucune concordance de section efficace, champ ou résidu n'est établie.

## Résultats

| Sonde | Moteur | Statut | Code retour | Critère |
|---|---|---|---|---|
| ocl:version | official OpenCL | PASS | 0 | exit=0 and output contains 'ADDA' |
| ocl:help | official OpenCL | PASS | 0 | exit=0 and output contains '-grid' |
| ocl:help checkpoint | official OpenCL | PASS | 0 | exit=0 and output contains 'checkpoint' |
| ocl:-prognosis | official OpenCL | PASS | 0 | exit=0 |
| ocl:-test | official OpenCL | PASS | 0 | exit 0 and requested output directory exists |
| ocl:-dir | official OpenCL | PASS | 0 | exit 0 and requested output directory exists |
| cuda:version | CUDA | PASS | 0 | exit=0 and output contains 'ADDA' |
| cuda:help | CUDA | PASS | 0 | exit=0 and output contains '-grid' |
| cuda:help checkpoint | CUDA | PASS | 0 | exit=0 and output contains 'checkpoint' |
| cuda:-prognosis | CUDA | PASS | 0 | exit=0 |
| cuda:-test | CUDA | PASS | 0 | exit 0 and requested output directory exists |
| cuda:-dir | CUDA | PASS | 0 | exit 0 and requested output directory exists |
| ocl:gpu0 | official OpenCL | PASS | 0 | exit=0 |
| cuda:gpu | CUDA | SKIP |  | -gpu is an official OpenCL-only option; not a CUDA parity test |
| ocl:checkpoint help | official OpenCL | PASS | 0 | exit=0 and output contains 'checkpoint' |
| ocl:checkpoint resume | ocl | SKIP |  | Two-stage restart not attempted without validated single-polarization checkpoint fixture |
| ocl:orient avg | ocl | SKIP |  | Orientation averaging is a multiple-simulation scientific workload, deferred to numerical campaign |
| cuda:checkpoint help | CUDA | PASS | 0 | exit=0 and output contains 'checkpoint' |
| cuda:checkpoint resume | cuda | SKIP |  | Two-stage restart not attempted without validated single-polarization checkpoint fixture |
| cuda:orient avg | cuda | SKIP |  | Orientation averaging is a multiple-simulation scientific workload, deferred to numerical campaign |

**Total : 15 PASS opérationnels, 0 FAIL, 5 SKIP.**

## Commandes exactes et extraits de sortie

### `ocl:version` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -V
```

Critère : exit=0 and output contains 'ADDA'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
ADDA v.1.5.0-alpha3
GPU-accelerated version conforming to OpenCL standard 1.2
Built with GNU compilers version 11.2.0 (64-bit)
      using MinGW-64 environment version 9.0.0
Extra build options: OCL_READ_SOURCE_RUNTIME, CLFFT_APPLE, NO_GITHASH

Copyright (C) 2006-2025 ADDA contributors
This program is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation; either version 3 of the License, or 
[...TAIL...]
ha3
GPU-accelerated version conforming to OpenCL standard 1.2
Built with GNU compilers version 11.2.0 (64-bit)
      using MinGW-64 environment version 9.0.0
Extra build options: OCL_READ_SOURCE_RUNTIME, CLFFT_APPLE, NO_GITHASH

Copyright (C) 2006-2025 ADDA contributors
This program is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation; either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
this program. If not, see <http://www.gnu.org/licenses/>.
```

### `ocl:help` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -h
```

Critère : exit=0 and output contains '-grid'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
Usage: 'adda_ocl.exe [-<opt1> [<args1>] [-<opt2> <args2>]...]]'
Available options:
  -alldir_inp <filename>
  -anisotr 
  -asym 
  -beam <type> [<args>]
  -beam_center <x> <y> <z>
  -chp_dir <dirname>
  -chp_load 
  -chp_type {normal|regular|always}
  -chpoint <time>
  -Cpr 
  -Csca 
  -dir <dirname>
  -dpl <arg>
  -eps <arg>
  -eq_rad <arg>
  -gpu <index>
  -granul <vol_frac> <diam> [<dom_number>]
  -grid <nx> [<ny> <nz>]
  -h [<opt> [<subopt>]]
  -init_field {auto|inc|read
[...TAIL...]
g>
  -m {<m1Re> <m1Im> [...]|<m1xxRe> <m1xxIm> <m1yyRe> <m1yyIm> <m1zzRe> <m1zzIm> [...]}
  -maxiter <arg>
  -no_reduced_fft 
  -no_vol_cor 
  -ntheta <arg>
  -opt {speed|mem}
  -orient {<alpha> <beta> <gamma>|avg [<filename>]}
  -phi_integr <arg>
  -pol {cldr|cm|dgf|fcd|igt_so|lak|ldr [avgpol]|nloc <Rp>|nloc_av <Rp>|rrc}
  -prognosis 
  -prop <x> <y> <z>
  -recalc_resid 
  -rect_dip <x> <y> <z>
  -save_geom [<filename>]
  -scat {dr|fin|igt_so}
  -scat_grid_inp <filename>
  -scat_matr {muel|ampl|both|none}
  -scat_plane 
  -sg_format {text|text_ext|ddscat6|ddscat7}
  -shape <type> [<args>]
  -size <arg>
  -so_buf {no|line|full}
  -store_beam 
  -store_dip_pol 
  -store_force 
  -store_grans 
  -store_int_field 
  -store_scat_grid 
  -surf <h> {<mre> <mim>|inf}
  -sym {auto|no|enf}
  -test 
  -V 
  -vec 
  -yz 
Type 'adda_ocl.exe -h <opt>' for details
```

### `ocl:help checkpoint` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -h chp_type
```

Critère : exit=0 and output contains 'checkpoint'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
-chp_type {normal|regular|always}
Sets type of the checkpoint. All types, except 'always', require '-chpoint'.
Default: normal


[...TAIL...]
  -chp_type {normal|regular|always}
Sets type of the checkpoint. All types, except 'always', require '-chpoint'.
Default: normal
```

### `ocl:-prognosis` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -prognosis -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_prognosis
```

Critère : exit=0.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_prognosis'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 
[...TAIL...]
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_prognosis'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB
```

### `ocl:-test` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -test -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_test
```

Critère : exit 0 and requested output directory exists.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_test'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Initializing clFFT
To
[...TAIL...]
mbda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Initializing clFFT
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
x_0 = E_inc
RE_000 = 5.4955637900E-01
RE_001 = 1.6808864877E-01  + 
RE_002 = 5.8202237320E-02  + 
RE_003 = 4.8631096090E-02  + 
RE_004 = 5.2311029687E-03  + 
RE_005 = 2.5442651256E-03  + 
RE_006 = 4.0728006803E-04  + 
RE_007 = 2.7001583716E-04  + 
RE_008 = 5.7847421966E-05  + 
Cext	= 13.02377018
Qext	= 1.440862723
Cabs	= 5.010295596
Qabs	= 0.5543055547
```

### `ocl:-dir` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_dir
```

Critère : exit 0 and requested output directory exists.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_dir'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Initializing clFFT
Tot
[...TAIL...]
mbda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Initializing clFFT
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
x_0 = E_inc
RE_000 = 5.4955637900E-01
RE_001 = 1.6808864877E-01  + 
RE_002 = 5.8202237320E-02  + 
RE_003 = 4.8631096090E-02  + 
RE_004 = 5.2311029687E-03  + 
RE_005 = 2.5442651256E-03  + 
RE_006 = 4.0728006803E-04  + 
RE_007 = 2.7001583716E-04  + 
RE_008 = 5.7847421966E-05  + 
Cext	= 13.02377018
Qext	= 1.440862723
Cabs	= 5.010295596
Qabs	= 0.5543055547
```

### `cuda:version` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -V
```

Critère : exit=0 and output contains 'ADDA'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
ADDA v.1.5.0-alpha3
Sequential version
Built with GNU compilers version 11.2.0 (64-bit)
      using MinGW-64 environment version 9.0.0
Extra build options: NO_FORTRAN, NO_GITHASH

Copyright (C) 2006-2025 ADDA contributors
This program is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation; either version 3 of the License, or (at your option) any later
version.

This program is distribut
[...TAIL...]
ADDA v.1.5.0-alpha3
Sequential version
Built with GNU compilers version 11.2.0 (64-bit)
      using MinGW-64 environment version 9.0.0
Extra build options: NO_FORTRAN, NO_GITHASH

Copyright (C) 2006-2025 ADDA contributors
This program is free software; you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation; either version 3 of the License, or (at your option) any later
version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with
this program. If not, see <http://www.gnu.org/licenses/>.
```

### `cuda:help` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -h
```

Critère : exit=0 and output contains '-grid'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
Usage: 'adda_cuda.exe [-<opt1> [<args1>] [-<opt2> <args2>]...]]'
Available options:
  -alldir_inp <filename>
  -anisotr 
  -asym 
  -beam <type> [<args>]
  -beam_center <x> <y> <z>
  -chp_dir <dirname>
  -chp_load 
  -chp_type {normal|regular|always}
  -chpoint <time>
  -Cpr 
  -Csca 
  -dir <dirname>
  -dpl <arg>
  -eps <arg>
  -eq_rad <arg>
  -granul <vol_frac> <diam> [<dom_number>]
  -grid <nx> [<ny> <nz>]
  -h [<opt> [<subopt>]]
  -init_field {auto|inc|read <filenameY> [<
[...TAIL...]
zone|lanier_mz|lanier_multizone_schwarz|lanier_mz_schwarz|lanier_schwarz|lanier_multizone_schwarz_sym|lanier_mz_schwarz_sym|lanier_schwarz_sym|lanier_multizone_schwarz_reverse|lanier_mz_schwarz_reverse|lanier_schwarz_reverse|lanier_multizone_schur|lanier_mz_schur|lanier_schur}
  -prognosis 
  -prop <x> <y> <z>
  -recalc_resid 
  -reliable_resid 
  -reliable_resid_force_restart 
  -rect_dip <x> <y> <z>
  -save_geom [<filename>]
  -scat {dr|fin|igt_so}
  -scat_grid_inp <filename>
  -scat_matr {muel|ampl|both|none}
  -scat_plane 
  -sg_format {text|text_ext|ddscat6|ddscat7}
  -shape <type> [<args>]
  -size <arg>
  -so_buf {no|line|full}
  -store_beam 
  -store_dip_pol 
  -store_force 
  -store_grans 
  -store_int_field 
  -store_scat_grid 
  -surf <h> {<mre> <mim>|inf}
  -sym {auto|no|enf}
  -test 
  -V 
  -vec 
  -yz 
Type 'adda_cuda.exe -h <opt>' for details
```

### `cuda:help checkpoint` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -h chp_type
```

Critère : exit=0 and output contains 'checkpoint'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
-chp_type {normal|regular|always}
Sets type of the checkpoint. All types, except 'always', require '-chpoint'.
Default: normal


[...TAIL...]
  -chp_type {normal|regular|always}
Sets type of the checkpoint. All types, except 'always', require '-chpoint'.
Default: normal
```

### `cuda:-prognosis` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -prognosis -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_prognosis
```

Critère : exit=0.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_prognosis'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.2 MB
Total memory usage: 0.3 MB


[...TAIL...]
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_prognosis'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.2 MB
Total memory usage: 0.3 MB
```

### `cuda:-test` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -test -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_test
```

Critère : exit 0 and requested output directory exists.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_test'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.2 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.3 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
Incident field backend: C
[...TAIL...]
al_20261115_px34pf_3\cuda_test'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.2 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.3 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
Incident field backend: CUDA (plane wave, direct dipole kernel).
x_0 = E_inc
RE_000 = 5.4955637900E-01
RE_001 = 1.6808864877E-01  + 
RE_002 = 5.8202237320E-02  + 
RE_003 = 4.8631096090E-02  + 
RE_004 = 5.2311029687E-03  + 
RE_005 = 2.5442651256E-03  + 
RE_006 = 4.0728006803E-04  + 
RE_007 = 2.7001583716E-04  + 
RE_008 = 5.7847421966E-05  + 
Far-field backend: CUDA (batched angles, one polarization upload).
Cext	= 13.02377018
Qext	= 1.440862723
Cabs	= 5.010295596
Qabs	= 0.5543055547
```

### `cuda:-dir` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_dir
```

Critère : exit 0 and requested output directory exists.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\cuda_dir'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.2 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.3 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
Incident field backend: CU
[...TAIL...]
nal_20261115_px34pf_3\cuda_dir'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.2 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.3 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
Incident field backend: CUDA (plane wave, direct dipole kernel).
x_0 = E_inc
RE_000 = 5.4955637900E-01
RE_001 = 1.6808864877E-01  + 
RE_002 = 5.8202237320E-02  + 
RE_003 = 4.8631096090E-02  + 
RE_004 = 5.2311029687E-03  + 
RE_005 = 2.5442651256E-03  + 
RE_006 = 4.0728006803E-04  + 
RE_007 = 2.7001583716E-04  + 
RE_008 = 5.7847421966E-05  + 
Far-field backend: CUDA (batched angles, one polarization upload).
Cext	= 13.02377018
Qext	= 1.440862723
Cabs	= 5.010295596
Qabs	= 0.5543055547
```

### `ocl:gpu0` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -gpu 0 -prognosis -dir C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_gpu0
```

Critère : exit=0.

Extrait stdout/stderr (début et fin, tronqués) :

```text
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_gpu0'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 M
[...TAIL...]
all data is saved in 'C:\Users\Michel\AppData\Local\Temp\adda_options_operational_20261115_px34pf_3\ocl_gpu0'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Searching for OpenCL devices
Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
Device memory: total - 12288 MB, maximum object - 3072 MB
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB
```

### `cuda:gpu` — SKIP

```powershell
NOT EXECUTED
```

Critère : -gpu is an official OpenCL-only option; not a CUDA parity test.

### `ocl:checkpoint help` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -h chp_load
```

Critère : exit=0 and output contains 'checkpoint'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
-chp_load 
Restart a simulation from a checkpoint


[...TAIL...]
  -chp_load 
Restart a simulation from a checkpoint
```

### `ocl:checkpoint resume` — SKIP

```powershell
NOT EXECUTED
```

Critère : Two-stage restart not attempted without validated single-polarization checkpoint fixture.

Extrait stdout/stderr (début et fin, tronqués) :

```text
-chp_dir/-chp_type/-chpoint/-chp_load require a saved compatible checkpoint
```

### `ocl:orient avg` — SKIP

```powershell
NOT EXECUTED
```

Critère : Orientation averaging is a multiple-simulation scientific workload, deferred to numerical campaign.

Extrait stdout/stderr (début et fin, tronqués) :

```text
Requires suitable averaging parameters and GPU budget
```

### `cuda:checkpoint help` — PASS

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe -h chp_load
```

Critère : exit=0 and output contains 'checkpoint'.

Extrait stdout/stderr (début et fin, tronqués) :

```text
-chp_load 
Restart a simulation from a checkpoint


[...TAIL...]
  -chp_load 
Restart a simulation from a checkpoint
```

### `cuda:checkpoint resume` — SKIP

```powershell
NOT EXECUTED
```

Critère : Two-stage restart not attempted without validated single-polarization checkpoint fixture.

Extrait stdout/stderr (début et fin, tronqués) :

```text
-chp_dir/-chp_type/-chpoint/-chp_load require a saved compatible checkpoint
```

### `cuda:orient avg` — SKIP

```powershell
NOT EXECUTED
```

Critère : Orientation averaging is a multiple-simulation scientific workload, deferred to numerical campaign.

Extrait stdout/stderr (début et fin, tronqués) :

```text
Requires suitable averaging parameters and GPU budget
```

## Limites et suivi

Les **31 options absentes de la couverture numérique Full initiale** restent traitées dans l'inventaire officiel `tests/coverage_options_official_20261115.json` et par les campagnes scientifiques de l'agent principal. Ce rapport ne transforme jamais une option mentionnée dans `-h` en fonctionnalité validée en calcul.

`-test` renomme normalement un répertoire généré automatiquement ; ici `-dir` est fourni explicitement pour isoler les artefacts et l'observation vérifie principalement l'acceptation de l'option. `-prognosis` implique `-test` et n'alloue pas les champs du calcul, selon la documentation officielle.

Les checkpoints nécessitent au moins une création suivie d'un redémarrage sur un état sauvegardé. La simple aide de `-chp_load` ne prouve pas ce cycle. `-orient avg` est également laissé à une campagne scientifiquement contrôlée. Toute sonde `SKIP` reste hors couverture effective.

L'exécutable officiel doit être lancé depuis son dossier `release/bin` pour trouver `oclkernels.cl`. Les commandes reproduites ci-dessus indiquent leur répertoire courant. Les sorties de simulation ont été créées dans un répertoire temporaire Windows puis supprimées. Aucun source, ancien test, résultat historique ni ZIP n'a été modifié.
