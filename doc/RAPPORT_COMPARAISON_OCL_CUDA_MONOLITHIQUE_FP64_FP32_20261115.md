# Rapport de validation numérique : ADDA OpenCL officiel / CUDA monolithique

**Date :** 15 novembre 2026. **Version officielle :** commit `8f550a7786bd4cff5abf3cb2f2180690a08e1157`.

**Provenance :** `tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json` et fichiers `CrossSec-X/Y` des sorties originales.

**Périmètre :** uniquement CUDA **monolithique**, en FP64 puis FP32 ; les modes FULL, SLICE et LOW_MEM sont détaillés séparément. Aucune donnée CUDA split n'est utilisée.

**Important :** la référence OpenCL est calculée en double précision dans les deux parties. La seconde partie compare donc CUDA FP32 à OpenCL FP64.

**Convention :** « — » indique une donnée absente ou un essai SKIP, pas un zéro. `Csca` n'est jamais déduit artificiellement de `Cext-Cabs`. Les résidus sont ceux des journaux d'exécution. Les nombres des sections efficaces sont transcrits directement des fichiers sans arrondi.

## Synthèse

| Précision CUDA | Variante | PASS | FAIL | SKIP |
|---|---|---:|---:|---:|
| FP64 | FULL (`adda_cuda`) | 37 | 0 | 6 |
| FP64 | SLICE (`adda_cuda_slice`) | 35 | 0 | 8 |
| FP64 | LOW_MEM (`adda_low_mem_double`) | 34 | 0 | 9 |
| FP32 | FULL (`adda_cuda_single`) | 37 | 0 | 6 |
| FP32 | SLICE (`adda_single_slice`) | 35 | 0 | 8 |
| FP32 | LOW_MEM (`adda_low_mem`) | 34 | 0 | 9 |

Les SKIP correspondent à des configurations non exécutées ou non prises en charge, et ne constituent pas des validations.

## Comparaisons détaillées — FP64

### 01. smoke_plane_sphere8_bcgs2 — Minimal free-space point interaction, two CrossSec files and residual log.

**Catégorie :** `geometry.illumination.solver`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| FULL | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| SLICE | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| SLICE | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| LOW_MEM | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| LOW_MEM | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_bcgs2\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_bcgs2\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_bcgs2\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_bcgs2\adda_low_mem_double
```


### 02. smoke_plane_ellipsoid8_oblique — Oblique incident direction, ellipsoid and full scattering amplitudes/Mueller.

**Catégorie :** `geometry.orientation`  
**Configuration :** `-grid 8 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab -int poi -pol ldr -sym no -scat_matr both -ntheta 12 -prop 1 2 3`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.2022247059e-05 | 6.2022247059e-05 | 10.61873978 | 10.61873978 | 4.368656661 | 4.368656661 | — | — |
| FULL | Y | PASS | 3.6774608219e-05 | 3.6774608219e-05 | 11.05204295 | 11.05204295 | 4.458685791 | 4.458685791 | — | — |
| SLICE | X | PASS | 6.2022247059e-05 | 6.2022247059e-05 | 10.61873978 | 10.61873978 | 4.368656661 | 4.368656661 | — | — |
| SLICE | Y | PASS | 3.6774608219e-05 | 3.6774608219e-05 | 11.05204295 | 11.05204295 | 4.458685791 | 4.458685791 | — | — |
| LOW_MEM | X | PASS | 6.2022247059e-05 | 6.2022247059e-05 | 10.61873978 | 10.61873978 | 4.368656661 | 4.368656661 | — | — |
| LOW_MEM | Y | PASS | 3.6774608219e-05 | 3.6774608219e-05 | 11.05204295 | 11.05204295 | 4.458685791 | 4.458685791 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab -int poi -pol ldr -sym no -scat_matr both -ntheta 12 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_ellipsoid8_oblique\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab -int poi -pol ldr -sym no -scat_matr both -ntheta 12 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_ellipsoid8_oblique\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab -int poi -pol ldr -sym no -scat_matr both -ntheta 12 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_ellipsoid8_oblique\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab -int poi -pol ldr -sym no -scat_matr both -ntheta 12 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_ellipsoid8_oblique\adda_low_mem_double
```


### 03. smoke_qmr_sphere8_fields — QMR, all complex IntField-X/Y and DipPol-X/Y dipoles.

**Catégorie :** `solver.complex_fields`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr -int poi -pol ldr -sym no -scat_matr none -store_int_field -store_dip_pol`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.7847421966e-05 | 5.7847421966e-05 | 13.02377018 | 13.02377018 | 5.010295596 | 5.010295596 | — | — |
| FULL | Y | PASS | 5.7847421966e-05 | 5.7847421966e-05 | 13.02377018 | 13.02377018 | 5.010295596 | 5.010295596 | — | — |
| SLICE | X | PASS | 5.7847421966e-05 | 5.7847421966e-05 | 13.02377018 | 13.02377018 | 5.010295596 | 5.010295596 | — | — |
| SLICE | Y | PASS | 5.7847421966e-05 | 5.7847421966e-05 | 13.02377018 | 13.02377018 | 5.010295596 | 5.010295596 | — | — |
| LOW_MEM | X | PASS | 5.7847421966e-05 | 5.7847421966e-05 | 13.02377018 | 13.02377018 | 5.010295596 | 5.010295596 | — | — |
| LOW_MEM | Y | PASS | 5.7847421966e-05 | 5.7847421966e-05 | 13.02377018 | 13.02377018 | 5.010295596 | 5.010295596 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr -int poi -pol ldr -sym no -scat_matr none -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_qmr_sphere8_fields\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr -int poi -pol ldr -sym no -scat_matr none -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_qmr_sphere8_fields\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr -int poi -pol ldr -sym no -scat_matr none -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_qmr_sphere8_fields\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr -int poi -pol ldr -sym no -scat_matr none -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_qmr_sphere8_fields\adda_low_mem_double
```


### 04. smoke_plane_sphere8_csca — Checks Cext/Cabs/Csca and Mueller/amplitude using real whole-solid-angle fixture.

**Catégorie :** `integrated_scattering`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -Csca -alldir_inp tests/2exec/adp.dat`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | 15.70292198 | 15.70292198 |
| FULL | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | 14.14937709 | 14.14937709 |
| SLICE | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | 15.70292198 | 15.70292198 |
| SLICE | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | 14.14937709 | 14.14937709 |
| LOW_MEM | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | 15.70292198 | 15.70292198 |
| LOW_MEM | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | 14.14937709 | 14.14937709 |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_csca\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_csca\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_csca\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_csca\adda_low_mem_double
```


### 05. smoke_plane_sphere8_force — Point-dipole radiation-force Cpr/Qpr and seven-column RadForce-X/Y.

**Catégorie :** `radiation_force`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| FULL | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| SLICE | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| SLICE | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| LOW_MEM | X | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |
| LOW_MEM | Y | PASS | 8.4464316971e-07 | 8.4464316971e-07 | 13.02379255 | 13.02379255 | 5.010340707 | 5.010340707 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_force\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_force\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_force\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_plane_sphere8_force\adda_low_mem_double
```


### 06. smoke_gaussian_lminus8 — Gaussian L- illumination; beam width = 4 um, compare all complex components.

**Catégorie :** `illumination.gaussian`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam lminus 4 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.1191652314e-06 | 1.1191652314e-06 | 11.11009505 | 11.11009505 | 3.999301382 | 3.999301382 | — | — |
| FULL | Y | PASS | 1.1191652314e-06 | 1.1191652314e-06 | 11.11009505 | 11.11009505 | 3.999301382 | 3.999301382 | — | — |
| SLICE | X | PASS | 1.1191652314e-06 | 1.1191652314e-06 | 11.11009505 | 11.11009505 | 3.999301382 | 3.999301382 | — | — |
| SLICE | Y | PASS | 1.1191652314e-06 | 1.1191652314e-06 | 11.11009505 | 11.11009505 | 3.999301382 | 3.999301382 | — | — |
| LOW_MEM | X | PASS | 1.1191652314e-06 | 1.1191652314e-06 | 11.11009505 | 11.11009505 | 3.999301382 | 3.999301382 | — | — |
| LOW_MEM | Y | PASS | 1.1191652314e-06 | 1.1191652314e-06 | 11.11009505 | 11.11009505 | 3.999301382 | 3.999301382 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam lminus 4 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_gaussian_lminus8\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam lminus 4 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_gaussian_lminus8\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam lminus 4 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_gaussian_lminus8\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam lminus 4 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_gaussian_lminus8\adda_low_mem_double
```


### 07. smoke_dipole8 — Free-space point source: non-coincident beam center, no angular matrices or Cpr.

**Catégorie :** `illumination.dipole`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 4.9522992281e-06 | 4.9522992281e-06 | 5582.396521 | 5582.396521 | 5462.015932 | 5462.015932 | — | — |
| FULL | Y | PASS | 4.2382359815e-06 | 4.2382359815e-06 | 5351.174273 | 5351.174273 | 5234.172831 | 5234.172831 | — | — |
| SLICE | X | PASS | 4.9522992281e-06 | 4.9522992281e-06 | 5582.396521 | 5582.396521 | 5462.015932 | 5462.015932 | — | — |
| SLICE | Y | PASS | 4.2382359815e-06 | 4.2382359815e-06 | 5351.174273 | 5351.174273 | 5234.172831 | 5234.172831 | — | — |
| LOW_MEM | X | PASS | 4.9522992281e-06 | 4.9522992281e-06 | 5582.396521 | 5582.396521 | 5462.015932 | 5462.015932 | — | — |
| LOW_MEM | Y | PASS | 4.2382359815e-06 | 4.2382359815e-06 | 5351.174273 | 5351.174273 | 5234.172831 | 5234.172831 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_dipole8\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_dipole8\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_dipole8\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_dipole8\adda_low_mem_double
```


### 08. smoke_imported_ellipsoid — Real 8x4x12 particle import from tracked ADDA geometry.

**Catégorie :** `geometry.import`  
**Configuration :** `-shape read tests/2exec/ellipsoid.geom -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.7494878683e-07 | 6.7494878683e-07 | 9.78310741 | 9.78310741 | 4.384552282 | 4.384552282 | — | — |
| FULL | Y | PASS | 2.3470343521e-05 | 2.3470343521e-05 | 5.942415731 | 5.942415731 | 2.806603639 | 2.806603639 | — | — |
| SLICE | X | PASS | 6.7494878683e-07 | 6.7494878683e-07 | 9.78310741 | 9.78310741 | 4.384552282 | 4.384552282 | — | — |
| SLICE | Y | PASS | 2.3470343521e-05 | 2.3470343521e-05 | 5.942415731 | 5.942415731 | 2.806603639 | 2.806603639 | — | — |
| LOW_MEM | X | PASS | 6.7494878683e-07 | 6.7494878683e-07 | 9.78310741 | 9.78310741 | 4.384552282 | 4.384552282 | — | — |
| LOW_MEM | Y | PASS | 2.3470343521e-05 | 2.3470343521e-05 | 5.942415731 | 5.942415731 | 2.806603639 | 2.806603639 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ellipsoid.geom -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_imported_ellipsoid\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ellipsoid.geom -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_imported_ellipsoid\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ellipsoid.geom -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_imported_ellipsoid\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ellipsoid.geom -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\smoke_imported_ellipsoid\adda_low_mem_double
```


### 09. core_plane_sphere16_full_outputs — Combined Cext/Cabs/Csca, complex fields, Mueller and per-angle scattering grids. ADDA -store_scat_grid writes only ampl_scatgrid/mueller_scatgrid, not ordinary ampl/mueller.

**Catégorie :** `observable.coverage`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -store_beam -store_int_field -store_dip_pol -store_scat_grid -scat_grid_inp tests/2exec/sp.dat -Csca -alldir_inp tests/2exec/adp.dat`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.8426143001e-05 | 5.8426142627e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | 157.7577606 | 157.7577606 |
| FULL | Y | PASS | 5.8426143e-05 | 5.842614263e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | 157.5555227 | 157.5555227 |
| SLICE | X | PASS | 5.8426143001e-05 | 5.8426142634e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | 157.7577606 | 157.7577606 |
| SLICE | Y | PASS | 5.8426143e-05 | 5.8426142632e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | 157.5555227 | 157.5555227 |
| LOW_MEM | X | PASS | 5.8426143001e-05 | 5.8426142634e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | 157.7577606 | 157.7577606 |
| LOW_MEM | Y | PASS | 5.8426143e-05 | 5.8426142632e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | 157.5555227 | 157.5555227 |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -store_beam -store_int_field -store_dip_pol -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_sphere16_full_outputs\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -store_beam -store_int_field -store_dip_pol -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_sphere16_full_outputs\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -store_beam -store_int_field -store_dip_pol -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_sphere16_full_outputs\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -store_beam -store_int_field -store_dip_pol -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_sphere16_full_outputs\adda_low_mem_double
```


### 10. core_plane_ellipsoid24_oblique — Non-symmetric oblique incidence on 24-grid ellipsoid.

**Catégorie :** `geometry.orientation`  
**Configuration :** `-grid 24 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -prop 1 2 3`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.0092257007e-05 | 6.0092257007e-05 | 241.7000208 | 241.7000208 | 88.89056861 | 88.89056861 | — | — |
| FULL | Y | PASS | 5.0967827806e-05 | 5.0967827806e-05 | 238.9937519 | 238.9937519 | 87.58784606 | 87.58784606 | — | — |
| SLICE | X | PASS | 6.0092257007e-05 | 6.0092257007e-05 | 241.7000208 | 241.7000208 | 88.89056861 | 88.89056861 | — | — |
| SLICE | Y | PASS | 5.0967827806e-05 | 5.0967827806e-05 | 238.9937519 | 238.9937519 | 87.58784606 | 87.58784606 | — | — |
| LOW_MEM | X | PASS | 6.0092257007e-05 | 6.0092257007e-05 | 241.7000208 | 241.7000208 | 88.89056861 | 88.89056861 | — | — |
| LOW_MEM | Y | PASS | 5.0967827806e-05 | 5.0967827806e-05 | 238.9937519 | 238.9937519 | 87.58784606 | 87.58784606 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 24 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_ellipsoid24_oblique\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 24 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_ellipsoid24_oblique\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 24 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_ellipsoid24_oblique\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 24 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -prop 1 2 3 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_plane_ellipsoid24_oblique\adda_low_mem_double
```


### 11. core_gaussian_davis3_12 — Davis third-order Gaussian with oblique beam axis and displaced center.

**Catégorie :** `illumination.gaussian`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam davis3 4 -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.4402511735e-06 | 7.4402511735e-06 | 37.85510797 | 37.85510797 | 10.44090615 | 10.44090615 | — | — |
| FULL | Y | PASS | 5.7179307057e-06 | 5.7179307057e-06 | 37.67920211 | 37.67920211 | 10.28936581 | 10.28936581 | — | — |
| SLICE | X | PASS | 7.4402511735e-06 | 7.4402511735e-06 | 37.85510797 | 37.85510797 | 10.44090615 | 10.44090615 | — | — |
| SLICE | Y | PASS | 5.7179307057e-06 | 5.7179307057e-06 | 37.67920211 | 37.67920211 | 10.28936581 | 10.28936581 | — | — |
| LOW_MEM | X | PASS | 7.4402511735e-06 | 7.4402511735e-06 | 37.85510797 | 37.85510797 | 10.44090615 | 10.44090615 | — | — |
| LOW_MEM | Y | PASS | 5.7179307057e-06 | 5.7179307057e-06 | 37.67920211 | 37.67920211 | 10.28936581 | 10.28936581 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam davis3 4 -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_davis3_12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam davis3 4 -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_davis3_12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam davis3 4 -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_davis3_12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam davis3 4 -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_davis3_12\adda_low_mem_double
```


### 12. core_gaussian_barton5_16 — Barton fifth-order Gaussian with off-axis illumination.

**Catégorie :** `illumination.gaussian`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam barton5 4 -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.8349627967e-05 | 6.8349627956e-05 | 63.40145791 | 63.40145791 | 16.11156445 | 16.11156445 | — | — |
| FULL | Y | PASS | 7.1459713322e-05 | 7.145971332e-05 | 63.36861871 | 63.36861871 | 16.12858005 | 16.12858005 | — | — |
| SLICE | X | PASS | 6.8349627967e-05 | 6.8349627957e-05 | 63.40145791 | 63.40145791 | 16.11156445 | 16.11156445 | — | — |
| SLICE | Y | PASS | 7.1459713322e-05 | 7.1459713318e-05 | 63.36861871 | 63.36861871 | 16.12858005 | 16.12858005 | — | — |
| LOW_MEM | X | PASS | 6.8349627967e-05 | 6.8349627957e-05 | 63.40145791 | 63.40145791 | 16.11156445 | 16.11156445 | — | — |
| LOW_MEM | Y | PASS | 7.1459713322e-05 | 7.1459713318e-05 | 63.36861871 | 63.36861871 | 16.12858005 | 16.12858005 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam barton5 4 -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_barton5_16\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam barton5 4 -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_barton5_16\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam barton5 4 -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_barton5_16\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam barton5 4 -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_gaussian_barton5_16\adda_low_mem_double
```


### 13. core_dipole_ellipsoid12 — Dipole source with non-coincident center and vector orientation; no angular matrices/Cpr.

**Catégorie :** `illumination.dipole`  
**Configuration :** `-grid 12 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 2.1420515744e-05 | 2.1420515744e-05 | 416.0176329 | 416.0176329 | 408.3979215 | 408.3979215 | — | — |
| FULL | Y | PASS | 2.1797495891e-05 | 2.1797495891e-05 | 418.0125127 | 418.0125127 | 410.3753164 | 410.3753164 | — | — |
| SLICE | X | PASS | 2.1420515744e-05 | 2.1420515744e-05 | 416.0176329 | 416.0176329 | 408.3979215 | 408.3979215 | — | — |
| SLICE | Y | PASS | 2.1797495891e-05 | 2.1797495891e-05 | 418.0125127 | 418.0125127 | 410.3753164 | 410.3753164 | — | — |
| LOW_MEM | X | PASS | 2.1420515744e-05 | 2.1420515744e-05 | 416.0176329 | 416.0176329 | 408.3979215 | 408.3979215 | — | — |
| LOW_MEM | Y | PASS | 2.1797495891e-05 | 2.1797495891e-05 | 418.0125127 | 418.0125127 | 410.3753164 | 410.3753164 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_dipole_ellipsoid12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_dipole_ellipsoid12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_dipole_ellipsoid12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_dipole_ellipsoid12\adda_low_mem_double
```


### 14. core_multimaterial_import_coated — Imported coated.geom has Nmat=2; supply two complex refractive indices.

**Catégorie :** `geometry.materials.import`  
**Configuration :** `-shape read tests/2exec/coated.geom -m 1.5 0.1 1.25 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.7410587389e-05 | 7.7410587387e-05 | 114.5573304 | 114.5573304 | 32.45613064 | 32.45613064 | — | — |
| FULL | Y | PASS | 7.9666586822e-05 | 7.9666586821e-05 | 114.972484 | 114.972484 | 32.43211334 | 32.43211334 | — | — |
| SLICE | X | PASS | 7.7410587389e-05 | 7.7410587387e-05 | 114.5573304 | 114.5573304 | 32.45613064 | 32.45613064 | — | — |
| SLICE | Y | PASS | 7.9666586822e-05 | 7.9666586821e-05 | 114.972484 | 114.972484 | 32.43211334 | 32.43211334 | — | — |
| LOW_MEM | X | PASS | 7.7410587389e-05 | 7.7410587387e-05 | 114.5573304 | 114.5573304 | 32.45613064 | 32.45613064 | — | — |
| LOW_MEM | Y | PASS | 7.9666586822e-05 | 7.9666586821e-05 | 114.972484 | 114.972484 | 32.43211334 | 32.43211334 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\coated.geom -m 1.5 0.1 1.25 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_multimaterial_import_coated\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\coated.geom -m 1.5 0.1 1.25 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_multimaterial_import_coated\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\coated.geom -m 1.5 0.1 1.25 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_multimaterial_import_coated\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\coated.geom -m 1.5 0.1 1.25 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_multimaterial_import_coated\adda_low_mem_double
```


### 15. core_anisotropic_sphere12 — Diagonal anisotropy -anisotr and three complex indices; no -pol cldr/-rect_dip.

**Catégorie :** `material.anisotropy`  
**Configuration :** `-grid 12 -shape sphere -m 1.45 0.03 1.5 0.01 1.55 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -anisotr`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.2516002064e-06 | 1.2516002064e-06 | 38.41185829 | 38.41185829 | 4.973217645 | 4.973217645 | — | — |
| FULL | Y | PASS | 3.6398452722e-06 | 3.6398452721e-06 | 44.72597588 | 44.72597588 | 2.133759765 | 2.133759765 | — | — |
| SLICE | X | PASS | 1.2516002064e-06 | 1.2516002064e-06 | 38.41185829 | 38.41185829 | 4.973217645 | 4.973217645 | — | — |
| SLICE | Y | PASS | 3.6398452722e-06 | 3.6398452721e-06 | 44.72597588 | 44.72597588 | 2.133759765 | 2.133759765 | — | — |
| LOW_MEM | X | PASS | 1.2516002064e-06 | 1.2516002064e-06 | 38.41185829 | 38.41185829 | 4.973217645 | 4.973217645 | — | — |
| LOW_MEM | Y | PASS | 3.6398452722e-06 | 3.6398452721e-06 | 44.72597588 | 44.72597588 | 2.133759765 | 2.133759765 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.45 0.03 1.5 0.01 1.55 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -anisotr -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_anisotropic_sphere12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.45 0.03 1.5 0.01 1.55 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -anisotr -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_anisotropic_sphere12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.45 0.03 1.5 0.01 1.55 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -anisotr -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_anisotropic_sphere12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.45 0.03 1.5 0.01 1.55 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -anisotr -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_anisotropic_sphere12\adda_low_mem_double
```


### 16. core_read_ddscat7 — Real DDSCAT v7 fixture accepted by src/param.c -shape read, not a synthetic shape.

**Catégorie :** `geometry.import.ddscat`  
**Configuration :** `-shape read tests/2exec/ell_ddscat7.dat -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.2158784412e-05 | 5.2158784412e-05 | 13.22177723 | 13.22177723 | 4.220835935 | 4.220835935 | — | — |
| FULL | Y | PASS | 8.2780220176e-05 | 8.2780220176e-05 | 9.030135399 | 9.030135399 | 3.519482265 | 3.519482265 | — | — |
| SLICE | X | PASS | 5.2158784412e-05 | 5.2158784412e-05 | 13.22177723 | 13.22177723 | 4.220835935 | 4.220835935 | — | — |
| SLICE | Y | PASS | 8.2780220176e-05 | 8.2780220176e-05 | 9.030135399 | 9.030135399 | 3.519482265 | 3.519482265 | — | — |
| LOW_MEM | X | PASS | 5.2158784412e-05 | 5.2158784412e-05 | 13.22177723 | 13.22177723 | 4.220835935 | 4.220835935 | — | — |
| LOW_MEM | Y | PASS | 8.2780220176e-05 | 8.2780220176e-05 | 9.030135399 | 9.030135399 | 3.519482265 | 3.519482265 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ell_ddscat7.dat -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_read_ddscat7\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ell_ddscat7.dat -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_read_ddscat7\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ell_ddscat7.dat -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_read_ddscat7\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -shape read E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\ell_ddscat7.dat -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_read_ddscat7\adda_low_mem_double
```


### 17. core_fcd_sphere12 — Filtered Coupled Dipoles, may execute CPU fallback if CUDA lacks FCD spatial Green.

**Catégorie :** `interaction.fcd`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 4.9990719182e-06 | 4.9990719182e-06 | 51.78318966 | 51.78318966 | 16.0923979 | 16.0923979 | — | — |
| FULL | Y | PASS | 4.9990719182e-06 | 4.9990719182e-06 | 51.78318966 | 51.78318966 | 16.0923979 | 16.0923979 | — | — |
| SLICE | X | PASS | 4.9990719182e-06 | 4.9990719182e-06 | 51.78318966 | 51.78318966 | 16.0923979 | 16.0923979 | — | — |
| SLICE | Y | PASS | 4.9990719182e-06 | 4.9990719182e-06 | 51.78318966 | 51.78318966 | 16.0923979 | 16.0923979 | — | — |
| LOW_MEM | X | PASS | 4.9990719182e-06 | 4.9990719182e-06 | 51.78318966 | 51.78318966 | 16.0923979 | 16.0923979 | — | — |
| LOW_MEM | Y | PASS | 4.9990719182e-06 | 4.9990719182e-06 | 51.78318966 | 51.78318966 | 16.0923979 | 16.0923979 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_fcd_sphere12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_fcd_sphere12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_fcd_sphere12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_fcd_sphere12\adda_low_mem_double
```


### 18. core_igtso_sphere12 — Second-order IGT interaction and polarizability.

**Catégorie :** `interaction.igt_so`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int igt_so -pol igt_so -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 3.2466657658e-06 | 3.2466657657e-06 | 50.96662199 | 50.96662199 | 15.67219172 | 15.67219172 | — | — |
| FULL | Y | PASS | 3.2466657657e-06 | 3.2466657657e-06 | 50.96662199 | 50.96662199 | 15.67219172 | 15.67219172 | — | — |
| SLICE | X | PASS | 3.2466657658e-06 | 3.2466657657e-06 | 50.96662199 | 50.96662199 | 15.67219172 | 15.67219172 | — | — |
| SLICE | Y | PASS | 3.2466657657e-06 | 3.2466657657e-06 | 50.96662199 | 50.96662199 | 15.67219172 | 15.67219172 | — | — |
| LOW_MEM | X | PASS | 3.2466657658e-06 | 3.2466657657e-06 | 50.96662199 | 50.96662199 | 15.67219172 | 15.67219172 | — | — |
| LOW_MEM | Y | PASS | 3.2466657657e-06 | 3.2466657657e-06 | 50.96662199 | 50.96662199 | 15.67219172 | 15.67219172 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int igt_so -pol igt_so -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_igtso_sphere12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int igt_so -pol igt_so -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_igtso_sphere12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int igt_so -pol igt_so -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_igtso_sphere12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int igt_so -pol igt_so -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_igtso_sphere12\adda_low_mem_double
```


### 19. core_bicgstab4_16 — BiCGStab(l=4), supported by src/param.c and documented GPU-resident L vectors.

**Catégorie :** `solver.bicgstab4`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab4 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :** commande non archivée
- **CUDA monolithique FULL :** SKIP (aucune commande exécutée)
- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 20. core_gpbicgstab2_16 — GPBiCGSTAB(2), actual ADDA solver option.

**Catégorie :** `solver.gpbicgstab2`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter gpbicgstab2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :** commande non archivée
- **CUDA monolithique FULL :** SKIP (aucune commande exécutée)
- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 21. core_qmr2_12 — Second QMR algorithm, source-supported solver.

**Catégorie :** `solver.qmr2`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.3635198481e-05 | 8.3635198481e-05 | 51.42225881 | 51.42225881 | 15.8373976 | 15.8373976 | — | — |
| FULL | Y | PASS | 8.3635198481e-05 | 8.3635198481e-05 | 51.42225881 | 51.42225881 | 15.8373976 | 15.8373976 | — | — |
| SLICE | X | PASS | 8.3635198481e-05 | 8.3635198481e-05 | 51.42225881 | 51.42225881 | 15.8373976 | 15.8373976 | — | — |
| SLICE | Y | PASS | 8.3635198481e-05 | 8.3635198481e-05 | 51.42225881 | 51.42225881 | 15.8373976 | 15.8373976 | — | — |
| LOW_MEM | X | PASS | 8.3635198481e-05 | 8.3635198481e-05 | 51.42225881 | 51.42225881 | 15.8373976 | 15.8373976 | — | — |
| LOW_MEM | Y | PASS | 8.3635198481e-05 | 8.3635198481e-05 | 51.42225881 | 51.42225881 | 15.8373976 | 15.8373976 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_qmr2_12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_qmr2_12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_qmr2_12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr2 -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_qmr2_12\adda_low_mem_double
```


### 22. core_force_ellipsoid12 — Finite force vectors on nonspherical object; no Cpr on Gaussian/dipole beams.

**Catégorie :** `radiation_force`  
**Configuration :** `-grid 12 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 2.4370572787e-06 | 2.4370572787e-06 | 55.98183342 | 55.98183342 | 17.63056203 | 17.63056203 | — | — |
| FULL | Y | PASS | 7.7766578564e-05 | 7.7766578564e-05 | 48.93791788 | 48.93791788 | 15.82133557 | 15.82133557 | — | — |
| SLICE | X | PASS | 2.4370572787e-06 | 2.4370572787e-06 | 55.98183342 | 55.98183342 | 17.63056203 | 17.63056203 | — | — |
| SLICE | Y | PASS | 7.7766578564e-05 | 7.7766578564e-05 | 48.93791788 | 48.93791788 | 15.82133557 | 15.82133557 | — | — |
| LOW_MEM | X | PASS | 2.4370572787e-06 | 2.4370572787e-06 | 55.98183342 | 55.98183342 | 17.63056203 | 17.63056203 | — | — |
| LOW_MEM | Y | PASS | 7.7766578564e-05 | 7.7766578564e-05 | 48.93791788 | 48.93791788 | 15.82133557 | 15.82133557 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_force_ellipsoid12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_force_ellipsoid12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_force_ellipsoid12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_force_ellipsoid12\adda_low_mem_double
```


### 23. core_non_reduced_sphere12 — Fourier-space non-reduced Green tensor, no distributed-MPI assumptions.

**Catégorie :** `fft.non_reduced`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -no_reduced_fft`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.36250316e-06 | 5.3625031601e-06 | 51.42263672 | 51.42263672 | 15.83733985 | 15.83733985 | — | — |
| FULL | Y | PASS | 5.3625031601e-06 | 5.3625031601e-06 | 51.42263672 | 51.42263672 | 15.83733985 | 15.83733985 | — | — |
| SLICE | X | PASS | 5.36250316e-06 | 5.3625031601e-06 | 51.42263672 | 51.42263672 | 15.83733985 | 15.83733985 | — | — |
| SLICE | Y | PASS | 5.3625031601e-06 | 5.3625031601e-06 | 51.42263672 | 51.42263672 | 15.83733985 | 15.83733985 | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **LOW_MEM :** CUDA: CUDA LOW_MEM explicitly requires reduced FFT symmetry; -no_reduced_fft is unsupported; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -no_reduced_fft -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_non_reduced_sphere12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -no_reduced_fft -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_non_reduced_sphere12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -no_reduced_fft -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_non_reduced_sphere12\adda_cuda_slice
```

- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 24. core_coated_analytic16 — Analytic coated two-domain sphere cross-check against imported coated geometry.

**Catégorie :** `geometry.materials.analytic`  
**Configuration :** `-grid 16 -shape coated 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.4841608614e-05 | 1.4841608615e-05 | 116.4414571 | 116.4414571 | 31.80030725 | 31.80030725 | — | — |
| FULL | Y | PASS | 1.4841608607e-05 | 1.4841608615e-05 | 116.4414571 | 116.4414571 | 31.80030725 | 31.80030725 | — | — |
| SLICE | X | PASS | 1.4841608614e-05 | 1.4841608613e-05 | 116.4414571 | 116.4414571 | 31.80030725 | 31.80030725 | — | — |
| SLICE | Y | PASS | 1.4841608607e-05 | 1.4841608614e-05 | 116.4414571 | 116.4414571 | 31.80030725 | 31.80030725 | — | — |
| LOW_MEM | X | PASS | 1.4841608614e-05 | 1.4841608613e-05 | 116.4414571 | 116.4414571 | 31.80030725 | 31.80030725 | — | — |
| LOW_MEM | Y | PASS | 1.4841608607e-05 | 1.4841608614e-05 | 116.4414571 | 116.4414571 | 31.80030725 | 31.80030725 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape coated 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_coated_analytic16\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape coated 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_coated_analytic16\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape coated 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_coated_analytic16\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape coated 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_coated_analytic16\adda_low_mem_double
```


### 25. core_scat_fin_sphere16 — Finite-voxel scattering prescription option -scat fin.

**Catégorie :** `scattering.prescription`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -scat fin`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.8426143001e-05 | 5.8426142627e-05 | 116.9864595 | 116.9864595 | 34.92499499 | 34.92499499 | — | — |
| FULL | Y | PASS | 5.8426143e-05 | 5.842614263e-05 | 116.9864595 | 116.9864595 | 34.92499499 | 34.92499499 | — | — |
| SLICE | X | PASS | 5.8426143001e-05 | 5.8426142634e-05 | 116.9864595 | 116.9864595 | 34.92499499 | 34.92499499 | — | — |
| SLICE | Y | PASS | 5.8426143e-05 | 5.8426142632e-05 | 116.9864595 | 116.9864595 | 34.92499499 | 34.92499499 | — | — |
| LOW_MEM | X | PASS | 5.8426143001e-05 | 5.8426142634e-05 | 116.9864595 | 116.9864595 | 34.92499499 | 34.92499499 | — | — |
| LOW_MEM | Y | PASS | 5.8426143e-05 | 5.8426142632e-05 | 116.9864595 | 116.9864595 | 34.92499499 | 34.92499499 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -scat fin -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_scat_fin_sphere16\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -scat fin -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_scat_fin_sphere16\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -scat fin -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_scat_fin_sphere16\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -scat fin -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\core_scat_fin_sphere16\adda_low_mem_double
```


### 26. full_sphere48_scattergrid — 48-grid sphere with Csca integration and full scattering observables. ADDA -store_scat_grid writes only ampl_scatgrid/mueller_scatgrid, not ordinary ampl/mueller.

**Catégorie :** `performance.large_scattering`  
**Configuration :** `-grid 48 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -store_scat_grid -scat_grid_inp tests/2exec/sp.dat -Csca -alldir_inp tests/2exec/adp.dat`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.5396020849e-05 | 8.5396020798e-05 | 779.6597722 | 779.6597722 | 387.0084426 | 387.0084426 | 1010.29692 | 1010.29692 |
| FULL | Y | PASS | 8.5396020783e-05 | 8.5396020798e-05 | 779.6597722 | 779.6597722 | 387.0084426 | 387.0084426 | 993.2309974 | 993.2309974 |
| SLICE | X | PASS | 8.5396020849e-05 | 8.53960208e-05 | 779.6597722 | 779.6597722 | 387.0084426 | 387.0084426 | 1010.29692 | 1010.29692 |
| SLICE | Y | PASS | 8.5396020783e-05 | 8.5396020799e-05 | 779.6597722 | 779.6597722 | 387.0084426 | 387.0084426 | 993.2309974 | 993.2309974 |
| LOW_MEM | X | PASS | 8.5396020849e-05 | 8.5396020798e-05 | 779.6597722 | 779.6597722 | 387.0084426 | 387.0084426 | 1010.29692 | 1010.29692 |
| LOW_MEM | Y | PASS | 8.5396020783e-05 | 8.5396020803e-05 | 779.6597722 | 779.6597722 | 387.0084426 | 387.0084426 | 993.2309974 | 993.2309974 |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 48 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_sphere48_scattergrid\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 48 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_sphere48_scattergrid\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 48 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_sphere48_scattergrid\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 48 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -store_scat_grid -scat_grid_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\sp.dat -Csca -alldir_inp E:\msna6\test_chat_on_steroid\adda-cuda\tests\2exec\adp.dat -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_sphere48_scattergrid\adda_low_mem_double
```


### 27. full_ellipsoid48_fields — Large oblique anisometric shape with all per-dipole complex fields.

**Catégorie :** `performance.large_fields`  
**Configuration :** `-grid 48 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -prop 1 2 3 -store_int_field -store_dip_pol`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4311996307e-05 | 8.4311996307e-05 | 707.7457468 | 707.7457468 | 357.9815269 | 357.9815269 | — | — |
| FULL | Y | PASS | 7.5065296702e-05 | 7.5065296702e-05 | 706.5042876 | 706.5042876 | 355.5705009 | 355.5705009 | — | — |
| SLICE | X | PASS | 8.4311996307e-05 | 8.4311996307e-05 | 707.7457468 | 707.7457468 | 357.9815269 | 357.9815269 | — | — |
| SLICE | Y | PASS | 7.5065296702e-05 | 7.5065296702e-05 | 706.5042876 | 706.5042876 | 355.5705009 | 355.5705009 | — | — |
| LOW_MEM | X | PASS | 8.4311996307e-05 | 8.4311996307e-05 | 707.7457468 | 707.7457468 | 357.9815269 | 357.9815269 | — | — |
| LOW_MEM | Y | PASS | 7.5065296702e-05 | 7.5065296702e-05 | 706.5042876 | 706.5042876 | 355.5705009 | 355.5705009 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 48 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -prop 1 2 3 -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_ellipsoid48_fields\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 48 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -prop 1 2 3 -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_ellipsoid48_fields\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 48 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -prop 1 2 3 -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_ellipsoid48_fields\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 48 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -prop 1 2 3 -store_int_field -store_dip_pol -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_ellipsoid48_fields\adda_low_mem_double
```


### 28. full_bicgstab8_20 — BiCGStab(l=8), high-order L buffers and solver residuals.

**Catégorie :** `solver.bicgstab8`  
**Configuration :** `-grid 20 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab8 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :** commande non archivée
- **CUDA monolithique FULL :** SKIP (aucune commande exécutée)
- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 29. full_bicgstab12_16 — BiCGStab(l=12), high-order L buffers and numerical stability.

**Catégorie :** `solver.bicgstab12`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab12 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :** commande non archivée
- **CUDA monolithique FULL :** SKIP (aucune commande exécutée)
- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 30. full_gpbicgstab4_20 — GPBiCGStab(l=4) solver, documented in src/param.c.

**Catégorie :** `solver.gpbicgstab4`  
**Configuration :** `-grid 20 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter gpbicgstab4 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :** commande non archivée
- **CUDA monolithique FULL :** SKIP (aucune commande exécutée)
- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 31. full_bicg_12 — Classic BiCG solver branch with complex residual history.

**Catégorie :** `solver.bicg`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicg -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 3.938661873e-05 | 3.938661873e-05 | 51.42279793 | 51.42279793 | 15.83742036 | 15.83742036 | — | — |
| FULL | Y | PASS | 3.938661873e-05 | 3.938661873e-05 | 51.42279793 | 51.42279793 | 15.83742036 | 15.83742036 | — | — |
| SLICE | X | PASS | 3.938661873e-05 | 3.938661873e-05 | 51.42279793 | 51.42279793 | 15.83742036 | 15.83742036 | — | — |
| SLICE | Y | PASS | 3.938661873e-05 | 3.938661873e-05 | 51.42279793 | 51.42279793 | 15.83742036 | 15.83742036 | — | — |
| LOW_MEM | X | PASS | 3.938661873e-05 | 3.938661873e-05 | 51.42279793 | 51.42279793 | 15.83742036 | 15.83742036 | — | — |
| LOW_MEM | Y | PASS | 3.938661873e-05 | 3.938661873e-05 | 51.42279793 | 51.42279793 | 15.83742036 | 15.83742036 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicg -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_bicg_12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicg -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_bicg_12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicg -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_bicg_12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicg -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_bicg_12\adda_low_mem_double
```


### 32. full_cgnr_12 — Conjugate Gradient on Normal Residual equations, symmetric default FFT.

**Catégorie :** `solver.cgnr`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter cgnr -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.689634806e-05 | 7.689634806e-05 | 51.42239391 | 51.42239391 | 15.83727126 | 15.83727126 | — | — |
| FULL | Y | PASS | 7.689634806e-05 | 7.689634806e-05 | 51.42239391 | 51.42239391 | 15.83727126 | 15.83727126 | — | — |
| SLICE | X | PASS | 7.689634806e-05 | 7.689634806e-05 | 51.42239391 | 51.42239391 | 15.83727126 | 15.83727126 | — | — |
| SLICE | Y | PASS | 7.689634806e-05 | 7.689634806e-05 | 51.42239391 | 51.42239391 | 15.83727126 | 15.83727126 | — | — |
| LOW_MEM | X | PASS | 7.689634806e-05 | 7.689634806e-05 | 51.42239391 | 51.42239391 | 15.83727126 | 15.83727126 | — | — |
| LOW_MEM | Y | PASS | 7.689634806e-05 | 7.689634806e-05 | 51.42239391 | 51.42239391 | 15.83727126 | 15.83727126 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter cgnr -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_cgnr_12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter cgnr -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_cgnr_12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter cgnr -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_cgnr_12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter cgnr -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_cgnr_12\adda_low_mem_double
```


### 33. full_csym_12 — Complex-symmetric method on free-space symmetric Green.

**Catégorie :** `solver.csym`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter csym -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.4950447095e-05 | 7.4950447095e-05 | 51.42314869 | 51.42314869 | 15.83756292 | 15.83756292 | — | — |
| FULL | Y | PASS | 7.4950447095e-05 | 7.4950447095e-05 | 51.42314869 | 51.42314869 | 15.83756292 | 15.83756292 | — | — |
| SLICE | X | PASS | 7.4950447095e-05 | 7.4950447095e-05 | 51.42314869 | 51.42314869 | 15.83756292 | 15.83756292 | — | — |
| SLICE | Y | PASS | 7.4950447095e-05 | 7.4950447095e-05 | 51.42314869 | 51.42314869 | 15.83756292 | 15.83756292 | — | — |
| LOW_MEM | X | PASS | 7.4950447095e-05 | 7.4950447095e-05 | 51.42314869 | 51.42314869 | 15.83756292 | 15.83756292 | — | — |
| LOW_MEM | Y | PASS | 7.4950447095e-05 | 7.4950447095e-05 | 51.42314869 | 51.42314869 | 15.83756292 | 15.83756292 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter csym -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_csym_12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter csym -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_csym_12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter csym -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_csym_12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter csym -int poi -pol ldr -sym no -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_csym_12\adda_low_mem_double
```


### 34. full_bicgstab2_alias_12 — Documented bicgstab2 alias for enhanced bcgs2.

**Catégorie :** `solver.bicgstab2`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :** commande non archivée
- **CUDA monolithique FULL :** SKIP (aucune commande exécutée)
- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 35. full_fcd_st_sphere16 — Static/long-wavelength filtered dipole interaction; GPU may fall back to CPU.

**Catégorie :** `interaction.fcd_st`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd_st -pol ldr -sym no -scat_matr both -ntheta 20`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.7498358891e-05 | 1.7498357662e-05 | 116.2527407 | 116.2527407 | 35.09128061 | 35.09128061 | — | — |
| FULL | Y | PASS | 1.7498358906e-05 | 1.7498357669e-05 | 116.2527407 | 116.2527407 | 35.09128061 | 35.09128061 | — | — |
| SLICE | X | PASS | 1.7498358891e-05 | 1.7498357664e-05 | 116.2527407 | 116.2527407 | 35.09128061 | 35.09128061 | — | — |
| SLICE | Y | PASS | 1.7498358906e-05 | 1.7498357664e-05 | 116.2527407 | 116.2527407 | 35.09128061 | 35.09128061 | — | — |
| LOW_MEM | X | PASS | 1.7498358891e-05 | 1.7498357664e-05 | 116.2527407 | 116.2527407 | 35.09128061 | 35.09128061 | — | — |
| LOW_MEM | Y | PASS | 1.7498358906e-05 | 1.7498357664e-05 | 116.2527407 | 116.2527407 | 35.09128061 | 35.09128061 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd_st -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_fcd_st_sphere16\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd_st -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_fcd_st_sphere16\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd_st -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_fcd_st_sphere16\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd_st -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_fcd_st_sphere16\adda_low_mem_double
```


### 36. full_nloc_sphere12 — Non-local Gaussian Green interaction -int nloc 0.1; requires supported backend.

**Catégorie :** `interaction.nloc`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc 0.1 -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.4585437015e-06 | 1.4585437015e-06 | 14.54138005 | 14.54138005 | 14.2409983 | 14.2409983 | — | — |
| FULL | Y | PASS | 1.4585437015e-06 | 1.4585437015e-06 | 14.54138005 | 14.54138005 | 14.2409983 | 14.2409983 | — | — |
| SLICE | X | PASS | 1.4585437015e-06 | 1.4585437015e-06 | 14.54138005 | 14.54138005 | 14.2409983 | 14.2409983 | — | — |
| SLICE | Y | PASS | 1.4585437015e-06 | 1.4585437015e-06 | 14.54138005 | 14.54138005 | 14.2409983 | 14.2409983 | — | — |
| LOW_MEM | X | PASS | 1.4585437015e-06 | 1.4585437015e-06 | 14.54138005 | 14.54138005 | 14.2409983 | 14.2409983 | — | — |
| LOW_MEM | Y | PASS | 1.4585437015e-06 | 1.4585437015e-06 | 14.54138005 | 14.54138005 | 14.2409983 | 14.2409983 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_sphere12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_sphere12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_sphere12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_sphere12\adda_low_mem_double
```


### 37. full_nloc_av_sphere12 — Voxel-averaged non-local interaction with Gaussian width 0.1 um.

**Catégorie :** `interaction.nloc_av`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc_av 0.1 -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.2094768593e-06 | 1.2094768593e-06 | 13.66223428 | 13.66223428 | 13.3800212 | 13.3800212 | — | — |
| FULL | Y | PASS | 1.2094768593e-06 | 1.2094768593e-06 | 13.66223428 | 13.66223428 | 13.3800212 | 13.3800212 | — | — |
| SLICE | X | PASS | 1.2094768593e-06 | 1.2094768593e-06 | 13.66223428 | 13.66223428 | 13.3800212 | 13.3800212 | — | — |
| SLICE | Y | PASS | 1.2094768593e-06 | 1.2094768593e-06 | 13.66223428 | 13.66223428 | 13.3800212 | 13.3800212 | — | — |
| LOW_MEM | X | PASS | 1.2094768593e-06 | 1.2094768593e-06 | 13.66223428 | 13.66223428 | 13.3800212 | 13.3800212 | — | — |
| LOW_MEM | Y | PASS | 1.2094768593e-06 | 1.2094768593e-06 | 13.66223428 | 13.66223428 | 13.3800212 | 13.3800212 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc_av 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_av_sphere12\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc_av 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_av_sphere12\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc_av 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_av_sphere12\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc_av 0.1 -pol ldr -sym no -scat_matr both -ntheta 16 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_nloc_av_sphere12\adda_low_mem_double
```


### 38. full_surface_img_sphere8 — Image-dipole surface reflection; no radiation-force option with -surf. Illumination from above (negative z): required for -surf 4 inf by GenerateB.c.

**Catégorie :** `substrate.reflection.img`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -prop 0 0 -1 -surf 4 inf -int_surf img`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.8649907785e-05 | 7.8649907785e-05 | 31.39452564 | 31.39452564 | 10.92758197 | 10.92758197 | — | — |
| FULL | Y | PASS | 7.8649907785e-05 | 7.8649907785e-05 | 31.39452564 | 31.39452564 | 10.92758197 | 10.92758197 | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **SLICE :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced ; **LOW_MEM :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -prop 0 0 -1 -surf 4 inf -int_surf img -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_surface_img_sphere8\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -prop 0 0 -1 -surf 4 inf -int_surf img -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_surface_img_sphere8\adda_cuda
```

- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 39. full_surface_som_sphere8 — Sommerfeld surface integral with finite-index substrate, potentially slow.

**Catégorie :** `substrate.reflection.som`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -surf 4 2 0 -int_surf som`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.1540311754e-05 | 8.1540311754e-05 | 11.61041346 | 11.61041346 | 4.4656814 | 4.4656814 | — | — |
| FULL | Y | PASS | 8.1540311754e-05 | 8.1540311754e-05 | 11.61041346 | 11.61041346 | 4.4656814 | 4.4656814 | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **SLICE :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced ; **LOW_MEM :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -surf 4 2 0 -int_surf som -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_surface_som_sphere8\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -surf 4 2 0 -int_surf som -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_surface_som_sphere8\adda_cuda
```

- **CUDA monolithique SLICE :** SKIP (aucune commande exécutée)
- **CUDA monolithique LOW_MEM :** SKIP (aucune commande exécutée)

### 40. full_besselCS_sphere8 — Fortran-conditional Bessel beam; skip if either binary is NO_FORTRAN.

**Catégorie :** `illumination.bessel`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam besselCS 0 15 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 9.0392288738e-05 | 9.0392288738e-05 | 11.92193498 | 11.92193498 | 4.513141417 | 4.513141417 | — | — |
| FULL | Y | PASS | 9.0392288738e-05 | 9.0392288738e-05 | 11.92193498 | 11.92193498 | 4.513141417 | 4.513141417 | — | — |
| SLICE | X | PASS | 9.0392288738e-05 | 9.0392288738e-05 | 11.92193498 | 11.92193498 | 4.513141417 | 4.513141417 | — | — |
| SLICE | Y | PASS | 9.0392288738e-05 | 9.0392288738e-05 | 11.92193498 | 11.92193498 | 4.513141417 | 4.513141417 | — | — |
| LOW_MEM | X | PASS | 9.0392288738e-05 | 9.0392288738e-05 | 11.92193498 | 11.92193498 | 4.513141417 | 4.513141417 | — | — |
| LOW_MEM | Y | PASS | 9.0392288738e-05 | 9.0392288738e-05 | 11.92193498 | 11.92193498 | 4.513141417 | 4.513141417 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam besselCS 0 15 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_besselCS_sphere8\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam besselCS 0 15 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_besselCS_sphere8\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam besselCS 0 15 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_besselCS_sphere8\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam besselCS 0 15 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_besselCS_sphere8\adda_low_mem_double
```


### 41. full_multi_domain_bicoated16 — Two coated spheres with two complex material indices.

**Catégorie :** `geometry.materials.multidomain`  
**Configuration :** `-grid 16 -shape bicoated 1.1 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 4.0154285103e-05 | 4.0154285103e-05 | 196.8277963 | 196.8277963 | 63.07687722 | 63.07687722 | — | — |
| FULL | Y | PASS | 4.0154285103e-05 | 4.0154285103e-05 | 196.8277963 | 196.8277963 | 63.07687722 | 63.07687722 | — | — |
| SLICE | X | PASS | 4.0154285103e-05 | 4.0154285103e-05 | 196.8277963 | 196.8277963 | 63.07687722 | 63.07687722 | — | — |
| SLICE | Y | PASS | 4.0154285103e-05 | 4.0154285103e-05 | 196.8277963 | 196.8277963 | 63.07687722 | 63.07687722 | — | — |
| LOW_MEM | X | PASS | 4.0154285103e-05 | 4.0154285103e-05 | 196.8277963 | 196.8277963 | 63.07687722 | 63.07687722 | — | — |
| LOW_MEM | Y | PASS | 4.0154285103e-05 | 4.0154285103e-05 | 196.8277963 | 196.8277963 | 63.07687722 | 63.07687722 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape bicoated 1.1 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_multi_domain_bicoated16\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape bicoated 1.1 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_multi_domain_bicoated16\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape bicoated 1.1 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_multi_domain_bicoated16\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape bicoated 1.1 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_multi_domain_bicoated16\adda_low_mem_double
```


### 42. full_dipole_nonsphere24 — Larger free-space point-dipole test; no angle-resolved matrices or Cpr.

**Catégorie :** `illumination.dipole.large`  
**Configuration :** `-grid 24 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.8309656098e-05 | 8.8309656098e-05 | 575.0107406 | 575.0107406 | 551.480135 | 551.480135 | — | — |
| FULL | Y | PASS | 7.9214946911e-05 | 7.9214946911e-05 | 552.9257966 | 552.9257966 | 529.429871 | 529.429871 | — | — |
| SLICE | X | PASS | 8.8309656098e-05 | 8.8309656098e-05 | 575.0107406 | 575.0107406 | 551.480135 | 551.480135 | — | — |
| SLICE | Y | PASS | 7.9214946911e-05 | 7.9214946911e-05 | 552.9257966 | 552.9257966 | 529.429871 | 529.429871 | — | — |
| LOW_MEM | X | PASS | 8.8309656098e-05 | 8.8309656098e-05 | 575.0107406 | 575.0107406 | 551.480135 | 551.480135 | — | — |
| LOW_MEM | Y | PASS | 7.9214946911e-05 | 7.9214946911e-05 | 552.9257966 | 552.9257966 | 529.429871 | 529.429871 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 24 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_dipole_nonsphere24\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 24 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_dipole_nonsphere24\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 24 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_dipole_nonsphere24\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 24 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_dipole_nonsphere24\adda_low_mem_double
```


### 43. full_force_sphere16 — Higher-cost O(N?) voxel pair force sum; tests Cpr/Qpr and all RadForce rows.

**Catégorie :** `radiation_force.large`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.8426143001e-05 | 5.8426142627e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | — | — |
| FULL | Y | PASS | 5.8426143e-05 | 5.842614263e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | — | — |
| SLICE | X | PASS | 5.8426143001e-05 | 5.8426142634e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | — | — |
| SLICE | Y | PASS | 5.8426143e-05 | 5.8426142632e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | — | — |
| LOW_MEM | X | PASS | 5.8426143001e-05 | 5.8426142634e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | — | — |
| LOW_MEM | Y | PASS | 5.8426143e-05 | 5.8426142632e-05 | 116.9864595 | 116.9864595 | 34.79473643 | 34.79473643 | — | — |

**Lignes de commande réellement exécutées (FP64) :**

**OpenCL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_force_sphere16\ocl
```

**CUDA monolithique FULL :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_force_sphere16\adda_cuda
```

**CUDA monolithique SLICE :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_cuda_slice.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_force_sphere16\adda_cuda_slice
```

**CUDA monolithique LOW_MEM :**

```powershell
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_mono_fortran\bin\adda_low_mem_double.exe -grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115\full_force_sphere16\adda_low_mem_double
```


## Comparaisons détaillées — FP32

### 01. smoke_plane_sphere8_bcgs2 — Minimal free-space point interaction, two CrossSec files and residual log.

**Catégorie :** `geometry.illumination.solver`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4464316971e-07 | 8.4464125445e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.010339867 | — | — |
| FULL | Y | PASS | 8.4464316971e-07 | 8.4464370664e-07 | 13.02379255 | 13.02379949 | 5.010340707 | 5.010339672 | — | — |
| SLICE | X | PASS | 8.4464316971e-07 | 8.4463868944e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.01033998 | — | — |
| SLICE | Y | PASS | 8.4464316971e-07 | 8.4464018362e-07 | 13.02379255 | 13.02380249 | 5.010340707 | 5.010339434 | — | — |
| LOW_MEM | X | PASS | 8.4464316971e-07 | 8.4463868944e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.01033998 | — | — |
| LOW_MEM | Y | PASS | 8.4464316971e-07 | 8.4464018362e-07 | 13.02379255 | 13.02380249 | 5.010340707 | 5.010339434 | — | — |

### 02. smoke_plane_ellipsoid8_oblique — Oblique incident direction, ellipsoid and full scattering amplitudes/Mueller.

**Catégorie :** `geometry.orientation`  
**Configuration :** `-grid 8 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab -int poi -pol ldr -sym no -scat_matr both -ntheta 12 -prop 1 2 3`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.2022247059e-05 | 6.2022139952e-05 | 10.61873978 | 10.61874498 | 4.368656661 | 4.368657144 | — | — |
| FULL | Y | PASS | 3.6774608219e-05 | 3.6774664977e-05 | 11.05204295 | 11.05205579 | 4.458685791 | 4.458687777 | — | — |
| SLICE | X | PASS | 6.2022247059e-05 | 6.2022393142e-05 | 10.61873978 | 10.61874458 | 4.368656661 | 4.368657152 | — | — |
| SLICE | Y | PASS | 3.6774608219e-05 | 3.6774661104e-05 | 11.05204295 | 11.05205445 | 4.458685791 | 4.45868774 | — | — |
| LOW_MEM | X | PASS | 6.2022247059e-05 | 6.2022393142e-05 | 10.61873978 | 10.61874458 | 4.368656661 | 4.368657152 | — | — |
| LOW_MEM | Y | PASS | 3.6774608219e-05 | 3.6774661104e-05 | 11.05204295 | 11.05205445 | 4.458685791 | 4.45868774 | — | — |

### 03. smoke_qmr_sphere8_fields — QMR, all complex IntField-X/Y and DipPol-X/Y dipoles.

**Catégorie :** `solver.complex_fields`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr -int poi -pol ldr -sym no -scat_matr none -store_int_field -store_dip_pol`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.7847421966e-05 | 5.7847417764e-05 | 13.02377018 | 13.02377402 | 5.010295596 | 5.010294887 | — | — |
| FULL | Y | PASS | 5.7847421966e-05 | 5.7847271948e-05 | 13.02377018 | 13.02377253 | 5.010295596 | 5.010294603 | — | — |
| SLICE | X | PASS | 5.7847421966e-05 | 5.7847245582e-05 | 13.02377018 | 13.02377253 | 5.010295596 | 5.010294889 | — | — |
| SLICE | Y | PASS | 5.7847421966e-05 | 5.7847496073e-05 | 13.02377018 | 13.02377253 | 5.010295596 | 5.010294669 | — | — |
| LOW_MEM | X | PASS | 5.7847421966e-05 | 5.7847245582e-05 | 13.02377018 | 13.02377253 | 5.010295596 | 5.010294889 | — | — |
| LOW_MEM | Y | PASS | 5.7847421966e-05 | 5.7847496073e-05 | 13.02377018 | 13.02377253 | 5.010295596 | 5.010294669 | — | — |

### 04. smoke_plane_sphere8_csca — Checks Cext/Cabs/Csca and Mueller/amplitude using real whole-solid-angle fixture.

**Catégorie :** `integrated_scattering`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -Csca -alldir_inp tests/2exec/adp.dat`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4464316971e-07 | 8.4464125445e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.010339867 | 15.70292198 | 15.70292364 |
| FULL | Y | PASS | 8.4464316971e-07 | 8.4464370664e-07 | 13.02379255 | 13.02379949 | 5.010340707 | 5.010339672 | 14.14937709 | 14.1493752 |
| SLICE | X | PASS | 8.4464316971e-07 | 8.4463868944e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.01033998 | 15.70292198 | 15.7029238 |
| SLICE | Y | PASS | 8.4464316971e-07 | 8.4464018362e-07 | 13.02379255 | 13.02380249 | 5.010340707 | 5.010339434 | 14.14937709 | 14.14937533 |
| LOW_MEM | X | PASS | 8.4464316971e-07 | 8.4463868944e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.01033998 | 15.70292198 | 15.7029238 |
| LOW_MEM | Y | PASS | 8.4464316971e-07 | 8.4464018362e-07 | 13.02379255 | 13.02380249 | 5.010340707 | 5.010339434 | 14.14937709 | 14.14937533 |

### 05. smoke_plane_sphere8_force — Point-dipole radiation-force Cpr/Qpr and seven-column RadForce-X/Y.

**Catégorie :** `radiation_force`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4464316971e-07 | 8.4464125445e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.010339867 | — | — |
| FULL | Y | PASS | 8.4464316971e-07 | 8.4464370664e-07 | 13.02379255 | 13.02379949 | 5.010340707 | 5.010339672 | — | — |
| SLICE | X | PASS | 8.4464316971e-07 | 8.4463868944e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.01033998 | — | — |
| SLICE | Y | PASS | 8.4464316971e-07 | 8.4464018362e-07 | 13.02379255 | 13.02380249 | 5.010340707 | 5.010339434 | — | — |
| LOW_MEM | X | PASS | 8.4464316971e-07 | 8.4463868944e-07 | 13.02379255 | 13.023795 | 5.010340707 | 5.01033998 | — | — |
| LOW_MEM | Y | PASS | 8.4464316971e-07 | 8.4464018362e-07 | 13.02379255 | 13.02380249 | 5.010340707 | 5.010339434 | — | — |

### 06. smoke_gaussian_lminus8 — Gaussian L- illumination; beam width = 4 um, compare all complex components.

**Catégorie :** `illumination.gaussian`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam lminus 4 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.1191652314e-06 | 1.1191631717e-06 | 11.11009505 | 11.11009376 | 3.999301382 | 3.999300576 | — | — |
| FULL | Y | PASS | 1.1191652314e-06 | 1.1191597941e-06 | 11.11009505 | 11.11009326 | 3.999301382 | 3.999300367 | — | — |
| SLICE | X | PASS | 1.1191652314e-06 | 1.1191487491e-06 | 11.11009505 | 11.11009392 | 3.999301382 | 3.999300636 | — | — |
| SLICE | Y | PASS | 1.1191652314e-06 | 1.1191490618e-06 | 11.11009505 | 11.11009342 | 3.999301382 | 3.99930049 | — | — |
| LOW_MEM | X | PASS | 1.1191652314e-06 | 1.1191487491e-06 | 11.11009505 | 11.11009392 | 3.999301382 | 3.999300636 | — | — |
| LOW_MEM | Y | PASS | 1.1191652314e-06 | 1.1191490618e-06 | 11.11009505 | 11.11009342 | 3.999301382 | 3.99930049 | — | — |

### 07. smoke_dipole8 — Free-space point source: non-coincident beam center, no angular matrices or Cpr.

**Catégorie :** `illumination.dipole`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 4.9522992281e-06 | 4.9523096162e-06 | 5582.396521 | 5582.396559 | 5462.015932 | 5462.016732 | — | — |
| FULL | Y | PASS | 4.2382359815e-06 | 4.2382557338e-06 | 5351.174273 | 5351.174783 | 5234.172831 | 5234.173256 | — | — |
| SLICE | X | PASS | 4.9522992281e-06 | 4.952301714e-06 | 5582.396521 | 5582.396501 | 5462.015932 | 5462.016703 | — | — |
| SLICE | Y | PASS | 4.2382359815e-06 | 4.2382474743e-06 | 5351.174273 | 5351.174634 | 5234.172831 | 5234.173308 | — | — |
| LOW_MEM | X | PASS | 4.9522992281e-06 | 4.952301714e-06 | 5582.396521 | 5582.396501 | 5462.015932 | 5462.016703 | — | — |
| LOW_MEM | Y | PASS | 4.2382359815e-06 | 4.2382474743e-06 | 5351.174273 | 5351.174634 | 5234.172831 | 5234.173308 | — | — |

### 08. smoke_imported_ellipsoid — Real 8x4x12 particle import from tracked ADDA geometry.

**Catégorie :** `geometry.import`  
**Configuration :** `-shape read tests/2exec/ellipsoid.geom -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.7494878683e-07 | 6.7494623245e-07 | 9.78310741 | 9.78311078 | 4.384552282 | 4.384551604 | — | — |
| FULL | Y | PASS | 2.3470343521e-05 | 2.3470344904e-05 | 5.942415731 | 5.942417992 | 2.806603639 | 2.806603225 | — | — |
| SLICE | X | PASS | 6.7494878683e-07 | 6.7494537456e-07 | 9.78310741 | 9.783110031 | 4.384552282 | 4.384551602 | — | — |
| SLICE | Y | PASS | 2.3470343521e-05 | 2.3470354944e-05 | 5.942415731 | 5.942417992 | 2.806603639 | 2.806603139 | — | — |
| LOW_MEM | X | PASS | 6.7494878683e-07 | 6.7494537456e-07 | 9.78310741 | 9.783110031 | 4.384552282 | 4.384551602 | — | — |
| LOW_MEM | Y | PASS | 2.3470343521e-05 | 2.3470354944e-05 | 5.942415731 | 5.942417992 | 2.806603639 | 2.806603139 | — | — |

### 09. core_plane_sphere16_full_outputs — Combined Cext/Cabs/Csca, complex fields, Mueller and per-angle scattering grids. ADDA -store_scat_grid writes only ampl_scatgrid/mueller_scatgrid, not ordinary ampl/mueller.

**Catégorie :** `observable.coverage`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -store_beam -store_int_field -store_dip_pol -store_scat_grid -scat_grid_inp tests/2exec/sp.dat -Csca -alldir_inp tests/2exec/adp.dat`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.8426143001e-05 | 6.1183445758e-05 | 116.9864595 | 116.9863004 | 34.79473643 | 34.79459339 | 157.7577606 | 157.757828 |
| FULL | Y | PASS | 5.8426143e-05 | 5.9677003619e-05 | 116.9864595 | 116.9863483 | 34.79473643 | 34.79464762 | 157.5555227 | 157.5555886 |
| SLICE | X | PASS | 5.8426143001e-05 | 5.745641882e-05 | 116.9864595 | 116.9862764 | 34.79473643 | 34.79474292 | 157.7577606 | 157.757825 |
| SLICE | Y | PASS | 5.8426143e-05 | 5.8798972324e-05 | 116.9864595 | 116.9864442 | 34.79473643 | 34.79482256 | 157.5555227 | 157.5557039 |
| LOW_MEM | X | PASS | 5.8426143001e-05 | 5.745641882e-05 | 116.9864595 | 116.9862764 | 34.79473643 | 34.79474292 | 157.7577606 | 157.757825 |
| LOW_MEM | Y | PASS | 5.8426143e-05 | 5.8798972324e-05 | 116.9864595 | 116.9864442 | 34.79473643 | 34.79482256 | 157.5555227 | 157.5557039 |

### 10. core_plane_ellipsoid24_oblique — Non-symmetric oblique incidence on 24-grid ellipsoid.

**Catégorie :** `geometry.orientation`  
**Configuration :** `-grid 24 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 24 -prop 1 2 3`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.0092257007e-05 | 6.0091150579e-05 | 241.7000208 | 241.7002885 | 88.89056861 | 88.89058689 | — | — |
| FULL | Y | PASS | 5.0967827806e-05 | 5.0967537354e-05 | 238.9937519 | 238.9937028 | 87.58784606 | 87.58788085 | — | — |
| SLICE | X | PASS | 6.0092257007e-05 | 6.0089759986e-05 | 241.7000208 | 241.7002956 | 88.89056861 | 88.89058657 | — | — |
| SLICE | Y | PASS | 5.0967827806e-05 | 5.0969114782e-05 | 238.9937519 | 238.9936921 | 87.58784606 | 87.58788333 | — | — |
| LOW_MEM | X | PASS | 6.0092257007e-05 | 6.0092325323e-05 | 241.7000208 | 241.7003221 | 88.89056861 | 88.89058509 | — | — |
| LOW_MEM | Y | PASS | 5.0967827806e-05 | 5.0967536379e-05 | 238.9937519 | 238.9936706 | 87.58784606 | 87.58787954 | — | — |

### 11. core_gaussian_davis3_12 — Davis third-order Gaussian with oblique beam axis and displaced center.

**Catégorie :** `illumination.gaussian`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam davis3 4 -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.4402511735e-06 | 7.4402671516e-06 | 37.85510797 | 37.85511321 | 10.44090615 | 10.44090652 | — | — |
| FULL | Y | PASS | 5.7179307057e-06 | 5.717387737e-06 | 37.67920211 | 37.67921045 | 10.28936581 | 10.289369 | — | — |
| SLICE | X | PASS | 7.4402511735e-06 | 7.4402464525e-06 | 37.85510797 | 37.85511396 | 10.44090615 | 10.44090717 | — | — |
| SLICE | Y | PASS | 5.7179307057e-06 | 5.7169893034e-06 | 37.67920211 | 37.67921123 | 10.28936581 | 10.28936928 | — | — |
| LOW_MEM | X | PASS | 7.4402511735e-06 | 7.4401238232e-06 | 37.85510797 | 37.8551137 | 10.44090615 | 10.44090683 | — | — |
| LOW_MEM | Y | PASS | 5.7179307057e-06 | 5.7169575727e-06 | 37.67920211 | 37.67921057 | 10.28936581 | 10.28936886 | — | — |

### 12. core_gaussian_barton5_16 — Barton fifth-order Gaussian with off-axis illumination.

**Catégorie :** `illumination.gaussian`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -beam barton5 4 -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 6.8349627967e-05 | 6.7977363021e-05 | 63.40145791 | 63.40147065 | 16.11156445 | 16.11155623 | — | — |
| FULL | Y | PASS | 7.1459713322e-05 | 7.1909875145e-05 | 63.36861871 | 63.36862096 | 16.12858005 | 16.12856641 | — | — |
| SLICE | X | PASS | 6.8349627967e-05 | 6.8561144673e-05 | 63.40145791 | 63.40147834 | 16.11156445 | 16.11156477 | — | — |
| SLICE | Y | PASS | 7.1459713322e-05 | 7.1244251719e-05 | 63.36861871 | 63.36862733 | 16.12858005 | 16.12857375 | — | — |
| LOW_MEM | X | PASS | 6.8349627967e-05 | 6.8561144673e-05 | 63.40145791 | 63.40147834 | 16.11156445 | 16.11156477 | — | — |
| LOW_MEM | Y | PASS | 7.1459713322e-05 | 7.1244251719e-05 | 63.36861871 | 63.36862733 | 16.12858005 | 16.12857375 | — | — |

### 13. core_dipole_ellipsoid12 — Dipole source with non-coincident center and vector orientation; no angular matrices/Cpr.

**Catégorie :** `illumination.dipole`  
**Configuration :** `-grid 12 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center -0.35 0.12 0.55 -prop -1 2 1 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 2.1420515744e-05 | 2.1420328229e-05 | 416.0176329 | 416.017678 | 408.3979215 | 408.3978262 | — | — |
| FULL | Y | PASS | 2.1797495891e-05 | 2.1797692694e-05 | 418.0125127 | 418.0126209 | 410.3753164 | 410.3754515 | — | — |
| SLICE | X | PASS | 2.1420515744e-05 | 2.142030097e-05 | 416.0176329 | 416.0176274 | 408.3979215 | 408.397822 | — | — |
| SLICE | Y | PASS | 2.1797495891e-05 | 2.1797684815e-05 | 418.0125127 | 418.0125821 | 410.3753164 | 410.375443 | — | — |
| LOW_MEM | X | PASS | 2.1420515744e-05 | 2.1420361881e-05 | 416.0176329 | 416.0176806 | 408.3979215 | 408.3978296 | — | — |
| LOW_MEM | Y | PASS | 2.1797495891e-05 | 2.1797683345e-05 | 418.0125127 | 418.0125906 | 410.3753164 | 410.3754479 | — | — |

### 14. core_multimaterial_import_coated — Imported coated.geom has Nmat=2; supply two complex refractive indices.

**Catégorie :** `geometry.materials.import`  
**Configuration :** `-shape read tests/2exec/coated.geom -m 1.5 0.1 1.25 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.7410587389e-05 | 7.7411497021e-05 | 114.5573304 | 114.5573856 | 32.45613064 | 32.4561141 | — | — |
| FULL | Y | PASS | 7.9666586822e-05 | 7.9671390387e-05 | 114.972484 | 114.972675 | 32.43211334 | 32.43210195 | — | — |
| SLICE | X | PASS | 7.7410587389e-05 | 7.7418889102e-05 | 114.5573304 | 114.5573736 | 32.45613064 | 32.4561157 | — | — |
| SLICE | Y | PASS | 7.9666586822e-05 | 7.9653865945e-05 | 114.972484 | 114.972675 | 32.43211334 | 32.43210062 | — | — |
| LOW_MEM | X | PASS | 7.7410587389e-05 | 7.7418889102e-05 | 114.5573304 | 114.5573736 | 32.45613064 | 32.4561157 | — | — |
| LOW_MEM | Y | PASS | 7.9666586822e-05 | 7.9653865945e-05 | 114.972484 | 114.972675 | 32.43211334 | 32.43210062 | — | — |

### 15. core_anisotropic_sphere12 — Diagonal anisotropy -anisotr and three complex indices; no -pol cldr/-rect_dip.

**Catégorie :** `material.anisotropy`  
**Configuration :** `-grid 12 -shape sphere -m 1.45 0.03 1.5 0.01 1.55 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16 -anisotr`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.2516002064e-06 | 1.2517644889e-06 | 38.41185829 | 38.41186463 | 4.973217645 | 4.973217145 | — | — |
| FULL | Y | PASS | 3.6398452722e-06 | 3.6398863476e-06 | 44.72597588 | 44.72599021 | 2.133759765 | 2.133759372 | — | — |
| SLICE | X | PASS | 1.2516002064e-06 | 1.2516514437e-06 | 38.41185829 | 38.41186164 | 4.973217645 | 4.973217132 | — | — |
| SLICE | Y | PASS | 3.6398452722e-06 | 3.6393827393e-06 | 44.72597588 | 44.72599021 | 2.133759765 | 2.133759268 | — | — |
| LOW_MEM | X | PASS | 1.2516002064e-06 | 1.251673511e-06 | 38.41185829 | 38.41186463 | 4.973217645 | 4.973217099 | — | — |
| LOW_MEM | Y | PASS | 3.6398452722e-06 | 3.6401459655e-06 | 44.72597588 | 44.72599021 | 2.133759765 | 2.13375937 | — | — |

### 16. core_read_ddscat7 — Real DDSCAT v7 fixture accepted by src/param.c -shape read, not a synthetic shape.

**Catégorie :** `geometry.import.ddscat`  
**Configuration :** `-shape read tests/2exec/ell_ddscat7.dat -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.2158784412e-05 | 5.2158021331e-05 | 13.22177723 | 13.22177289 | 4.220835935 | 4.220835259 | — | — |
| FULL | Y | PASS | 8.2780220176e-05 | 8.2780173735e-05 | 9.030135399 | 9.03014118 | 3.519482265 | 3.519481751 | — | — |
| SLICE | X | PASS | 5.2158784412e-05 | 5.2161358931e-05 | 13.22177723 | 13.22177289 | 4.220835935 | 4.220835437 | — | — |
| SLICE | Y | PASS | 8.2780220176e-05 | 8.2779878338e-05 | 9.030135399 | 9.030143427 | 3.519482265 | 3.519481817 | — | — |
| LOW_MEM | X | PASS | 5.2158784412e-05 | 5.2161358931e-05 | 13.22177723 | 13.22177289 | 4.220835935 | 4.220835437 | — | — |
| LOW_MEM | Y | PASS | 8.2780220176e-05 | 8.2779878338e-05 | 9.030135399 | 9.030143427 | 3.519482265 | 3.519481817 | — | — |

### 17. core_fcd_sphere12 — Filtered Coupled Dipoles, may execute CPU fallback if CUDA lacks FCD spatial Green.

**Catégorie :** `interaction.fcd`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 4.9990719182e-06 | 4.9989622693e-06 | 51.78318966 | 51.78317069 | 16.0923979 | 16.09239552 | — | — |
| FULL | Y | PASS | 4.9990719182e-06 | 4.9972694485e-06 | 51.78318966 | 51.78317069 | 16.0923979 | 16.09239498 | — | — |
| SLICE | X | PASS | 4.9990719182e-06 | 4.9982107836e-06 | 51.78318966 | 51.78318268 | 16.0923979 | 16.09239605 | — | — |
| SLICE | Y | PASS | 4.9990719182e-06 | 5.000886115e-06 | 51.78318966 | 51.78317668 | 16.0923979 | 16.09239503 | — | — |
| LOW_MEM | X | PASS | 4.9990719182e-06 | 4.9994827043e-06 | 51.78318966 | 51.78318268 | 16.0923979 | 16.09239585 | — | — |
| LOW_MEM | Y | PASS | 4.9990719182e-06 | 4.9995169466e-06 | 51.78318966 | 51.78318268 | 16.0923979 | 16.09239466 | — | — |

### 18. core_igtso_sphere12 — Second-order IGT interaction and polarizability.

**Catégorie :** `interaction.igt_so`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int igt_so -pol igt_so -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 3.2466657658e-06 | 3.2471452125e-06 | 50.96662199 | 50.96665549 | 15.67219172 | 15.67218924 | — | — |
| FULL | Y | PASS | 3.2466657657e-06 | 3.2488296452e-06 | 50.96662199 | 50.96666148 | 15.67219172 | 15.67218903 | — | — |
| SLICE | X | PASS | 3.2466657658e-06 | 3.2465805334e-06 | 50.96662199 | 50.96665549 | 15.67219172 | 15.67218907 | — | — |
| SLICE | Y | PASS | 3.2466657657e-06 | 3.2483720209e-06 | 50.96662199 | 50.96667346 | 15.67219172 | 15.6721897 | — | — |
| LOW_MEM | X | PASS | 3.2466657658e-06 | 3.2478301137e-06 | 50.96662199 | 50.96665549 | 15.67219172 | 15.67218986 | — | — |
| LOW_MEM | Y | PASS | 3.2466657657e-06 | 3.2455650307e-06 | 50.96662199 | 50.96666747 | 15.67219172 | 15.67219011 | — | — |

### 19. core_bicgstab4_16 — BiCGStab(l=4), supported by src/param.c and documented GPU-resident L vectors.

**Catégorie :** `solver.bicgstab4`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab4 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab4; GPU execution not independently evidenced

### 20. core_gpbicgstab2_16 — GPBiCGSTAB(2), actual ADDA solver option.

**Catégorie :** `solver.gpbicgstab2`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter gpbicgstab2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab2; GPU execution not independently evidenced

### 21. core_qmr2_12 — Second QMR algorithm, source-supported solver.

**Catégorie :** `solver.qmr2`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter qmr2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.3635198481e-05 | 8.3635884268e-05 | 51.42225881 | 51.42225377 | 15.8373976 | 15.83739344 | — | — |
| FULL | Y | PASS | 8.3635198481e-05 | 8.3635551373e-05 | 51.42225881 | 51.42224179 | 15.8373976 | 15.83739492 | — | — |
| SLICE | X | PASS | 8.3635198481e-05 | 8.3635219364e-05 | 51.42225881 | 51.42225377 | 15.8373976 | 15.83739337 | — | — |
| SLICE | Y | PASS | 8.3635198481e-05 | 8.3635258981e-05 | 51.42225881 | 51.42224778 | 15.8373976 | 15.83739543 | — | — |
| LOW_MEM | X | PASS | 8.3635198481e-05 | 8.3635198263e-05 | 51.42225881 | 51.42225377 | 15.8373976 | 15.83739445 | — | — |
| LOW_MEM | Y | PASS | 8.3635198481e-05 | 8.3635255917e-05 | 51.42225881 | 51.42224778 | 15.8373976 | 15.83739427 | — | — |

### 22. core_force_ellipsoid12 — Finite force vectors on nonspherical object; no Cpr on Gaussian/dipole beams.

**Catégorie :** `radiation_force`  
**Configuration :** `-grid 12 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 2.4370572787e-06 | 2.4368279982e-06 | 55.98183342 | 55.98173004 | 17.63056203 | 17.63055788 | — | — |
| FULL | Y | PASS | 7.7766578564e-05 | 7.7766747778e-05 | 48.93791788 | 48.93790897 | 15.82133557 | 15.82133226 | — | — |
| SLICE | X | PASS | 2.4370572787e-06 | 2.4382775481e-06 | 55.98183342 | 55.98173004 | 17.63056203 | 17.63055748 | — | — |
| SLICE | Y | PASS | 7.7766578564e-05 | 7.7766255563e-05 | 48.93791788 | 48.93791197 | 15.82133557 | 15.82133241 | — | — |
| LOW_MEM | X | PASS | 2.4370572787e-06 | 2.4365704679e-06 | 55.98183342 | 55.98173603 | 17.63056203 | 17.63055791 | — | — |
| LOW_MEM | Y | PASS | 7.7766578564e-05 | 7.7767900216e-05 | 48.93791788 | 48.93790897 | 15.82133557 | 15.82133253 | — | — |

### 23. core_non_reduced_sphere12 — Fourier-space non-reduced Green tensor, no distributed-MPI assumptions.

**Catégorie :** `fft.non_reduced`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -no_reduced_fft`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.36250316e-06 | 5.363433562e-06 | 51.42263672 | 51.42263128 | 15.83733985 | 15.8373365 | — | — |
| FULL | Y | PASS | 5.3625031601e-06 | 5.3629117958e-06 | 51.42263672 | 51.42263128 | 15.83733985 | 15.83733676 | — | — |
| SLICE | X | PASS | 5.36250316e-06 | 5.3621108022e-06 | 51.42263672 | 51.42263128 | 15.83733985 | 15.83733624 | — | — |
| SLICE | Y | PASS | 5.3625031601e-06 | 5.3623144467e-06 | 51.42263672 | 51.42263128 | 15.83733985 | 15.8373376 | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **LOW_MEM :** CUDA: CUDA LOW_MEM explicitly requires reduced FFT symmetry; -no_reduced_fft is unsupported; GPU execution not independently evidenced

### 24. core_coated_analytic16 — Analytic coated two-domain sphere cross-check against imported coated geometry.

**Catégorie :** `geometry.materials.analytic`  
**Configuration :** `-grid 16 -shape coated 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.4841608614e-05 | 1.5115363212e-05 | 116.4414571 | 116.4411979 | 31.80030725 | 31.80028629 | — | — |
| FULL | Y | PASS | 1.4841608607e-05 | 1.4724655394e-05 | 116.4414571 | 116.44115 | 31.80030725 | 31.80027277 | — | — |
| SLICE | X | PASS | 1.4841608614e-05 | 1.5916678446e-05 | 116.4414571 | 116.44115 | 31.80030725 | 31.80029821 | — | — |
| SLICE | Y | PASS | 1.4841608607e-05 | 1.4328678924e-05 | 116.4414571 | 116.4410901 | 31.80030725 | 31.80024298 | — | — |
| LOW_MEM | X | PASS | 1.4841608614e-05 | 1.5916678446e-05 | 116.4414571 | 116.44115 | 31.80030725 | 31.80029821 | — | — |
| LOW_MEM | Y | PASS | 1.4841608607e-05 | 1.4328678924e-05 | 116.4414571 | 116.4410901 | 31.80030725 | 31.80024298 | — | — |

### 25. core_scat_fin_sphere16 — Finite-voxel scattering prescription option -scat fin.

**Catégorie :** `scattering.prescription`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20 -scat fin`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.8426143001e-05 | 6.1183445758e-05 | 116.9864595 | 116.9863004 | 34.92499499 | 34.92485556 | — | — |
| FULL | Y | PASS | 5.8426143e-05 | 5.9677003619e-05 | 116.9864595 | 116.9863483 | 34.92499499 | 34.92491 | — | — |
| SLICE | X | PASS | 5.8426143001e-05 | 5.745641882e-05 | 116.9864595 | 116.9862764 | 34.92499499 | 34.92500565 | — | — |
| SLICE | Y | PASS | 5.8426143e-05 | 5.8798972324e-05 | 116.9864595 | 116.9864442 | 34.92499499 | 34.9250856 | — | — |
| LOW_MEM | X | PASS | 5.8426143001e-05 | 5.745641882e-05 | 116.9864595 | 116.9862764 | 34.92499499 | 34.92500565 | — | — |
| LOW_MEM | Y | PASS | 5.8426143e-05 | 5.8798972324e-05 | 116.9864595 | 116.9864442 | 34.92499499 | 34.9250856 | — | — |

### 26. full_sphere48_scattergrid — 48-grid sphere with Csca integration and full scattering observables. ADDA -store_scat_grid writes only ampl_scatgrid/mueller_scatgrid, not ordinary ampl/mueller.

**Catégorie :** `performance.large_scattering`  
**Configuration :** `-grid 48 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -store_scat_grid -scat_grid_inp tests/2exec/sp.dat -Csca -alldir_inp tests/2exec/adp.dat`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.5396020849e-05 | 8.4925287987e-05 | 779.6597722 | 779.6652937 | 387.0084426 | 387.0088273 | 1010.29692 | 1010.309412 |
| FULL | Y | PASS | 8.5396020783e-05 | 8.5917780946e-05 | 779.6597722 | 779.6639994 | 387.0084426 | 387.0079076 | 993.2309974 | 993.2412642 |
| SLICE | X | PASS | 8.5396020849e-05 | 8.4080989202e-05 | 779.6597722 | 779.6665401 | 387.0084426 | 387.009784 | 1010.29692 | 1010.312881 |
| SLICE | Y | PASS | 8.5396020783e-05 | 8.4862075783e-05 | 779.6597722 | 779.6622257 | 387.0084426 | 387.0084047 | 993.2309974 | 993.2379328 |
| LOW_MEM | X | PASS | 8.5396020849e-05 | 8.4459981909e-05 | 779.6597722 | 779.6640473 | 387.0084426 | 387.0092595 | 1010.29692 | 1010.308385 |
| LOW_MEM | Y | PASS | 8.5396020783e-05 | 8.5283978581e-05 | 779.6597722 | 779.665054 | 387.0084426 | 387.0085606 | 993.2309974 | 993.2435017 |

### 27. full_ellipsoid48_fields — Large oblique anisometric shape with all per-dipole complex fields.

**Catégorie :** `performance.large_fields`  
**Configuration :** `-grid 48 -shape ellipsoid 0.7 1.3 -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 48 -prop 1 2 3 -store_int_field -store_dip_pol`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.4311996307e-05 | 8.4300686588e-05 | 707.7457468 | 707.7438133 | 357.9815269 | 357.9815325 | — | — |
| FULL | Y | PASS | 7.5065296702e-05 | 7.5004812227e-05 | 706.5042876 | 706.5054134 | 355.5705009 | 355.5705619 | — | — |
| SLICE | X | PASS | 8.4311996307e-05 | 8.4316554741e-05 | 707.7457468 | 707.7436185 | 357.9815269 | 357.9815314 | — | — |
| SLICE | Y | PASS | 7.5065296702e-05 | 7.5031112136e-05 | 706.5042876 | 706.5051561 | 355.5705009 | 355.5705409 | — | — |
| LOW_MEM | X | PASS | 8.4311996307e-05 | 8.4317032308e-05 | 707.7457468 | 707.7436271 | 357.9815269 | 357.9815254 | — | — |
| LOW_MEM | Y | PASS | 7.5065296702e-05 | 7.5039175239e-05 | 706.5042876 | 706.5052526 | 355.5705009 | 355.5705379 | — | — |

### 28. full_bicgstab8_20 — BiCGStab(l=8), high-order L buffers and solver residuals.

**Catégorie :** `solver.bicgstab8`  
**Configuration :** `-grid 20 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab8 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab8; GPU execution not independently evidenced

### 29. full_bicgstab12_16 — BiCGStab(l=12), high-order L buffers and numerical stability.

**Catégorie :** `solver.bicgstab12`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab12 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab12; GPU execution not independently evidenced

### 30. full_gpbicgstab4_20 — GPBiCGStab(l=4) solver, documented in src/param.c.

**Catégorie :** `solver.gpbicgstab4`  
**Configuration :** `-grid 20 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter gpbicgstab4 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; CUDA: Unsupported by this OpenCL build: official-upstream-solver:gpbicgstab4; GPU execution not independently evidenced

### 31. full_bicg_12 — Classic BiCG solver branch with complex residual history.

**Catégorie :** `solver.bicg`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicg -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 3.938661873e-05 | 3.9386666992e-05 | 51.42279793 | 51.42274513 | 15.83742036 | 15.83741681 | — | — |
| FULL | Y | PASS | 3.938661873e-05 | 3.9388105752e-05 | 51.42279793 | 51.42275112 | 15.83742036 | 15.83741724 | — | — |
| SLICE | X | PASS | 3.938661873e-05 | 3.9386200139e-05 | 51.42279793 | 51.42273914 | 15.83742036 | 15.83741698 | — | — |
| SLICE | Y | PASS | 3.938661873e-05 | 3.9387103449e-05 | 51.42279793 | 51.42275112 | 15.83742036 | 15.8374185 | — | — |
| LOW_MEM | X | PASS | 3.938661873e-05 | 3.9387822279e-05 | 51.42279793 | 51.42273914 | 15.83742036 | 15.83741662 | — | — |
| LOW_MEM | Y | PASS | 3.938661873e-05 | 3.9386358388e-05 | 51.42279793 | 51.42275112 | 15.83742036 | 15.83741795 | — | — |

### 32. full_cgnr_12 — Conjugate Gradient on Normal Residual equations, symmetric default FFT.

**Catégorie :** `solver.cgnr`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter cgnr -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.689634806e-05 | 7.6968593283e-05 | 51.42239391 | 51.42245151 | 15.83727126 | 15.83727586 | — | — |
| FULL | Y | PASS | 7.689634806e-05 | 7.7041171968e-05 | 51.42239391 | 51.42236762 | 15.83727126 | 15.83725386 | — | — |
| SLICE | X | PASS | 7.689634806e-05 | 7.698768064e-05 | 51.42239391 | 51.42234366 | 15.83727126 | 15.83726318 | — | — |
| SLICE | Y | PASS | 7.689634806e-05 | 7.6983343315e-05 | 51.42239391 | 51.42243354 | 15.83727126 | 15.83728001 | — | — |
| LOW_MEM | X | PASS | 7.689634806e-05 | 7.6948316098e-05 | 51.42239391 | 51.42240358 | 15.83727126 | 15.83727526 | — | — |
| LOW_MEM | Y | PASS | 7.689634806e-05 | 7.6905925808e-05 | 51.42239391 | 51.42242155 | 15.83727126 | 15.83727039 | — | — |

### 33. full_csym_12 — Complex-symmetric method on free-space symmetric Green.

**Catégorie :** `solver.csym`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter csym -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.4950447095e-05 | 7.5215272835e-05 | 51.42314869 | 51.42305672 | 15.83756292 | 15.83754377 | — | — |
| FULL | Y | PASS | 7.4950447095e-05 | 7.5276871526e-05 | 51.42314869 | 51.42305073 | 15.83756292 | 15.83754357 | — | — |
| SLICE | X | PASS | 7.4950447095e-05 | 7.5156249144e-05 | 51.42314869 | 51.42309267 | 15.83756292 | 15.83755449 | — | — |
| SLICE | Y | PASS | 7.4950447095e-05 | 7.5127707061e-05 | 51.42314869 | 51.42307469 | 15.83756292 | 15.83754844 | — | — |
| LOW_MEM | X | PASS | 7.4950447095e-05 | 7.5097289824e-05 | 51.42314869 | 51.4230687 | 15.83756292 | 15.83754744 | — | — |
| LOW_MEM | Y | PASS | 7.4950447095e-05 | 7.5161247628e-05 | 51.42314869 | 51.42305672 | 15.83756292 | 15.83754578 | — | — |

### 34. full_bicgstab2_alias_12 — Documented bicgstab2 alias for enhanced bcgs2.

**Catégorie :** `solver.bicgstab2`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bicgstab2 -int poi -pol ldr -sym no -scat_matr none`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | SKIP | — | — | — | — | — | — | — | — |
| FULL | Y | SKIP | — | — | — | — | — | — | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **FULL :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; GPU execution not independently evidenced ; **SLICE :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; GPU execution not independently evidenced ; **LOW_MEM :** OpenCL: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; CUDA: Unsupported by this OpenCL build: official-upstream-solver:bicgstab2; GPU execution not independently evidenced

### 35. full_fcd_st_sphere16 — Static/long-wavelength filtered dipole interaction; GPU may fall back to CPU.

**Catégorie :** `interaction.fcd_st`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int fcd_st -pol ldr -sym no -scat_matr both -ntheta 20`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.7498358891e-05 | 2.1640493659e-05 | 116.2527407 | 116.2525902 | 35.09128061 | 35.09123311 | — | — |
| FULL | Y | PASS | 1.7498358906e-05 | 2.2794973679e-05 | 116.2527407 | 116.2525782 | 35.09128061 | 35.09160251 | — | — |
| SLICE | X | PASS | 1.7498358891e-05 | 2.4419282623e-05 | 116.2527407 | 116.25277 | 35.09128061 | 35.09122365 | — | — |
| SLICE | Y | PASS | 1.7498358906e-05 | 2.2873977137e-05 | 116.2527407 | 116.252746 | 35.09128061 | 35.09139601 | — | — |
| LOW_MEM | X | PASS | 1.7498358891e-05 | 2.4419282623e-05 | 116.2527407 | 116.25277 | 35.09128061 | 35.09122365 | — | — |
| LOW_MEM | Y | PASS | 1.7498358906e-05 | 2.2873977137e-05 | 116.2527407 | 116.252746 | 35.09128061 | 35.09139601 | — | — |

### 36. full_nloc_sphere12 — Non-local Gaussian Green interaction -int nloc 0.1; requires supported backend.

**Catégorie :** `interaction.nloc`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc 0.1 -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.4585437015e-06 | 1.4585421348e-06 | 14.54138005 | 14.54137088 | 14.2409983 | 14.2409958 | — | — |
| FULL | Y | PASS | 1.4585437015e-06 | 1.4585408823e-06 | 14.54138005 | 14.5413559 | 14.2409983 | 14.24099634 | — | — |
| SLICE | X | PASS | 1.4585437015e-06 | 1.4585416338e-06 | 14.54138005 | 14.54137088 | 14.2409983 | 14.24099597 | — | — |
| SLICE | Y | PASS | 1.4585437015e-06 | 1.4585416077e-06 | 14.54138005 | 14.54134991 | 14.2409983 | 14.24099634 | — | — |
| LOW_MEM | X | PASS | 1.4585437015e-06 | 1.4585407948e-06 | 14.54138005 | 14.54137088 | 14.2409983 | 14.24099608 | — | — |
| LOW_MEM | Y | PASS | 1.4585437015e-06 | 1.4585400484e-06 | 14.54138005 | 14.54134991 | 14.2409983 | 14.2409963 | — | — |

### 37. full_nloc_av_sphere12 — Voxel-averaged non-local interaction with Gaussian width 0.1 um.

**Catégorie :** `interaction.nloc_av`  
**Configuration :** `-grid 12 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int nloc_av 0.1 -pol ldr -sym no -scat_matr both -ntheta 16`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 1.2094768593e-06 | 1.209474912e-06 | 13.66223428 | 13.66223211 | 13.3800212 | 13.38001957 | — | — |
| FULL | Y | PASS | 1.2094768593e-06 | 1.2094749038e-06 | 13.66223428 | 13.66225008 | 13.3800212 | 13.38001957 | — | — |
| SLICE | X | PASS | 1.2094768593e-06 | 1.2094754341e-06 | 13.66223428 | 13.6622351 | 13.3800212 | 13.38001962 | — | — |
| SLICE | Y | PASS | 1.2094768593e-06 | 1.2094745392e-06 | 13.66223428 | 13.66225008 | 13.3800212 | 13.38001964 | — | — |
| LOW_MEM | X | PASS | 1.2094768593e-06 | 1.2094750418e-06 | 13.66223428 | 13.6622351 | 13.3800212 | 13.38001969 | — | — |
| LOW_MEM | Y | PASS | 1.2094768593e-06 | 1.209475338e-06 | 13.66223428 | 13.66224709 | 13.3800212 | 13.38001958 | — | — |

### 38. full_surface_img_sphere8 — Image-dipole surface reflection; no radiation-force option with -surf. Illumination from above (negative z): required for -surf 4 inf by GenerateB.c.

**Catégorie :** `substrate.reflection.img`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -prop 0 0 -1 -surf 4 inf -int_surf img`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 7.8649907785e-05 | 7.8649625838e-05 | 31.39452564 | 31.39452728 | 10.92758197 | 10.92758139 | — | — |
| FULL | Y | PASS | 7.8649907785e-05 | 7.8649808099e-05 | 31.39452564 | 31.39452694 | 10.92758197 | 10.92758148 | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **SLICE :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced ; **LOW_MEM :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced

### 39. full_surface_som_sphere8 — Sommerfeld surface integral with finite-index substrate, potentially slow.

**Catégorie :** `substrate.reflection.som`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -surf 4 2 0 -int_surf som`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.1540311754e-05 | 8.1539657379e-05 | 11.61041346 | 11.61041296 | 4.4656814 | 4.465680845 | — | — |
| FULL | Y | PASS | 8.1540311754e-05 | 8.1540677701e-05 | 11.61041346 | 11.61041283 | 4.4656814 | 4.465680817 | — | — |
| SLICE | X | SKIP | — | — | — | — | — | — | — | — |
| SLICE | Y | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | X | SKIP | — | — | — | — | — | — | — | — |
| LOW_MEM | Y | SKIP | — | — | — | — | — | — | — | — |

**Motifs SKIP :** **SLICE :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced ; **LOW_MEM :** CUDA: CUDA SLICE/LOW_MEM MatVec v1 does not support substrate/surface reflection; GPU execution not independently evidenced

### 40. full_besselCS_sphere8 — Fortran-conditional Bessel beam; skip if either binary is NO_FORTRAN.

**Catégorie :** `illumination.bessel`  
**Configuration :** `-grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam besselCS 0 15 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 9.0392288738e-05 | 9.0392347219e-05 | 11.92193498 | 11.92193399 | 4.513141417 | 4.513140541 | — | — |
| FULL | Y | PASS | 9.0392288738e-05 | 9.0391963458e-05 | 11.92193498 | 11.92193346 | 4.513141417 | 4.513140345 | — | — |
| SLICE | X | PASS | 9.0392288738e-05 | 9.0392483511e-05 | 11.92193498 | 11.92193423 | 4.513141417 | 4.51314074 | — | — |
| SLICE | Y | PASS | 9.0392288738e-05 | 9.0392431538e-05 | 11.92193498 | 11.92193339 | 4.513141417 | 4.513140503 | — | — |
| LOW_MEM | X | PASS | 9.0392288738e-05 | 9.0392483511e-05 | 11.92193498 | 11.92193423 | 4.513141417 | 4.51314074 | — | — |
| LOW_MEM | Y | PASS | 9.0392288738e-05 | 9.0392431538e-05 | 11.92193498 | 11.92193339 | 4.513141417 | 4.513140503 | — | — |

### 41. full_multi_domain_bicoated16 — Two coated spheres with two complex material indices.

**Catégorie :** `geometry.materials.multidomain`  
**Configuration :** `-grid 16 -shape bicoated 1.1 0.5 -m 1.5 0.1 1.3 0.02 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr both -ntheta 20`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 4.0154285103e-05 | 4.0157052048e-05 | 196.8277963 | 196.8276635 | 63.07687722 | 63.07687501 | — | — |
| FULL | Y | PASS | 4.0154285103e-05 | 4.017688938e-05 | 196.8277963 | 196.8277713 | 63.07687722 | 63.07688555 | — | — |
| SLICE | X | PASS | 4.0154285103e-05 | 4.0158648567e-05 | 196.8277963 | 196.8276635 | 63.07687722 | 63.07688327 | — | — |
| SLICE | Y | PASS | 4.0154285103e-05 | 4.0165515783e-05 | 196.8277963 | 196.8277354 | 63.07687722 | 63.07688776 | — | — |
| LOW_MEM | X | PASS | 4.0154285103e-05 | 4.0158648567e-05 | 196.8277963 | 196.8276635 | 63.07687722 | 63.07688327 | — | — |
| LOW_MEM | Y | PASS | 4.0154285103e-05 | 4.0165515783e-05 | 196.8277963 | 196.8277354 | 63.07687722 | 63.07688776 | — | — |

### 42. full_dipole_nonsphere24 — Larger free-space point-dipole test; no angle-resolved matrices or Cpr.

**Catégorie :** `illumination.dipole.large`  
**Configuration :** `-grid 24 -shape ellipsoid 0.8 1.2 -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -beam dipole -beam_center 0.2 -0.3 0.7 -prop 1 2 3 -store_beam`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 8.8309656098e-05 | 8.83101234e-05 | 575.0107406 | 575.0108132 | 551.480135 | 551.4802587 | — | — |
| FULL | Y | PASS | 7.9214946911e-05 | 7.9215009708e-05 | 552.9257966 | 552.9257988 | 529.429871 | 529.4300328 | — | — |
| SLICE | X | PASS | 8.8309656098e-05 | 8.8309670847e-05 | 575.0107406 | 575.0107749 | 551.480135 | 551.4802061 | — | — |
| SLICE | Y | PASS | 7.9214946911e-05 | 7.9215143703e-05 | 552.9257966 | 552.9258012 | 529.429871 | 529.430074 | — | — |
| LOW_MEM | X | PASS | 8.8309656098e-05 | 8.8309904951e-05 | 575.0107406 | 575.0107065 | 551.480135 | 551.4801588 | — | — |
| LOW_MEM | Y | PASS | 7.9214946911e-05 | 7.9214998205e-05 | 552.9257966 | 552.925764 | 529.429871 | 529.4299361 | — | — |

### 43. full_force_sphere16 — Higher-cost O(N?) voxel pair force sum; tests Cpr/Qpr and all RadForce rows.

**Catégorie :** `radiation_force.large`  
**Configuration :** `-grid 16 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 300 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -Cpr -store_force`

| Variante | Polarisation | Statut | Résidu OCL | Résidu CUDA | Cext OCL | Cext CUDA | Cabs OCL | Cabs CUDA | Csca OCL | Csca CUDA |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FULL | X | PASS | 5.8426143001e-05 | 6.1183445758e-05 | 116.9864595 | 116.9863004 | 34.79473643 | 34.79459339 | — | — |
| FULL | Y | PASS | 5.8426143e-05 | 5.9677003619e-05 | 116.9864595 | 116.9863483 | 34.79473643 | 34.79464762 | — | — |
| SLICE | X | PASS | 5.8426143001e-05 | 5.745641882e-05 | 116.9864595 | 116.9862764 | 34.79473643 | 34.79474292 | — | — |
| SLICE | Y | PASS | 5.8426143e-05 | 5.8798972324e-05 | 116.9864595 | 116.9864442 | 34.79473643 | 34.79482256 | — | — |
| LOW_MEM | X | PASS | 5.8426143001e-05 | 5.745641882e-05 | 116.9864595 | 116.9862764 | 34.79473643 | 34.79474292 | — | — |
| LOW_MEM | Y | PASS | 5.8426143e-05 | 5.8798972324e-05 | 116.9864595 | 116.9864442 | 34.79473643 | 34.79482256 | — | — |

## Reproductibilité et limites

- Toutes les commandes ci-dessus proviennent des enregistrements `runs[engine].command` du manifeste original. Elles contiennent le chemin absolu du programme et l'argument `-dir` pointant sur le dossier de résultats.
- Les comparaisons PASS utilisent les critères et tolérances consignés dans le manifeste. Un PASS ne signifie pas une identité bit à bit.
- Les valeurs absentes du fichier `CrossSec` ne sont pas inventées ; les SKIP restent documentés.
- Ce document n'a déclenché aucune simulation et ne remplace aucune archive historique.
