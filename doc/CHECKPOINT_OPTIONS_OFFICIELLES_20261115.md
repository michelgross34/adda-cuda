# Validation officielle des checkpoints — 15 novembre 2026

Référence ADDA `8f550a7` ; commit `8f550a7786bd4cff5abf3cb2f2180690a08e1157`. Protocole : calcul direct, sauvegarde `-chp_type always` avec `-chp_dir` privé, reprise `-chp_load`, comparaison des quatre valeurs Cext/Qext/Cabs/Qabs de CrossSec-Y et résidu final convergé.

| Moteur | Résultat reprise | Save marker | Load marker | Checkpoint privé | Cext direct/save/reprise | Résidu direct/save/reprise |
|---|---|---|---|---|---|---|
| `official_ocl` | **PASS** | True | True | `chp.0` (53836 octets) | 13.02379255 / 13.02379255 / 13.02379255 | 8.4464316971e-07 / 8.4464316971e-07 / — |
| `cuda_fp64_split_fortran` | **PASS** | True | True | `chp.0` (53837 octets) | 13.02379255 / 13.02379255 / 13.02379255 | 8.4464316971e-07 / 8.4464316971e-07 / — |
| `cuda_fp32_split_fortran` | **PASS** | True | True | `chp_single.0` (26957 octets) | 13.02379649 / 13.02379649 / 13.02379649 | 8.4464472802e-07 / 8.4464472802e-07 / — |

## Comparaison à la référence officielle OpenCL

- `cuda_fp64_split_fortran` : **PASS** ; all four CrossSec-Y quantities agree; resumed with zero new iterations, converged residual taken from verified checkpoint save.
- `cuda_fp32_split_fortran` : **PASS** ; all four CrossSec-Y quantities agree; resumed with zero new iterations, converged residual taken from verified checkpoint save.

## Provenance, commandes exactes et diagnostics

### `official_ocl` — PASS

EXE : `E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe` ; SHA256 `ffdb1d82e987b552637996dd1235c14501825a71b0450e1db3eda2b3ffb86f09`.
Checkpoint : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\private_checkpoint\chp.0` ; SHA256 `b9790069c666625f255d9bd3cb6dc1ead2c167785359a9033d35954a7541d210`.
Anomalies : aucune.

#### direct

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\direct
```

Exit code : `0` ; checkpoint sauvegardé `False` ; chargé `False` ; reprise déclarée `False`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\direct'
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
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
x_0 = E_inc
RE_000 = 5.4955637900E-01
RE_001 = 6.3778888766E-03  + 
RE_002 = 1.0594731863E-04  + 
RE_003 = 8.4464316971E-07  + 
Cext	= 13.02379255
Qext	= 1.440865198
Cabs	= 5.010340707
Qabs	= 0.5543105455


```

#### save

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -chp_dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\private_checkpoint -chp_type always -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\save
```

Exit code : `0` ; checkpoint sauvegardé `True` ; chargé `False` ; reprise déclarée `False`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\save'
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
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
x_0 = E_inc
RE_000 = 5.4955637900E-01
RE_001 = 6.3778888766E-03  + 
RE_002 = 1.0594731863E-04  + 
RE_003 = 8.4464316971E-07  + 
Checkpoint (iteration) saved
Cext	= 13.02379255
Qext	= 1.440865198
Cabs	= 5.010340707
Qabs	= 0.5543105455


```

#### resume

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -chp_dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\private_checkpoint -chp_load -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\resume
```

Exit code : `0` ; checkpoint sauvegardé `False` ; chargé `True` ; reprise déclarée `True`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\official_ocl\resume'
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
Total memory usage: 0.2 MB
OpenCL memory usage: peak total - 0.6 MB, maximum object - 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249421446+0.0009164540096i
Checkpoint (iteration) loaded
Cext	= 13.02379255
Qext	= 1.440865198
Cabs	= 5.010340707
Qabs	= 0.5543105455


```

### `cuda_fp64_split_fortran` — PASS

EXE : `E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda.exe` ; SHA256 `b18b2c9bf3c3af98bb914c31f993ca5acba5df6fa77289349de19260ef0d45db`.
Checkpoint : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\private_checkpoint\chp.0` ; SHA256 `3dee9e8dd1d70a58be3b4b2b180ab706b215beddb8b244e647a0cebb326cefd4`.
Anomalies : aucune.

#### direct

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\direct
```

Exit code : `0` ; checkpoint sauvegardé `False` ; chargé `False` ; reprise déclarée `False`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\direct'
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
RE_001 = 6.3778888766E-03  + 
RE_002 = 1.0594731863E-04  + 
RE_003 = 8.4464316971E-07  + 
Cext	= 13.02379255
Qext	= 1.440865198
Cabs	= 5.010340707
Qabs	= 0.5543105455


```

#### save

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -chp_dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\private_checkpoint -chp_type always -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\save
```

Exit code : `0` ; checkpoint sauvegardé `True` ; chargé `False` ; reprise déclarée `False`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\save'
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
RE_001 = 6.3778888766E-03  + 
RE_002 = 1.0594731863E-04  + 
RE_003 = 8.4464316971E-07  + 
Checkpoint (iteration) saved
Cext	= 13.02379255
Qext	= 1.440865198
Cabs	= 5.010340707
Qabs	= 0.5543105455


```

#### resume

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -chp_dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\private_checkpoint -chp_load -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\resume
```

Exit code : `0` ; checkpoint sauvegardé `False` ; chargé `True` ; reprise déclarée `True`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp64_split_fortran\resume'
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
Checkpoint (iteration) loaded
Cext	= 13.02379255
Qext	= 1.440865198
Cabs	= 5.010340707
Qabs	= 0.5543105455


```

### `cuda_fp32_split_fortran` — PASS

EXE : `E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda_single.exe` ; SHA256 `1ab1db838ab66418f43df048a3488170a407fd79c3acb6d7c307764dee49664b`.
Checkpoint : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\private_checkpoint\chp_single.0` ; SHA256 `7f02adcd85b887fd0ab43d73d040732cc35ff4a4307146c52908696ab1077797`.
Anomalies : aucune.

#### direct

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda_single.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\direct
```

Exit code : `0` ; checkpoint sauvegardé `False` ; chargé `False` ; reprise déclarée `False`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\direct'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.1 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249422044+0.0009164540679i
Incident field backend: CUDA (plane wave, direct dipole kernel).
x_0 = E_inc
RE_000 = 5.4955635287E-01
RE_001 = 6.3778882314E-03  + 
RE_002 = 1.0594673780E-04  + 
RE_003 = 8.4464472802E-07  + 
Final (recalculated) residual norm: 8.5374134453E-07
Cext	= 13.02379649
Qext	= 1.440865634
Cabs	= 5.010339549
Qabs	= 0.5543104175


```

#### save

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda_single.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -chp_dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\private_checkpoint -chp_type always -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\save
```

Exit code : `0` ; checkpoint sauvegardé `True` ; chargé `False` ; reprise déclarée `False`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\save'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.1 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249422044+0.0009164540679i
Incident field backend: CUDA (plane wave, direct dipole kernel).
x_0 = E_inc
RE_000 = 5.4955635287E-01
RE_001 = 6.3778882314E-03  + 
RE_002 = 1.0594673780E-04  + 
RE_003 = 8.4464472802E-07  + 
Checkpoint (iteration) saved
Final (recalculated) residual norm: 8.5374134453E-07
Cext	= 13.02379649
Qext	= 1.440865634
Cabs	= 5.010339549
Qabs	= 0.5543104175


```

#### resume

```powershell
Set-Location -LiteralPath E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin
E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_bessel_fortran\bin\adda_cuda_single.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym enf -scat_matr none -chp_dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\private_checkpoint -chp_load -dir E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\resume
```

Exit code : `0` ; checkpoint sauvegardé `False` ; chargé `True` ; reprise déclarée `True`.

```text
all data is saved in 'E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_checkpoint_official_20261115\cuda_fp32_split_fortran\resume'
box dimensions: 8x8x8
lambda: 6.283185307   Dipoles/lambda: 15.0333
Required relative residual norm: 0.0001
Total number of occupied dipoles: 280
Memory usage for MatVec matrices: 0.1 MB
Calculating Green's function (Dmatrix)
Fourier transform of Dmatrix
Total memory usage: 0.2 MB

here we go, calc Y

CoupleConstant: 0.005249422044+0.0009164540679i
Incident field backend: CUDA (plane wave, direct dipole kernel).
Checkpoint (iteration) loaded
Final (recalculated) residual norm: 8.5374134453E-07
Cext	= 13.02379649
Qext	= 1.440865634
Cabs	= 5.010339549
Qabs	= 0.5543104175


```

## Interprétation

Un PASS reprise exige un `chp.0` non vide, les marqueurs de sauvegarde et de chargement, une commande de reprise terminée avec code zéro, les quatre valeurs `CrossSec-Y` et des résidus numériques convergés cohérents avec le calcul direct. Sur un état déjà convergé, la reprise fait zéro itération et n'émet aucun nouveau `RE_...` : le résidu affiché par la sauvegarde est alors la seule mesure disponible, et on vérifie séparément la reprise et la concordance des quatre sections/efficacités. Le tiret dans la colonne résidu reprise signifie 'aucun nouvel historique' et non un résidu nul. Le marqueur de simple déclaration de reprise ne suffit jamais. Les checkpoints ne sont pas échangés entre OpenCL, CUDA FP64 et CUDA FP32.

La référence OpenCL charge `oclkernels.cl` depuis son répertoire d'exécution. `-chpoint 3600s` est l'alternative temporelle explicitement suffixée ; le protocole utilise `-chp_type always` pour forcer un fichier à la fin de chaque calcul.
