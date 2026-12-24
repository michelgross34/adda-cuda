# Audit des exécutables ADDA CUDA / OpenCL — 15 novembre 2026

Mission de lecture et construction isolée, sans modification des sources ADDA, scripts de validation, builds antérieurs ni archives ZIP.

## 1. Inventaire vérifié

Racine courante : `E:\msna6\test_chat_on_steroid\adda-cuda`.

| Famille | Dossier contenant les exécutables | Exécutables présents | CMake |
|---|---|---|---|
| CUDA split | `build_farfield_cuda_debug/bin/` | `adda_cuda.exe` (FP64 FULL), `adda_cuda_single.exe` (FP32 FULL), `adda_cuda_slice.exe` (FP64 SLICE), `adda_single_slice.exe` (FP32 SLICE), `adda_low_mem_double.exe` (FP64 SLICE+LOW_MEM), `adda_low_mem.exe` (FP32 SLICE+LOW_MEM) | Debug |
| CUDA monolithique | `build_farfield_cuda_mono_debug/bin/` | Les six mêmes noms et modes ; DLL backend différente | Debug |
| CPU | `build_farfield_cpu_reference/bin/` | `adda.exe` (FP64), `adda_single.exe` (FP32) | Debug |
| OpenCL nouveau | `build_validation_opencl/out/bin/` | `adda_ocl.exe` (FP64, nouvelle compilation depuis les sources du dépôt courant) | Release |

Il existe donc **six variantes CUDA distinctes**, présentes dans **deux familles de builds : douze fichiers EXE CUDA**, plus deux fichiers CPU. L'inventaire couvre notamment les huit exécutables CUDA recherchés ; aucun de ces anciens EXE n'a été reconstruit par cet audit.

Racine historique : `E:\msna6\adda-master` :

Le build historique `cmake-build-debug/bin/` (configuration CMake Debug) possède également les six exécutables CUDA `adda_cuda.exe`, `adda_cuda_single.exe`, `adda_cuda_slice.exe`, `adda_single_slice.exe`, `adda_low_mem_double.exe`, `adda_low_mem.exe`. Leurs tailles respectives sont **1200785, 1219294, 1200797, 1219306, 1200801 et 1219310 octets**. Les exécutables CPU historiques sont `adda.exe`, `adda_cpu.exe` (deux fichiers de 1184015 octets) et `adda_single.exe` (1197651 octets). L'ancien arbre possède aussi un `adda.exe` dans `build-cmake-fortran/bin/` (635503 octets). Le dossier `adda-cuda-github/windows/cmake-build-debug/bin/` est une autre copie de build historique ; l'exécutable OpenCL y est identique par SHA-256.

| Chemin | Taille | Horodatage | SHA-256 |
|---|---:|---|---|
| `cmake-build-debug/bin/adda_ocl.exe` | 765124 octets | 2026-09-02 17:46:53 | `FDB688F274B7948AADBB9B565768CE2FC94340591F2E948AD61A2EF95525A99C` |
| `adda-cuda-github/windows/cmake-build-debug/bin/adda_ocl.exe` | 765124 octets | 2026-09-02 17:46:53 | **identique** |

Une recherche récursive ciblée par **nom exact** `adda_ocl.exe` sur les deux racines n'a trouvé que ces deux binaires anciens et le nouveau binaire construit ci-dessous. Aucun autre binaire OpenCL Debug/Release daté du 15 novembre 2026 n'a été trouvé dans ces deux arborescences au moment de l'audit. Les compilations CLion signalées peuvent avoir été réalisées dans une autre arborescence ou ne pas avoir activé la cible OpenCL.

## 2. Prise en charge OpenCL et dépendances

- Les sources OpenCL du dépôt courant sont `src/oclcore.c`, `src/oclmatvec.c`, `src/oclkernels.cl`, ainsi que `src/fft.c`. Le système historique GNU Make expose la cible OpenCL dans `src/Makefile` et `src/ocl/Makefile`.
- **Le `CMakeLists.txt` racine courant ne définit aucune cible `adda_ocl` et aucune option CMake pour l'activer.** Les cibles natives sont CPU et CUDA ; une option CMake OpenCL fictive ne permettrait pas une compilation.
- Le runtime OpenCL du pilote est `C:\Windows\System32\OpenCL.dll` ; le SDK NVIDIA CUDA 11.8 fournit `include/CL/cl.h` et `lib/x64/OpenCL.lib`.
- Le répertoire historique `E:\msna6\adda-master\fftw/` fournit les en-têtes, la bibliothèque d'import MinGW et `libfftw3-3.dll`. L'ancien `adda_ocl.exe` possède aussi `clFFT.dll` (clFFT v2), absent du répertoire du nouveau build.
- L'en-tête API **clFFT 2.12** externe n'a pas été retrouvé dans les chemins de développement explorés ; `src/cpp/clFFT.h` est l'API **Apple FFT** et non clFFT v2. Un build clFFT v2 à partir des seules sources courantes n'était donc pas directement disponible.
- L'alternative historique prévue par ADDA `CLFFT_APPLE` utilise `src/cpp/fft_setup.cpp`, `fft_execute.cpp`, `fft_kernelstring.cpp`. Elle fonctionne avec OpenCL et ne nécessite pas la DLL externe clFFT v2.

## 3. Compilation isolée réellement exécutée

**Artefacts créés exclusivement** dans `build_validation_opencl/` : CMake bootstrap local, répertoire de build `out/`, EXE/DLL auxiliaires et sorties des deux smokes. Le bootstrap décrit des chemins **vers** les sources courantes : aucune copie ni modification des fichiers `src/*`.

Configuration : MinGW GCC/G++ 11.2, Ninja, CMake Release, définitions `OPENCL`, `CLFFT_APPLE`, `OCL_READ_SOURCE_RUNTIME`, `NO_FORTRAN`, `NO_GITHASH`. Le calcul OpenCL est en double précision ; la bibliothèque Apple FFT a été adaptée au double dans le dépôt.

Commandes de configuration et compilation exécutées à partir de la racine courante :

    cmake -S build_validation_opencl/bootstrap -B build_validation_opencl/out -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=F:/mingw64_11.2/bin/gcc.exe -DCMAKE_CXX_COMPILER=F:/mingw64_11.2/bin/g++.exe
    cmake --build build_validation_opencl/out --target adda_ocl -j 6

**Résultat : PASS**, 29/29 commandes de compilation/édition de liens, EXE nouvellement produit :

- `build_validation_opencl/out/bin/adda_ocl.exe` — **906245 octets**, 2026-11-15 17:28:29.
- SHA-256 : `C294803D0D77249C963B5F03452FCD4C3FF33E219A8EE3C202C417F2C0D3A640`.
- Dépendances dynamiques contrôlées par `objdump -p` : `OpenCL.dll`, `libfftw3-3.dll`, `libgcc_s_seh-1.dll`, `libstdc++-6.dll`, plus DLL système. Les trois bibliothèques non système ont été copiées dans `out/bin`.
- Le fichier `src/oclkernels.cl` a été copié dans `out/bin`. Avec `OCL_READ_SOURCE_RUNTIME`, **le programme doit être lancé depuis un répertoire courant contenant `oclkernels.cl`** : la présence du fichier uniquement à côté de l'EXE ne suffit pas si le répertoire courant est différent.
- Avertissements de compilation C99 `_setmode`/`_isatty` déclarés implicitement par les sources historiques, mais aucune erreur bloquante ; exécution numérique effective réussie.

## 4. Smoke test GPU réel (`-grid 8`)

Depuis `build_validation_opencl/out/bin` :

    .\adda_ocl.exe -grid 8 -shape sphere -m 1.5 0 -eps 3 -iter bcgs2 -dir E:\msna6\test_chat_on_steroid\adda-cuda\build_validation_opencl\out\bin\audit_grid8

**Code de retour 0.** Les lignes du journal et de la sortie standard attestent de l'utilisation réelle du GPU, et non d'un repli CPU :

    Searching for OpenCL devices
    Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA
    Device memory: total - 12288 MB, maximum object - 3072 MB
    OpenCL FFT algorithm: by Apple

Résultats : 280 dipôles occupés, 2 itérations BiCGStab(2), 9 produits MatVec, résidu final imprimé `RE_002 = 1.2695657217E-04` (critère 0,001), `Cext = 9.796580814`, `Qext = 1.079032402`, `Cabs = 2.13395435e-17`, `Qabs = 2.350417897e-18`. Sorties `CrossSec-Y`, `mueller`, `log` présentes. Preuves : `build_validation_opencl/out/bin/audit_grid8.stdout.txt` et `build_validation_opencl/out/bin/audit_grid8/log`.

Le **binaire historique** `E:\msna6\adda-master\cmake-build-debug\bin\adda_ocl.exe` a été exécuté avec **les mêmes options** depuis son dossier d'origine et une sortie redirigée vers `build_validation_opencl/reference_old_grid8` : **code 0, même GPU NVIDIA TITAN V, même nombre d'itérations et de MatVec**. Son journal indique `OpenCL FFT algorithm: clFFT` ; `Cext = 9.796580808` et `RE_002 = 1.2695657186E-04`. La différence absolue des `Cext` est `6e-9`. Les valeurs de `Cabs` à environ `2e-17`, proches de zéro, présentent des signes opposés, sans signification physique dans ce test sans absorption.

## 5. Limites explicites pour le futur banc CUDA ↔ OpenCL

1. **Précision** : ce nouveau `adda_ocl.exe` est FP64 uniquement. Le code OpenCL exige l'extension GPU double `cl_khr_fp64` ou `cl_amd_fp64` (`src/oclcore.c`), vérifiée ici sur TITAN V. Il n'y a pas de binaire OpenCL FP32 validé dans cette mission.
2. **Backend FFT** : ancien référentiel = `clFFT` externe ; nouvelle compilation isolée = **Apple clFFT** embarqué. La version Apple nécessite les tailles de FFT compatibles avec son exigence de facteurs de 2 (voir `src/fft.c`), ce qui limite le choix des grilles. Pour une campagne exhaustive couvrant des grilles non puissance de deux, préférer retrouver ou installer les en-têtes de clFFT 2.12 afin de rebâtir la voie clFFT standard, ou sélectionner le référentiel historique en conservant sa provenance.
3. **Fonctionnalités Fortran** : `NO_FORTRAN` est actif dans le nouveau binaire isolé ; les options dépendant de routines Fortran ne doivent pas être attribuées à un échec du portage CUDA/OpenCL sans contrôle.
4. **Validation** : le seul test effectivement lancé ici est `grid=8`, sphère, excitation implicite standard, solveur BiCGStab(2), polarisation Y ; **les autres géométries, illuminations, solveurs et sorties restent à couvrir par le futur banc**.
5. **Routage** : le banc doit contrôler dans chaque log `Using OpenCL device` (nom et plateforme), ainsi que la précision, le code de sortie, l'algorithme FFT, les résidus et les observables physiques. Une simple création de dossier ou une présence d'EXE ne prouve pas l'usage du GPU.

## 6. Périmètre de modifications

Créations : uniquement `build_validation_opencl/` (bootstrap CMake, build Release, dépendances copiées, sorties de deux smokes) et ce nouveau fichier `tests/VALIDATION_CUDA_OCL_AUDIT.md`. Aucun fichier `src/`, `scripts/`, aucune validation préexistante, aucun dossier de build existant et aucun ZIP modifié durant cet audit. Les modifications Git préexistantes dans `src/` et `zip/` appartiennent à d'autres jalons et n'ont pas été retouchées ici.
