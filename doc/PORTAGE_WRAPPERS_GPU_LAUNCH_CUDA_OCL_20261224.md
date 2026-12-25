# Refactorisation des wrappers de `kernel.cu` — 24 décembre 2026

## Modification

Les 42 wrappers exportés de `src/kernel.cu` n'utilisent plus la syntaxe de
lancement CUDA à triple chevron. Ils passent par `adda_gpu_launch`, qui
construit le tableau d'adresses des arguments et appelle l'API de lancement
runtime. Les dimensions 1D et 2D sont conservées exactement.

Cette forme reprend le principe de `CUDA_OCL/src/kernel.cu` : le wrapper ne
connaît plus le mécanisme de lancement concret et transmet seulement le kernel,
la grille, le bloc et les arguments. L'adaptateur actuel appelle encore
`cudaLaunchKernel` pour le backend CUDA ; son remplacement par `gpu_launch_kernel`
OpenCL nécessite ensuite de porter les corps de kernels et leur enregistrement
dans le programme OpenCL.

## Contrôles exécutés

- Compilation NVCC CUDA 11.8 de `src/kernel.cu` en double précision : **PASS**.
- Compilation NVCC CUDA 11.8 avec `ADDA_CUDA_SINGLE_BACKEND` : **PASS**.
- Recherche de `<<<` et `>>>` dans `src/kernel.cu` : **aucune occurrence**.
- Reconstruction des DLL split double/simple avec
  `scripts/build_cuda_backends.bat` : **PASS**.
- Recompilation des exécutables split `adda_cuda.exe` et
  `adda_cuda_single.exe` : **PASS**.
- Validation NLOC/NLOC_AV rapide avec le même exécutable en mode C99 puis CUDA :
  double **2/2 PASS**, erreur normalisée maximale `2.96e-17` ; simple **2/2
  PASS**, erreur normalisée maximale `0.0`.

Cette campagne vérifie la non-régression numérique du chemin CUDA contre la
référence C99 intégrée. Une campagne complète contre les sorties Fortran
officielles reste nécessaire avant de considérer le portage CUDA/OpenCL comme
terminé.

## Vérification d'exécution — 24 décembre 2026, 19:59

Les exécutables reconstruits ont été lancés avec
`tests/validate_nloc_pipeline_cuda.py --quick` :

- `build_farfield_cuda_debug/bin/adda_cuda.exe` : **2/2 PASS**, erreur
  normalisée maximale `2.96e-17`.
- `build_farfield_cuda_debug/bin/adda_cuda_single.exe` : **2/2 PASS**, erreur
  normalisée maximale `0.0`.

Les journaux ont confirmé le routage CUDA activé pour les deux cas `nloc` et
`nloc_av`. Les répertoires de résultats temporaires ont été supprimés après
contrôle.

## Couche commune `gpu_utils.c` — 24 décembre 2026

Les opérations mémoire du backend CUDA (`allocate_gpu`, `free_gpu`,
`copy_cpu_to_gpu`, `copy_gpu_to_cpu`, `copy_gpu_to_gpu` et `gpu_memset`) sont
centralisées dans `src/gpu_utils.c`, avec les fonctions de synchronisation,
d'initialisation et de diagnostic. L'interface C de `src/gpu_utils.h` conserve
des pointeurs opaques afin de rester utilisable par CUDA et OpenCL.

La branche OpenCL fournit l'attachement explicite d'un `cl_context` et d'une
`cl_command_queue` via `adda_gpu_opencl_attach`; aucun runtime OpenCL du projet
`adda-cuda` ne l'appelle encore. Le raccordement du contexte, le portage des
kernels et la validation numérique contre les sorties Fortran restent donc à
faire avant de considérer le portage CUDA/OpenCL terminé.

### Contrôles post-migration

- Compilation de `src/gpu_utils.c` en mode CUDA : **PASS**.
- Compilation de `src/gpu_utils.c` avec `ADDA_GPU_USE_OPENCL` et les en-têtes
  OpenCL du projet : **PASS**.
- Validation `tests/validate_nloc_pipeline_cuda.py --quick` en FP64 :
  `nloc_sphere8` et `nlocav_sphere12`, **2/2 PASS**, erreur normalisée
  maximale `2.96e-17`.
- Validation équivalente en FP32 : **2/2 PASS**, erreur normalisée maximale
  `0.0`.

## Installation VkFFT depuis `CUDA_OCL` — 24 décembre 2026

La copie runtime de VkFFT utilisée par `CUDA_OCL` est présente dans
`third_party/VkFFT`. Elle contient l'en-tête principal, les en-têtes internes
requis par le backend OpenCL et la licence. Le header `vkFFT.h` est identique
à celui de `CUDA_OCL` (SHA-256 identique) et expose la version VkFFT `1.3.4`
(`10304`).

Le chemin CMake OpenCL utilise cette copie locale via
`ADDA_VKFFT_INCLUDE_DIR`, définit `ADDA_OCL_VKFFT` et compile
les fonctions VkFFT de `src/gpu_utils.c`. Les exemples, benchmarks et backends Vulkan/CUDA de la
distribution complète ne sont pas nécessaires à `adda-cuda` et ne sont pas
copiés.

### Vérification

- Configuration CMake OpenCL avec `ADDA_OPENCL=ON` : **PASS**.
- Compilation de `adda_ocl` avec VkFFT : **PASS**.
- La sortie est produite dans `build_ocl_vkfft/bin/adda_ocl.exe`.

## Prototypes FFT communs dans `gpu_utils.c` — 24 décembre 2026

Les fonctions publiques de gestion des plans FFT sont désormais centralisées
dans `src/gpu_utils.c`, suivant le modèle de `CUDA_OCL` :

```c
gpu_fft_plan_create(AddaGpuFftPlan **plan,
                    const AddaGpuFftConfig *config, void *buffer);
gpu_fft_plan_execute(AddaGpuFftPlan *plan, void *buffer, int inverse);
gpu_fft_plan_destroy(AddaGpuFftPlan *plan);
```

`AddaGpuFftConfig` décrit de façon identique le rang (1D/2D/3D), les
dimensions, le nombre de lots et la taille d'un élément complexe. La branche
CUDA de `gpu_utils.c` utilise cuFFT et la branche OpenCL utilise VkFFT ; les
handles CUDA et `cl_mem` restent opaques dans le prototype commun. Les anciens
prototypes `adda_vkfft_*` et leur fichier dédié ont été supprimés, car ils
exposaient un backend particulier.

### Vérification

- Compilation CMake OpenCL avec VkFFT centralisé dans `gpu_utils.c` : **PASS**.
- Compilation CUDA split FP64/FP32 : **PASS**.
- Exécution OpenCL avec initialisation VkFFT sur NVIDIA TITAN V : **PASS**.
- Validation CUDA NLOC/NLOC_AV : FP64 **2/2 PASS**, erreur maximale
  `2.96e-17` ; FP32 **2/2 PASS**, erreur maximale `0.0`.

## Produits scalaires communs avec CLBlast — 24 décembre 2026

La couche `src/gpu_utils.c` expose désormais le même prototype de produit
scalaire complexe que `CUDA_OCL` :

```c
gpu_dot_complex(ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
                int conjugate_b, Complex *result);
```

`conjugate_b == 0` calcule `sum(a[i] * b[i])` et `conjugate_b == 1`
calcule `sum(a[i] * conj(b[i]))`. CUDA utilise cuBLAS (`cublasC/Zdotu` et
`cublasC/Zdotc`) ; OpenCL utilise CLBlast (`CLBlastC/Zdotu` et
`CLBlastC/Zdotc`) avec un buffer de résultat GPU réutilisable.

CLBlast est installé dans `third_party/CLBlast` avec ses headers, sa
bibliothèque d'importation, sa DLL et sa licence. CMake le trouve via
`ADDA_CLBLAST_ROOT` et copie automatiquement `clblast.dll` à côté de
`adda_ocl.exe`.

### Vérification

- Configuration et compilation OpenCL avec CLBlast : **PASS**.
- Présence de `build_ocl_vkfft/bin/clblast.dll` : **PASS**.
- Exécution OpenCL VkFFT avec le runtime CLBlast disponible : **PASS**.
- Compilation CUDA FP64/FP32 et validation NLOC/NLOC_AV : **PASS**.
- Après routage des produits scalaires FP64 CUDA vers `gpu_dot_complex` :
  erreur normalisée maximale `3.95e-17` en FP64 et `0.0` en FP32.

## Point d'entrée CMake OpenCL Windows — 24 décembre 2026

Un point d'entrée dédié a été ajouté dans `win_ocl/CMakeLists.txt`. Il active
`ADDA_OPENCL`, désactive les cibles CUDA et configure le projet racine pour
produire `adda_ocl.exe` dans `win_ocl/<build>/bin`.

Le chemin OpenCL compile les sources hôtes C avec GCC/MinGW et charge les
kernels GPU depuis `src/oclkernels.cl` à l'exécution. `src/kernel.cu` reste
le fichier des kernels CUDA et n'est pas compilé par GCC en mode OpenCL ;
la compilation OpenCL équivalente passe par `oclkernels.cl`.

## Variantes OpenCL Windows — 24 décembre 2026

Le CMake OpenCL produit désormais les six variantes parallèles aux cibles
CUDA : `adda_ocl`, `adda_ocl_slice`, `adda_low_mem_double`,
`adda_ocl_single`, `adda_single_slice` et `adda_low_mem`.
Les variantes simples utilisent `float2` dans les kernels OpenCL et
`ADDA_SINGLE` côté hôte. Les variantes `slice` et `low_mem` sélectionnent
respectivement le découpage borné et le découpage à une couche dans `fft.c`.

### Contrôles

- Compilation GCC/MinGW des six cibles : **PASS**.
- Exécution GPU sur NVIDIA TITAN V des six cibles avec un cas sphère minimal :
  **6/6 PASS**.
- Une première exécution simple précision a révélé que `fft.c` imposait
  `2*sizeof(double)` à VkFFT ; les plans utilisent maintenant
  `sizeof(doublecomplex)`, ce qui permet correctement le chemin `float2`.
- La campagne comparative automatisée OpenCL/CUDA n'accepte que le binaire
  OpenCL officiel `adda-team/adda` ; elle refuse donc ce nouveau binaire local
  avant comparaison numérique. Une comparaison dédiée contre les sorties
  Fortran officielles reste à exécuter.

## Kernels portables OpenCL full-grid — 25 décembre 2026

Le chemin OpenCL normal (`adda_ocl`) sélectionne les kernels portables de
`src/gpu_device_core.h` (`scatterKernel`, `spectralMultiplyKernel`,
`gatherKernel`) et conserve les kernels historiques `arith1`--`arith5` pour
`adda_ocl_slice` et les variantes low-memory. Les handles OpenCL sont créés et
libérés dans `oclcore.c`; le chemin full-grid utilise un plan VkFFT 3-D.
La priorité d'inclusion CMake garantit que chaque cible utilise sa source de
kernels générée.

Compilation vérifiée :

- `cmake --build build_ocl_vkfft --target adda_ocl` : **PASS**.
- `cmake --build build_ocl_vkfft --target adda_ocl_slice` : **PASS**.
- Smoke slice `-grid 8 ... -iter bcgs2` : **PASS**, `Qext=1.079032402`.

Incident initial : le smoke full-grid compilait et lançait le GPU, mais
divergeait après le premier produit MatVec (`RE_001` de l'ordre de `25` au
lieu de `7e-3`). La cause et la correction sont documentées ci-dessous.

## Correction FP32 des kernels communs — 25 décembre 2026

Le blocage FP32 full-grid (`CL_OUT_OF_RESOURCES` à la lecture de
`bufresultvec`) provenait de la source OpenCL générée : `gpu_device_core.h`
était ajouté après `oclkernels.cl`, mais CMake ne définissait
`ADDA_GPU_SINGLE` que pour les compilations C hôte (`ADDA_GPU_SINGLE_BACKEND`).
Les kernels communs étaient donc compilés avec `double2` alors que les buffers
FP32 contenaient des `float2`.

La correction :

- rend le test de précision de `gpu_device_core.h` compatible avec
  `ADDA_GPU_SINGLE_BACKEND` ;
- ajoute explicitement `#define ADDA_GPU_SINGLE 1` dans la source OpenCL
  générée pour les cibles simples.

Contrôles effectués :

- reconstruction des six cibles OpenCL : **PASS** ;
- smoke full-grid `adda_ocl_single`, `-grid 8 -shape sphere -m 1.5 0.1
  -eps 4 -maxiter 20` : **PASS** ;
- comparaison du smoke FP32 avec CUDA : convergence et résultats cohérents,
  `Qext` OpenCL `1.440861988` contre CUDA `1.440861...`, avec écarts
  d'arrondi FP32 attendus ;
- le full-grid FP64 reste validé.

La validation complète des six variantes contre les sorties Fortran originales
reste à exécuter avant de déclarer le portage terminé.

## Campagne complète et surface OpenCL — 25 décembre 2026

La campagne `Full` sur les 43 cas a exécuté le binaire OpenCL courant avec les
six variantes CUDA compilées avec le support Fortran. Les cas sans surface et
sans faisceau Bessel ont été exécutés sur GPU et convergent ; les variantes
slice/low-memory sont classées `SKIP` uniquement pour les options que le
backend CUDA documente comme incompatibles.

Le chemin full-grid OpenCL continue désormais à utiliser exclusivement les
kernels portables de `gpu_device_core.h`, y compris lorsque `surface` est
activé. Un plan VkFFT 2-D `XY` et un plan 1-D `Z` dédiés ont été ajoutés pour
produire le buffer `gridR` requis par `spectralMultiplyKernel`; aucun retour
au chemin `arith1`--`arith5` n'est effectué dans ce chemin.

Résultats ciblés après cette modification :

- compilation des six variantes OpenCL : **PASS** ;
- smoke full-grid FP64 et FP32 : **PASS** ;
- cas surface image et SOM : exécution sans erreur OpenCL, mais écart
  numérique encore **FAIL** contre CUDA (`Cext` respectivement environ
  `13.19` contre `31.39`, et `9.62` contre `11.61`) ;
- cas `besselCS` : **BLOCKED**, le parseur OpenCL rejette explicitement
  `besselCS` avant le calcul.

La variante `slice` reste compatible avec le calcul surface : les cas image et
SOM ont reproduit les sorties OpenCL officielles (`Cext` `31.39452564` et
`11.61041346`). Seule la variante `low_mem` doit rester explicitement exclue
de cette combinaison.

## Correction du layout `gridR` full-grid — 25 décembre 2026

Le diagnostic a montré que les kernels et wrappers communs n'étaient pas la
cause de l'écart. CUDA prépare `gridR` avec cuFFT : après la FFT XY, la FFT Z
est appliquée à des lignes stridées de pas `gridX*gridY`, avec une distance
inter-composantes `gridN`. Le plan VkFFT OpenCL précédent traitait ces lignes
comme des lots contigus, malgré une taille totale de buffer correcte.

Le chemin OpenCL conserve les kernels de `gpu_device_core.h` et aligne
désormais la préparation sur CUDA : `gridR` est copié avant la FFT 3-D, la
FFT XY est exécutée, puis les axes plan/Z sont transposés temporairement pour
utiliser un plan VkFFT Z contigu, avant transposition inverse. L'ordre de
calcul et le layout consommé par `spectralMultiplyKernel` sont ainsi
identiques à `executeMixedSurfaceForward()` CUDA.

Validation ciblée après correction :

- surface image full-grid FP64 : **PASS**, `Cext = 31.39452564` ;
- surface SOM full-grid FP64 : **PASS**, `Cext = 11.61041346` ;
- surface image full-grid FP32 : **PASS**, `Cext = 31.3945224` ;
- surface SOM full-grid FP32 : **PASS**, `Cext = 11.61041219` ;
- valeurs X/Y identiques dans chaque cas ;
- compilation des six variantes OpenCL : **PASS**.

Le build Fortran-enabled `win_ocl\build-gfortran` a ensuite été configuré avec
`ADDA_NO_FORTRAN=OFF` et `gfortran 11.2`. Les six variantes OpenCL ont été
recompilées avec `bjndd_`.

Validation `full_besselCS_sphere8` avec
`-beam besselCS 0 15 -store_beam` :

- OpenCL FP64 : **PASS**, `Cext = 11.92193498` ;
- OpenCL FP32 : **PASS**, `Cext = 11.92193301` ;
- le parsing accepte désormais `besselCS` et le calcul converge ;
- les valeurs correspondent à la référence officielle (`Cext ≈ 11.9219`).

Le blocage précédent était donc uniquement dû au cache `ADDA_NO_FORTRAN=ON`,
qui retirait `besselCS` de `param.c`/`const.h` et le calcul `bjndd_` de
`GenerateB.c`. La variante `low_mem` reste incompatible avec surface par le
même contrat fonctionnel que CUDA et ne constitue pas un défaut du portage.

## Correction du build CLion OpenCL — 26 décembre 2026

Le point d'entrée `win_ocl\CMakeLists.txt` ne force plus `ADDA_NO_FORTRAN=ON`.
Il conserve désormais le support Fortran activé par défaut ; CLion doit fournir
`CMAKE_Fortran_COMPILER` lorsque `gfortran` n'est pas déjà dans le `PATH`.

La copie post-build des DLL OpenCL, CLBlast et FFTW a été centralisée dans la
cible `adda_opencl_runtime`. Les cibles OpenCL ne copient donc plus
simultanément les mêmes DLL dans `bin`, ce qui supprimait la course observée
pendant `Build All`. Les gardes de `CL_TARGET_OPENCL_VERSION` évitent aussi la
redéfinition entre les en-têtes OpenCL.

Validation depuis `win_ocl\CMakeLists.txt` avec Ninja et
`F:\mingw64_11.2\bin\gfortran.exe` :

- configuration CMake : **PASS** ;
- compilation parallèle des six variantes OpenCL et des cibles associées :
  **PASS** ;
- présence de `OpenCL.dll`, `clblast.dll`, `libfftw3-3.dll` et
  `libfftw3f-3.dll` dans `bin` : **PASS** ;
- lancement de `adda_ocl.exe -h surf` : **PASS**.

