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

