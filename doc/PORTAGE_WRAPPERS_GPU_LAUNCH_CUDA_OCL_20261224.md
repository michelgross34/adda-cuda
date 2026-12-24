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

