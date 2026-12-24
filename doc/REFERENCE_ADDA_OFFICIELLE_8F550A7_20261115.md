# Référence officielle ADDA 8f550a7 — source, compilation et qualification

Date : 15 novembre 2026.

## Provenance scientifique

La référence indépendante de la branche CUDA est le dépôt **officiel** :

- URL : https://github.com/adda-team/adda.git
- Commit Git complet : `8f550a7786bd4cff5abf3cb2f2180690a08e1157`
- Version d'origine signalée : ADDA 1.5.0-alpha3
- Checkout local : `adda-8f550a7/`
- Mode Git : `HEAD` détachée sur cet identifiant.
- `git -C adda-8f550a7 status --porcelain` : **vide**.

Le téléchargement a été effectué par `git fetch --depth 1 origin <SHA>` et
`git checkout --detach <SHA>`. Aucune équation, routine C99 ou Fortran du
checkout officiel n'a été modifiée. Les fichiers de build sont placés ailleurs.

Le projet `E:\msna6\test_chat_on_steroid\lankros_arxiv\adda`, dont le
`CMakeLists.txt` fonctionne sous CLion, provient d'une **autre révision**
(`Argencle/adda`, commit local `35deda91d07de7572163220d7c539070409931a1`).
Son CMake a servi **uniquement de modèle de compilation** : il a été copié
hors du checkout officiel, avec la source dirigée par
`ADDA_REFERENCE_ROOT`, et ses sources C/Fortran n'ont jamais servi à
construire les nouveaux binaires de référence.

## Construction reproductible

- Modèle pérenne : `scripts/upstream_reference_8f550a7/CMakeLists.txt`.
- Copie de travail CMake : `build_reference_adda_8f550a7/bootstrap/CMakeLists.txt`.
- Script vérifiant SHA, état Git et configuration :
  `scripts/build_reference_adda_8f550a7.ps1`.
- Compilateurs : MinGW-w64 GCC/G++/GFortran 11.2.0 ; CMake/Ninja.
- OpenCL NVIDIA : `OpenCL.lib` du CUDA Toolkit 11.8.
- FFTW3 : `E:/msna6/cu-adda-master/fftw`.
- OpenCL FFT : wrapper **Apple clFFT fourni par ADDA**,
  `ADDA_USE_BUNDLED_APPLE_CLFFT=ON`.
- Fortran historique : **activé**. Aucun `NO_FORTRAN`.
- CPU construit avec FFTW3, OpenCL avec le moteur OpenCL intégré.

Le premier essai avec la DLL externe `libclFFT.dll` a compilé mais
l'exécution OpenCL s'est terminée par le code Windows `0xC0000139`,
compatible avec une erreur de point d'entrée de DLL. Le moteur Apple
intégré, utilisé par le CMake fonctionnel, a été retenu à la place :
il ne charge pas cette DLL externe. Les compilations et les calculs
Debug **et** Release ont ensuite tous réussi.

Reconstruction depuis la racine `adda-cuda` :

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_reference_adda_8f550a7.ps1
```

## Binaires produits et empreintes

| Configuration | Exécutable | Octets | SHA-256 |
|---|---|---:|---|
| Debug CPU | `build_reference_adda_8f550a7/debug/bin/adda.exe` | 1003686 | `b58eda5b62d8e55a72fc1b29989f24a733340b0348936ce62a9b9cc931e21333` |
| Debug OpenCL | `build_reference_adda_8f550a7/debug/bin/adda_ocl.exe` | 1437104 | `22e2eed65213852febf7cc3974165279be32441b23ea82f1a9ba9aec09ac0785` |
| Release CPU | `build_reference_adda_8f550a7/release/bin/adda.exe` | 690919 | `3f1908fc4cc15590a4bf79628044c8e201ea227a5a7fcfed670b8a851446533f` |
| Release OpenCL | `build_reference_adda_8f550a7/release/bin/adda_ocl.exe` | 909991 | `ffdb1d82e987b552637996dd1235c14501825a71b0450e1db3eda2b3ffb86f09` |

L'exécution OpenCL avec `OCL_READ_SOURCE_RUNTIME` doit se faire dans
le dossier de l'exécutable, où se trouve `oclkernels.cl`. Le lanceur
`tests/run_validation_cuda_ocl.py` le gère automatiquement.

## Validation directe CPU/OpenCL officiels

Quatre calculs (**Debug CPU, Debug OpenCL, Release CPU et Release OpenCL**)
ont réussi avec les mêmes options :

```text
-grid 8 -shape sphere -m 1.5 0.1 -eps 4
-iter bcgs2 -int poi -pol ldr -sym no -scat_matr none
```

- GPU OpenCL confirmé dans les deux journaux :
  `Using OpenCL device NVIDIA TITAN V, based on NVIDIA CUDA`.
- 280 dipôles occupés, 6 itérations, 26 MatVec.
- `Cext = 13.02379255`, `Cabs = 5.010340707`, identiques
  dans les quatre sorties à la précision enregistrée.
- Résultats : `tests/results_upstream_8f550a7_smoke_apple_v1/`.

## Réorientation du banc CUDA/OpenCL

Le lanceur donne désormais **priorité à l'OpenCL officiel Release**
`build_reference_adda_8f550a7/release/bin/adda_ocl.exe` et
refuse une référence qui ne peut pas être rattachée au checkout Git propre
de SHA exact par son dossier de build et son `CMakeCache.txt`.

Le test indépendant Smoke (8 cas physiques) donne **8/8 PASS** :
`tests/results_validation_cuda_ocl_official_8f550a7_smoke_v1/`.

La campagne Full indépendante de 43 cas donne :

- **36 PASS** : comparaison physique OpenCL officiel / CUDA réussie.
- **6 SKIP** : `bicgstab4`, `gpbicgstab2`, `bicgstab8`,
  `bicgstab12`, `gpbicgstab4`, `bicgstab2` ne sont pas reconnus
  par le programme officiel `adda_ocl.exe` à ce commit. Impossible de
  prétendre à une comparaison de ces méthodes avec *la même option*.
- **1 FAIL de couverture CUDA** : le faisceau `-beam besselCS`
  fonctionne dans l'OpenCL officiel avec Fortran, mais le programme CUDA
  actuel répond `Beam type 'besselCS' is not supported`.

Rapport intégral, commandes, résidus et résultats numériques :
`tests/results_validation_cuda_ocl_official_8f550a7_full_v3/REPORT.md`
et `results.json`. Il n'y a **aucun échec numérique constaté** dans
les 36 cas PASS ; cela ne démontre pas les fonctionnalités SKIP ou FAIL.

Les anciennes campagnes
`tests/results_validation_cuda_ocl_full_v2` et autres dossiers de même
famille ont employé un OpenCL compilé depuis les sources **CUDA modifiées**.
Elles peuvent servir à la non-régression locale, mais **ne sont pas une
validation indépendante du portage**. Les résultats n'ont pas été effacés.

Pour relancer la validation indépendante, depuis `adda-cuda` :

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tests\run_validation_cuda_ocl.ps1 -Profile Smoke
```

Le lanceur produit un nouveau dossier horodaté et ne remplace aucun résultat
antérieur. Les sept archives ZIP historiques de portage CUDA sont conservées.
