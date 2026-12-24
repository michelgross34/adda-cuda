# ADDA-CUDA — Green spatial + cuFFT fusionnés sur GPU
Validation du 15 novembre 2026

## Objet

Éliminer les deux copies intermédiaires PCIe de la version précédente du portage CUDA du tenseur de Green :
- Ancien chemin CUDA : kernel de Green spatial → copie GPU→CPU → copie CPU→GPU → FFT 3D de chacune des 6 composantes → copie GPU→CPU du spectre.
- Nouveau chemin fusionné : **kernel Green spatial → 6 cuFFT 3D sur les mêmes buffers GPU → transfert GPU→CPU du spectre final uniquement**.

Les expressions de Green point-dipole, indices, symétries x/y/z, ordre des six composantes, signes, normalisation, polarisation, solution itérative et calculs des observables sont inchangés. C99 reste le langage du frontend MinGW, sans types CUDA visibles. Les wrappers C ABI sont dans `cudamatvec_backend.h` et `wrappermatvec_backend.cpp`, les kernels historiques dans `kernel.cu` et les cuFFT restent dans le backend de calcul existant. Les versions monolithiques de `cudamatvec_backend.cu` sont également prises en charge.

## Interface C ABI

```c
int adda_cuda_green_point_fft_reduced(
    size_t gridX,size_t gridY,size_t gridZ,
    size_t boxX,size_t boxY,size_t boxZ,
    double dsX,double dsY,double dsZ,
    double wave_num,void *spectral_green_out);
```

Le buffer de sortie contient six spectres complexes dans le même format C99 intercalé réel/imaginaire et le même ordre que `adda_cuda_green_fft_reduced`. L'implémentation alloue temporairement des buffers GPU séparés pour Green spatial réduit, FFT 3D complète et spectre réduit. Elle réutilise une FFT 3D par composante et ne transfère aucun Green spatial intermédiaire via le CPU.

## Conditions d'activation

```powershell
$env:ADDA_CUDA_GREEN_FUSED = "1"   # nouvelle voie GPU résidente
$env:ADDA_CUDA_GREEN_FUSED = "0"   # préserve ancien choix CPU / CUDA
```

N'est utilisé que pour :
- mode CUDA séquentiel non-SPARSE et sans substrat ;
- méthode d'interaction G_POINT_DIP, FFT réduite ;
- grille y/z paire, volumes et indices compatibles.

La voie fusionnée est prioritaire sur `ADDA_CUDA_GREEN_POINT=1` et `ADDA_CUDA_GREEN_FFT=1` lorsqu'ils sont également définis. Si la physique n'est pas compatible (p. ex. FCD), elle n'est pas activée et le calcul CPU habituel subsiste. Une erreur GPU d'un chemin activé est fatale et explicitement rapportée.

Le journal native contient exactement :
```text
Green backend: CUDA fused (point dipoles + FFT).
```

Ce marqueur est distinct des deux marqueurs du portage séquentiel, ce qui permet d'exclure un faux succès CPU/CPU.

## Validation

- Bibliothèques et exécutables compilés : six variantes CUDA split FP32/FP64 (full/slice/low_mem) et deux versions monolithiques FP32/FP64 en mode Debug Windows, Titan V, CUDA 11.8 / MSVC + MinGW 11.2.
- 12 comparaisons directes de spectres Green réduits, en FP32 et FP64, split/monolithique, trois jeux de dimensions/voxels non cubiques. Le spectre fusionné et la succession des deux wrappers CUDA ont produit les **mêmes données complexes bit à bit** (écart maximal observé : 0,0).
- **32/32 calculs ADDA complets PASS** : 8 exécutables (6 split et 2 monolithiques) × 4 cas. Référence CPU/FFTW, ancien chemin CUDA et nouveau chemin fusionné sur le même binaire, soit 96 exécutions et 384 comparaisons des fichiers CrossSec-X/Y, ampl_scatgrid et mueller_scatgrid. Les tests vérifient les marqueurs natifs de routage pour éviter les faux résultats CPU/CPU. Ecart maximal normalisé des matrices FP64 1,0613e-14, FP32 2,108e-7 ; écart maximal sur les sections FP32 5,384e-7.
- Vérification de non-activation du chemin fusionné pour l'interaction FCD : **PASS**.

Commandes de base :

```powershell
python tests/validate_green_fused_spectral_cuda.py
python tests/validate_green_fused_cuda.py --results tests/results_green_fused_v1
python tests/bench_green_fused_cuda.py --grid 48 64 --results tests/results_green_fused_benchmark_v2
python tests/bench_green_fused_cuda.py --grid 96 --results tests/results_green_fused_benchmark_96_v1
```

Pour un nouveau lancement, sélectionner une autre valeur de `--results` (le validateur refuse les écrasements).

## Performance — mode Debug, Titan V

| Sphère | Green CPU/FFTW | Green GPU séparé | Green GPU fusionné |
|---|---:|---:|---:|
| 48³ | 0,129 s | 0,174 s | 0,159 s |
| 64³ | 0,317 s | 0,210 s | 0,183 s |
| 96³ | 1,457 s | 0,309 s | 0,222 s |

Sur 64³, gain du Green fusionné ≈ **1,73× sur CPU** et **1,15× sur l'ancien chemin GPU**. Sur 96³, gains ≈ **6,56× sur CPU** et **1,39× sur ancien GPU**. Sur 48³, le CPU demeure le plus rapide à cette étape.

Ces mesures ne sont valables que pour cette configuration, précision et méthode ; le temps total du programme inclut le solveur, l'illumination, les post-traitements et les E/S, et peut varier indépendamment. Cette optimisation ne prouve pas une accélération des autres formulations physiques.

## Éléments restant sur CPU

- Construction de géométries complexes/importées et classification des voxels (le coût observé de MakeParticle est faible sur les exemples).
- Green spatial FCD, IGT, NLOC, surface : modèles physiques spécifiques à ne pas remplacer implicitement par G_POINT_DIP.
- Forces radiatives dipôle-par-dipôle (Frp_mat) : calcul historique O(Ndip²), candidat plausible pour une nouvelle accélération CUDA après validation indépendante.
- Intégrations Romberg adaptatives et sorties disque, dont le portage sur GPU n'apporte pas de gain établi.

## Archivage

Ce jalon est sauvegardé dans un **nouveau ZIP**, sans écraser les trois archives précédentes. L'archive comprend sources, projets CMake/Windows, wrappers, scripts, ce rapport, métriques synthétiques, patch des modifications Git et manifeste des empreintes SHA-256. Elle exclut les builds bruts et fichiers volumineux.

