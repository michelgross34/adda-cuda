# ADDA-CUDA — portage des réductions des sections efficaces, validation du 15/11/2026

Ce jalon s'ajoute aux archives précédentes des champs diffusés et du tenseur de Green. L'architecture est conservée : le code scientifique C99 est compilé par MinGW, les kernels sont dans `src/kernel.cu` (NVCC/MSVC) et appelés par `src/wrappermatvec_backend.cpp` via la C ABI `src/cudamatvec_backend.h`. Le chemin monolithique `src/cudamatvec_backend.cu` est également maintenu, en simple et double précision. Les appels cuBLAS et cuFFT préexistants n'ont pas été réorganisés.

## Opérations portées

La fonction C ABI `adda_cuda_cross_sections_reduce(..., mode, sum_out)` accumule entièrement sur GPU, en deux étages, une somme réelle en **double précision**, même si les polarisations d'entrée sont en `float complex`. Trois modes existent :

- **mode 0, absorption :** somme `Σ_dipole Σ_c mult[material[dipole],c] |P[dipole,c]|²`. Les coefficients physiques `mult` sont calculés dans `crosssec.c` : Draine/IGT_SO `-Im(1/cc)-2k³/3`, ou Finite Dipole `-Im(chi_inv)`.
- **mode 1, extinction non optique :** somme `Σ Im(P_c conj(Einc_c))`, utilisée avec les faisceaux autres qu'une onde plane centrée, notamment gaussien et dipôle.
- **mode 2, décroissance sous excitation dipolaire :** somme `Σ Im(P_c Einc_c)`, **sans conjugaison** du champ incident. Cette distinction évite une erreur de signe / de formule.

Les facteurs de normalisation `4πk`, `eta2`, `inc_scale`, la formule du théorème optique pour une onde plane centrée, les communications MPI, les sorties et les autres calculs restent en C99.

## Activation

Les nouveaux calculs sont **désactivés par défaut** pour conserver le comportement précédent. Ils sont disponibles en mode CUDA séquentiel, sans substrat ni SPARSE :

```powershell
$env:ADDA_CUDA_CROSSSECTIONS = "1"  # nouvelles réductions sur GPU
$env:ADDA_CUDA_CROSSSECTIONS = "0"  # référence CPU originale
```

Le journal `log` indique la route effectivement exécutée, avec `Cross-section backend: CUDA reduction (mode 0/1/2)`. Toute erreur CUDA est signalée explicitement ; aucun repli silencieux ne modifie un résultat.

## Validation et contrôle numérique

Compilation et édition de liens : **6 variantes Windows CUDA split** (double/full, double/slice, double/low_mem, simple/full, simple/slice, simple/low_mem), plus backends monolithiques double/simple. NVCC CUDA 11.8 + MSVC, MinGW 11.2, mode Debug, Titan V.

- **36/36 PASS** : tests de réduction directe contre NumPy, 4 bibliothèques (split/mono, FP64/FP32), 3 tailles de vecteurs (257, 1025 et 9001 dipôles), 3 modes, plusieurs matériaux, champs complexes non triviaux. L'écart d'accumulation est de l'ordre de l'arrondi FP64.
- **16/16 PASS** : calculs ADDA complets des six exécutables split, CPU vs GPU avec le même binaire.
- **8/8 PASS** : calculs ADDA complets des deux exécutables monolithiques, CPU vs GPU.
- **Tous les résultats publiés dans `CrossSec-X` et `CrossSec-Y` sont conformes** à la référence CPU ; les vérifications incluent `Cext`, `Cabs`, `Qext`, `Qabs` et, si présents, `Total`, `Radiat`, `Nonrad`. La plus grande différence relative publiée dans les 24 cas vérifiés est très faible (environ 5,4e-10).

Cas de calcul utilisés :

1. Onde plane centrée, Draine : Cabs GPU, Cext garde la formule du théorème optique.
2. Faisceau gaussien Davis3 centré, Draine : Cabs et voie générale Cext sur GPU.
3. Source dipolaire hors sphère, Draine : Cabs, Cext et decay en GPU.
4. Même source dipolaire, Finite Dipole : autre coefficient Cabs ; Cext et decay restent physiquement identiques.

Le validateur vérifie les messages du journal pour exclure un faux succès résultant d'une exécution CPU/CPU.

## Reproduction

```powershell
python tests/validate_crosssection_reduce_cuda.py
python tests/validate_crosssection_pipeline_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe
python tests/validate_crosssection_pipeline_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda_single.exe
python tests/validate_crosssection_pipeline_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda_slice.exe --quick
```

Le script `validate_crosssection_pipeline_cuda.py` refuse de remplacer un dossier déjà utilisé : fournir `--results` avec un nouveau chemin à chaque campagne.

## Mesures et limites

Le gain en temps global sur de petits problèmes n'est **pas démontré** : le coût de transfert des polarisations vers le GPU et de lancement des deux kernels peut dépasser le coût des sommes C99. C'est pourquoi cette fonctionnalité est optionnelle par défaut. Il serait utile ultérieurement de réutiliser les vecteurs GPU déjà résidents à la fin du solveur plutôt que de les retransférer.

Ne sont **pas portés** dans ce jalon : création/lecture de géométries générales, formules d'interaction spécialisées hors cas Green déjà validés, calcul des forces radiatives dipôle-par-dipôle (potentiellement O(N²)), intégrations angulaires Romberg, théorème optique centré, sorties disque.

## Sauvegarde

Archive indépendante attendue dans `adda-cuda/zip/adda-cuda_20261115_sections_efficaces_cuda_validees_sources_projets.zip`. Elle contient les sources et fichiers de projet, les scripts, les rapports successifs et les synthèses de validation, un manifeste des SHA-256 et un patch Git. Aucun ancien ZIP n'est écrasé. Les répertoires de compilation et résultats bruts ne sont pas inclus.

