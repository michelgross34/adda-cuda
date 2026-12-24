# Inventaire et limites de couverture CUDA — 15 novembre 2026

## Périmètre et résultat vérifiable

L'audit statique `python scripts/audit_cuda_kernel_coverage.py` produit `tests/coverage_cuda_inventory_20261115.json` à partir du dépôt courant. Il dénombre **41 kernels distincts**, chacun défini dans `src/kernel.cu` (backend split) et dans `src/cudamatvec_backend.cu` (backend monolithique), soit **82 définitions source**. Le split possède **41 lanceurs déclarés** dans `src/kernel.h`. L'interface publique `src/cudamatvec_backend.h` expose **77 déclarations de fonctions `adda_cuda_*`** selon le filtre d'inventaire ; les exports DLL réels sont détaillés indépendamment dans les deux fichiers `.def`. Le manifeste de validation contient **43 cas** répartis en Smoke, Core et Full. Ces quantités caractérisent le code présent, **pas des taux d'exécution mesurés**.

Référence indépendante pour les résultats numériques : ADDA officiel `8f550a7786bd4cff5abf3cb2f2180690a08e1157` (1.5.0-alpha3). L'inventaire ne relance ni ne modifie les comparaisons OpenCL/CUDA précédentes. Les 43 cas décrivent des scénarios physiques ; chaque variante CUDA et chaque activation de fonctionnalité constituent un contexte d'exécution supplémentaire.

## Correspondance entre chemins et validations existantes

| Fonctionnalité ou chemin | Kernels candidats | Tests/cas déjà présents ou à sélectionner | Preuve qui reste nécessaire |
|---|---|---|---|
| MatVec FULL | `scatterKernel`, `spectralMultiplyKernel`, `gatherKernel` | `smoke_plane_sphere8_bcgs2`, `core_plane_sphere16_full_outputs`, variantes FP64/FP32 | Tracer lancement et branches reduced/non-reduced, surface, transposed, hérémitien |
| MatVec SLICE/LOW_MEM | `scatterSliceKernel`, `sliceToPlaneBatchKernel`, `spectralMultiplySliceBatchKernel`, `planeToSliceBatchKernel`, `gatherSliceKernel` | Même cas, exécutés expressément avec `adda_cuda_slice`, `adda_single_slice`, `adda_low_mem_double`, `adda_low_mem` | Traces des quatre exécutables, du dernier lot partiel et de `lowMemGreen` ; **exclure surface + slice/low_mem** |
| Green : `ADDA_CUDA_GREEN_FUSED`, `ADDA_CUDA_GREEN_POINT`, `ADDA_CUDA_GREEN_FFT` | `greenPointSpatialKernel`, `greenExpandKernel`, `greenExtractKernel` | `core_plane_sphere16_full_outputs`, `core_fcd_sphere12`, campagnes ciblées Green | Comparer branches point/FFT/fused, FCD et repli, vérifier dans les traces ce qui a été lancé |
| Illumination plane : `ADDA_CUDA_ILLUMINATION` | `incidentPlaneKernel` | `core_plane_sphere16_full_outputs`, `full_force_sphere16` | Tracer calcul GPU du champ incident et ses orientations/polarisations |
| Illumination gaussienne : `ADDA_CUDA_ILLUMINATION_GAUSSIAN` | `incidentGaussianKernel` | `smoke_gaussian_lminus8`, `core_gaussian_davis3_12`, `core_gaussian_barton5_16` | Tracer effectivement chacun des modèles, les deux précisions et le repli CPU |
| Illumination dipolaire : `ADDA_CUDA_ILLUMINATION_DIPOLE` | Aucun kernel exclusivement attribuable dans les deux sources auditées | `smoke_dipole8`, `core_dipole_ellipsoid12`, `full_dipole_nonsphere24` | Identifier le chemin réel dans les appels hôtes et confirmer s'il reste CPU ; aucune affirmation de couverture CUDA |
| Champ lointain : `ADDA_CUDA_FARFIELD` | `farfieldPartialsKernel`, `farfieldFinishKernel` | `core_plane_sphere16_full_outputs`, `full_sphere48_scattergrid` | Vérifier nombre de directions, tuiles partielles et réduction finale ; `full_force_sphere16` ne sollicite pas nécessairement ce chemin |
| Sections efficaces : `ADDA_CUDA_CROSSSECTIONS` | `crossSectionPartialKernel`, `crossSectionFinishKernel` | `core_plane_sphere16_full_outputs`, `full_force_sphere16` | Vérifier dispatch, réduction, matériaux et valeurs Cext/Cabs ; ne pas conclure convergence absolue de Csca issue de Romberg |
| Forces : `ADDA_CUDA_FORCE` | `radiationForcePairsKernel`, `radiationForceFinishKernel` | `smoke_plane_sphere8_force`, `core_force_ellipsoid12`, `full_force_sphere16` | Vérifier toutes composantes des forces par dipôle ainsi que Cpr/RadForce ; calcul quadratique coûteux à profiler |
| Itérations Krylov | `qmr*Kernel`, `iter*Kernel` | `smoke_qmr_sphere8_fields`, `core_qmr2_12`, familles BiCGSTAB/GPBiCGSTAB Full | Correspondance entre solveur choisi et kernels effectivement appelés, cas de convergence/breakdown |
| Préconditionneurs Lanier | `lanier*Kernel`, `materialProjectionKernel` | Pas de cas explicite Lanier dans les 43 identifiants du manifeste | Tests dédiés des variantes box/full/nested/Schwarz/Schur, avec observation des kernels |
| Conversion FP32 vers FP64 | `convertComplexF32ToF64Kernel`, `convertComplexPairF32ToF64Kernel` | Exécutions FP32 concernées par les sorties/réductions | Vérifier que ces fonctions sont réellement appelées dans le parcours retenu |

Les associations entre `case.flags` et `candidate_paths` du JSON sont **des hypothèses de couverture statique**. Le mode mémoire est sélectionné par l'exécutable et la configuration CMake, pas nécessairement par les options ADDA d'un cas. Les cases combinées activant les cinq commutateurs `ADDA_CUDA_GREEN_FUSED`, `ADDA_CUDA_ILLUMINATION`, `ADDA_CUDA_FARFIELD`, `ADDA_CUDA_CROSSSECTIONS`, `ADDA_CUDA_FORCE` ne provoquent que les opérations physiquement applicables au cas. Ainsi, un PASS numérique d'un cas de forces ne prouve pas un lancement du kernel farfield.

## Vérification des outils et stratégie de couverture dynamique

La commande `ncu --version` fonctionne sur ce poste : **NVIDIA Nsight Compute CLI 2025.2.0.0**, à `C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.2.0\ncu.BAT`. `nv-nsight-cu-cli` et `cuda-gdb` ne sont pas trouvés dans `PATH` au moment du contrôle. L'absence dans `PATH` ne démontre pas l'absence physique de ces programmes. Aucun profilage GPU n'a été lancé pendant cet audit pour ne pas concurrencer les campagnes de validation.

Pour établir la **couverture des kernels** (et non des lignes), exécuter une campagne courte identifiée par cas, précision et variante avec Nsight Compute, par exemple :

```powershell
ncu --target-processes all --kernel-name-base function --csv --page raw `
  -o tests/coverage_runs/ncu_full_plane_fp64 `
  .\build_farfield_cuda_debug\bin\adda_cuda.exe -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -dir tests/coverage_runs/full_plane_fp64
```

Créer au préalable les répertoires de sortie et adapter les arguments aux prérequis validés du runner officiel. Cette commande est **un exemple à ajuster et à exécuter ultérieurement**, pas une commande déjà exécutée. Pour un résultat fiable, identifier chaque kernel réellement lancé à partir de la liste des kernels du profil, distinguer les DLL split/mono et le FP32/FP64, stocker les noms démanglés, la configuration de lancement, la version des binaires et les journaux de provenance. Une seule expérience `--set full` peut être extrêmement coûteuse ; commencer avec les métriques de base et des filtres de kernels, puis enregistrer le rapport `.ncu-rep`.

La **couverture des lignes source CUDA** exige en plus une compilation avec les informations de ligne (`nvcc -lineinfo`), l'association PC/SASS ↔ lignes par Nsight Compute Source Counters, et une mesure explicitement disponible pour l'architecture et les permissions du GPU. Les métriques `smsp__sass_*` concernent les instructions exécutées et ne produisent pas automatiquement un taux de couverture des lignes C/C++. Les branches non empruntées et code inliné peuvent être difficiles à attribuer. Il faut donc publier séparément : kernels observés / kernels compilés, lignes pour lesquelles un PC exécuté a été observé / lignes instrumentables, et chemins/branches manquants. **Aucun taux de 100 % n'est justifié par le présent audit**.

## Priorités de validation complémentaires

1. Profilage court sur 6 exécutables CUDA (FULL/SLICE/LOW_MEM FP64 et FP32) en évitant absolument les deux combinaisons surface + slice/low_mem non utilisables ; répéter pour split et monolithique quand les binaires sont disponibles.
2. Vérifier par traces les bascules Green, illumination, farfield, sections et forces, et l'absence de faux positif quand une fonctionnalité n'est pas sollicitée par le cas.
3. Compléter explicitement préconditionneurs Lanier et les chemins dipôle qui ne sont pas attestés par le manifeste, puis cas surface uniquement en FULL.
4. Ajouter des traces sources avec `-lineinfo` dans un build isolé après la validation numérique, en sauvegardant provenance SHA et fichiers Nsight ; rapprocher chaque kernel des fonctions ABI utilisées.

Ce document et le JSON servent de **plan de mesure**. Les PASS du banc officiel restent des preuves de concordance des résultats physiques, distinctes de la couverture des lignes CUDA.
