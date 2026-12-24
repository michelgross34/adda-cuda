# Validation ADDA officielle OpenCL ↔ CUDA — état au 15 novembre 2026

**Statut : validation partielle documentée ; Full split Fortran six variantes brut terminé et réconcilié, Full monolithique six variantes terminé.** Ce document ne constitue ni un certificat de conformité exhaustive ni une annonce de 100 % de réussite sur toutes les fonctionnalités. Les nombres ci-dessous sont des **comparaisons** et non un nombre de fonctionnalités distinctes ; le résultat réconcilié est une relecture des mêmes exécutions brutes. Une campagne qui contient des FAIL n'est pas validée dans son ensemble ; les SKIP ne sont jamais comptés comme des PASS. Une réconciliation de capacités transforme éventuellement un FAIL en SKIP documenté, jamais en PASS.

## 1. Origine et traçabilité de la référence indépendante

| Élément | Preuve / chemin absolu |
|---|---|
| Dépôt de travail | `E:\msna6\test_chat_on_steroid\adda-cuda` |
| Source officielle indépendante | `https://github.com/adda-team/adda.git` |
| Commit ADDA officiel v1.5.0-alpha3 | `8f550a7786bd4cff5abf3cb2f2180690a08e1157` |
| Checkout officiel | `E:\msna6\test_chat_on_steroid\adda-cuda\adda-8f550a7` |
| Build officiel OpenCL Release | `E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release` |
| Exécutable indépendant | `E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe` |
| SHA256 officiel dans manifests | `ffdb1d82e987b552637996dd1235c14501825a71b0450e1db3eda2b3ffb86f09` |
| CMake officiel | `E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\CMakeCache.txt` |
| CUDA split Debug | `E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin` |
| CUDA monolithique Debug | `E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_mono_debug\bin` |
| Référence CPU Debug | `E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cpu_reference\bin` |
| Code source comparateur | `E:\msna6\test_chat_on_steroid\adda-cuda\tests\compare_results.py` |
| Définition des cas | `E:\msna6\test_chat_on_steroid\adda-cuda\tests\validation_cases.json` |
| Pilote Python / PowerShell | `E:\msna6\test_chat_on_steroid\adda-cuda\tests\run_validation_cuda_ocl.py` et `E:\msna6\test_chat_on_steroid\adda-cuda\tests\run_validation_cuda_ocl.ps1` |

La provenance officielle est déclarée `verified: true`, `git_clean: true` dans les manifests correspondants ; le commit du checkout a également été contrôlé par `git rev-parse HEAD`. La référence officielle est construite dans `build_reference_adda_8f550a7` : elle ne doit pas être confondue avec les anciens exécutables OpenCL de `E:\msna6\adda-master` ou avec `build_validation_opencl/out/bin/adda_ocl.exe`, qui provient du code du dépôt porté.

Le Full v3 associe l'exécutable CUDA `build_farfield_cuda_debug/bin/adda_cuda.exe` au SHA256 `28896bd4efef6351df435abd3575f89f9543e65485e9a8e4ed93b246f576aca0`. Sa DLL `adda_cuda_backend.dll` porte le SHA256 `3d43c95d7b75fda50ea29d84e5411960a51008990143dff5bfb384f146021053` dans les preuves d'exécution. Les builds comparés sont principalement **OpenCL Release** et **CUDA Debug**, ce qui limite toute conclusion de performance brute.

## 2. Bilan des campagnes enregistrées

| Dossier sous `tests/` | Profil / périmètre | PASS | FAIL | SKIP |
|---|---|---:|---:|---:|
| `results_validation_cuda_ocl_smoke_v1` | Smoke initial | 8 | 0 | 0 |
| `results_validation_cuda_ocl_core_v1` | Core initial | 24 | 1 | 0 |
| `results_validation_cuda_ocl_core_v2` | Core corrigé initial | 25 | 0 | 0 |
| `results_validation_cuda_ocl_full_v1` | Full initial | 40 | 1 | 2 |
| `results_validation_cuda_ocl_full_v2` | Full initial corrigé | 41 | 0 | 2 |
| `results_validation_cuda_ocl_official_8f550a7_smoke_v1` | Smoke **officiel**, 8 cas | **8** | **0** | **0** |
| `results_validation_cuda_ocl_smoke_6variants_v1` | Smoke, six CUDA, 8 cas | **48** | **0** | **0** |
| `results_validation_cuda_ocl_official_8f550a7_full_v1` | Full officiel première tentative | 26 | 5 | 0 |
| `results_validation_cuda_ocl_official_8f550a7_full_v2` | Full officiel deuxième tentative | 36 | 7 | 0 |
| `results_validation_cuda_ocl_official_8f550a7_full_v3` | Full officiel, 43 cas, FP64 split full | **36** | **1** | **6** |
| `results_validation_cuda_ocl_official_8f550a7_core_6variants_20261115` | Core officiel, 25 cas × 6 variantes | **124** | **14** | **12** |
| `results_validation_cuda_ocl_official_8f550a7_core_corrections_20261115` | Corrections ciblées, 5 cas × 6 variantes | **28** | **0** | **2** |
| `results_validation_cuda_ocl_official_8f550a7_full_fortran_6variants_20261115` | **Full split Fortran brut**, 43 cas × 6 variantes | **212** | **8** | **38** |
| `results_validation_cuda_ocl_official_8f550a7_full_fortran_reconciled_20261115` | **Full split Fortran dérivé par re-comparaison**, 43 cas × 6 ; mêmes exécutions brutes | **212** | **0** | **46** |
| `results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115` | **Full monolithique Fortran**, 43 cas × 6 variantes | **212** | **0** | **46** |
| `results_validation_cuda_ocl_official_8f550a7_combined_split_20261115` | **Optionnels actifs**, diffusion split, 1 cas × 6 | **6** | **0** | **0** |
| `results_validation_cuda_ocl_official_8f550a7_combined_mono_20261115` | **Optionnels actifs**, diffusion mono, 1 cas × 6 | **6** | **0** | **0** |
| `results_validation_cuda_ocl_official_8f550a7_combined_force_split_20261115` | **Optionnels actifs**, forces split, 1 cas × 6 | **6** | **0** | **0** |
| `results_validation_cuda_ocl_official_8f550a7_combined_force_mono_20261115` | **Optionnels actifs**, forces mono, 1 cas × 6 | **6** | **0** | **0** |

Chaque dossier possède `REPORT.md`, `results.json` et `run_manifest.json`. Les résultats historiques ne doivent **pas être additionnés** : les campagnes reproduisent des scénarios, et les corrections recouvrent partiellement des échecs antérieurs. Les valeurs ci-dessus proviennent des synthèses enregistrées et ont été recoupées avec les champs `cases[].comparisons` des principaux manifests officiels.

### Core corrections : détail contrôlé

La campagne `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_core_corrections_20261115` teste cinq cas, chacun contre six variantes CUDA : orientation d'ellipsoïde, import multicouche, géométrie enrobée analytique, prescription de diffusion et FFT non réduite. **28 PASS, 0 FAIL, 2 SKIP**. Quatre familles ont 6/6 PASS ; la FFT non réduite est à 4 PASS et 2 SKIP. Ces deux exclusions restent des limites de couverture, sans reclassement artificiel en succès. Les corrections ont leur propre preuve ; le rapport Core initial (124/14/12) reste conservé en tant qu'historique.

### Full v3 : un échec réel, six solveurs sans référence

Les 36 comparaisons réussies incluent diverses géométries, matériaux, anisotropie, import DDSCAT, illumination plane/Gauss/dipôle, interactions `poi`/`fcd`/`fcd_st`/`igt_so`/`nloc`/`nloc_av`, surfaces `img` et `som`, champs, diffusion et forces. Le cas `full_besselCS_sphere8` est **FAIL** : OpenCL officiel exécute le cas et produit des fichiers, mais CUDA se termine par code 1, message exact `ERROR: Beam type 'besselCS' is not supported`, sans journal ADDA CUDA. Il ne faut pas masquer cet écart fonctionnel.

Les six **SKIP** concernent `bicgstab2`, `bicgstab4`, `bicgstab8`, `bicgstab12`, `gpbicgstab2`, `gpbicgstab4` : le banc signale `Unsupported by this OpenCL build: official-upstream-solver`. Cela signifie **comparaison indépendante impossible pour ces cas avec ce build officiel**, et ne prouve ni leur bon fonctionnement ni leur échec dans CUDA.

## 3. Variantes, précisions et activation réelle des fonctionnalités

| Variante | Précision | Mémoire / code | Binaire dans `build_farfield_cuda_debug/bin/` |
|---|---|---|---|
| Full | FP64 | split | `adda_cuda.exe` |
| Full | FP32 | split | `adda_cuda_single.exe` |
| Slice | FP64 | split | `adda_cuda_slice.exe` |
| Slice | FP32 | split | `adda_single_slice.exe` |
| Low-memory | FP64 | split, slice + low_mem | `adda_low_mem_double.exe` |
| Low-memory | FP32 | split, slice + low_mem | `adda_low_mem.exe` |

La famille monolithique possède les six mêmes noms d'exécutables dans `build_farfield_cuda_mono_debug/bin/`, avec une organisation différente du backend. Le Smoke six variantes réussit **48/48** contre la référence officielle OpenCL FP64 ; cela ne constitue pas un test contre un binaire OpenCL FP32 indépendant. Le Full officiel v3 compare principalement la variante **FP64 full split**. Il serait donc incorrect d'attribuer ses 36 PASS à toutes les variantes.

**Point d'interprétation essentiel :** dans le banc officiel, les variables d'activation optionnelle `ADDA_CUDA_GREEN_FUSED`, `ADDA_CUDA_GREEN_POINT`, `ADDA_CUDA_GREEN_FFT`, `ADDA_CUDA_ILLUMINATION`, `ADDA_CUDA_ILLUMINATION_GAUSSIAN`, `ADDA_CUDA_ILLUMINATION_DIPOLE`, `ADDA_CUDA_FARFIELD`, `ADDA_CUDA_CROSSSECTIONS` et `ADDA_CUDA_FORCE` sont toutes fixées à **`0`** dans les `environment_features` des exécutions observées. Le banc officiel vérifie donc la voie CUDA **MatVec** et la cohérence des résultats scientifiques produits par le frontend, mais **pas l'exécution simultanée de tous ces kernels CUDA optionnels**. Il n'est pas scientifiquement exact de qualifier cette campagne, à elle seule, de portage intégral des calculs sur GPU.

## 4. Commandes réelles et reproductibilité

Les commandes exactes exécutées (arguments, ordre, chemins de sortie et variables d'environnement) figurent dans chaque `run_manifest.json`, champs `cases[].runs.ocl.command` et `cases[].runs.<variante>.command`. Deux exemples extraits du Full officiel v3 :

```powershell
& "E:\msna6\test_chat_on_steroid\adda-cuda\build_reference_adda_8f550a7\release\bin\adda_ocl.exe" -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir "E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_v3\smoke_plane_sphere8_bcgs2\ocl"
& "E:\msna6\test_chat_on_steroid\adda-cuda\build_farfield_cuda_debug\bin\adda_cuda.exe" -grid 8 -shape sphere -m 1.5 0.1 -eps 4 -maxiter 250 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -dir "E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_v3\smoke_plane_sphere8_bcgs2\adda_cuda"
```

Le lanceur de campagne est `E:\msna6\test_chat_on_steroid\adda-cuda\tests\run_validation_cuda_ocl.ps1`, le moteur `tests/run_validation_cuda_ocl.py`. Pour reproduire strictement une campagne, prendre les commandes et empreintes de son manifest et vérifier les `required_files`, les codes de sortie, les preuves de GPU, les résidus et les métriques physiques ; ne pas utiliser une simple présence de dossier comme critère PASS. Les journaux identifient le dispositif OpenCL **NVIDIA TITAN V, plateforme NVIDIA CUDA**.

## 5. Observables physiques vérifiées et limites

| Groupe | Fichiers / quantités contrôlées selon les scénarios |
|---|---|
| Résolution | `log`, itérations, produits MatVec, historique et résidu relatif final pour les polarisations X/Y |
| Sections efficaces | `CrossSec-X`, `CrossSec-Y` : `Cext`, `Qext`, `Cabs`, `Qabs` ; `Csca` et `Qsca` quand demandées |
| Champs complexes incidents et internes | `IncBeam-X/Y`, `IntField-X/Y`, `DipPol-X/Y` ; composantes complexes et comparaisons numériques |
| Diffusion angulaire | `ampl_scatgrid`, `mueller_scatgrid`, prescriptions d'angles et matrices de diffusion |
| Diffusion intégrée | `-Csca`, intégration angulaire, `log_int_Csca-X/Y` quand exigés |
| Force / pression de radiation | `-Cpr`, `-store_force`, `Cpr`/`Qpr` et vecteurs `RadForce-X/Y` si demandés |
| Conditions et milieux | anisotropie, objets multicouches, géométries importées, illumination plane/gaussienne/dipôle, substrats selon cas |

Les champs et matrices ne sont exigés **que pour les cas qui les déclarent** dans `expected_outputs`. Un PASS valide les sorties obligatoires de ce cas et les tolérances correspondantes. Les tolérances sont adaptées aux précisions FP64/FP32 et contrôlent les composantes proches de zéro via un seuil absolu, sans les abandonner. Il reste nécessaire de distinguer exactitude relative des résultats comparés, convergence physique d'une intégrale et couverture de toutes les branches possibles.

## 6. Tests indépendants des pipelines CUDA activés

Les preuves distinctes des voies CUDA optionnelles sont répertoriées dans `E:\msna6\test_chat_on_steroid\adda-cuda\doc\PORTAGE_FORCE_RADIATIVE_CUDA_20261115.md` et dans les dossiers :

- `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_force_combined_v1`
- `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_force_combined_variants_v1`
- `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_force_combined_mono_v1`

La synthèse de ces tests rapporte **8/8 pipelines combinés PASS** (six split et deux monolithiques full, en FP64/FP32), **24 groupes** de métriques et **52 sous-comparaisons** par exécutable, soit **416 sous-comparaisons** réussies. Les voies `-Csca -Cpr -store_force` et les sorties de diffusion/champs sont effectivement réunies dans le scénario sphère `12³`. Il s'agit de comparaisons **CPU/CUDA entre routes d'exécution du même programme**, et non d'une campagne officielle OpenCL Full sur toutes les géométries.

**Réserve scientifique :** les logs du pipeline combiné signalent **17 intégrations internes non convergées** et une non-convergence de l'intégrale extérieure `Csca` avec Romberg. Le PASS confirme la cohérence entre chemins aux tolérances choisies ; il ne garantit pas la convergence absolue du calcul de diffusion. Pour lever cette réserve, contrôler la stabilité lors du raffinement des angles, de la quadrature et de la tolérance d'intégration, puis les bilans optiques et les forces longitudinales/transverses.

### Comparaisons officielles supplémentaires avec kernels CUDA optionnels activés

Quatre campagnes **indépendantes ADDA OpenCL officiel ↔ CUDA**, exécutées après le Full général, activent simultanément cinq options CUDA via l'environnement : `ADDA_CUDA_GREEN_FUSED=1`, `ADDA_CUDA_ILLUMINATION=1`, `ADDA_CUDA_FARFIELD=1`, `ADDA_CUDA_CROSSSECTIONS=1`, `ADDA_CUDA_FORCE=1`. Les autres variables `ADDA_CUDA_*` restent à leurs réglages consignés dans chaque `run_manifest.json` (notamment les voies alternatives Green et les illuminations Gauss/dipôle). L'exécutable officiel OpenCL conserve les options CUDA à `0`; ces cinq activations concernent les exécutables CUDA comparés.

| Dossier de campagne sous `tests/` | Cas physique | Split/mono | Résultat |
|---|---|---|---|
| `results_validation_cuda_ocl_official_8f550a7_combined_split_20261115` | `core_plane_sphere16_full_outputs` | Split, six variantes FP64/32 Full/Slice/LOW_MEM | **6 PASS, 0 FAIL, 0 SKIP** |
| `results_validation_cuda_ocl_official_8f550a7_combined_mono_20261115` | `core_plane_sphere16_full_outputs` | Mono, six variantes | **6 PASS, 0 FAIL, 0 SKIP** |
| `results_validation_cuda_ocl_official_8f550a7_combined_force_split_20261115` | `full_force_sphere16` | Split, six variantes | **6 PASS, 0 FAIL, 0 SKIP** |
| `results_validation_cuda_ocl_official_8f550a7_combined_force_mono_20261115` | `full_force_sphere16` | Mono, six variantes | **6 PASS, 0 FAIL, 0 SKIP** |

**Total complémentaire indépendant : 24 PASS, 0 FAIL, 0 SKIP.** Ce total **ne s'ajoute pas aux 424 PASS / 0 FAIL / 92 SKIP** du bilan Full principal : les campagnes ciblées répètent certains scénarios pour caractériser l'activation des kernels optionnels.

Pour la diffusion `core_plane_sphere16_full_outputs`, les marqueurs des logs confirment l'exécution des voies **Green fusionnée, illumination incidente, farfield et réduction des sections efficaces**. Pour `full_force_sphere16`, les marqueurs confirment **Green fusionnée, illumination incidente, sections efficaces et force radiative** ; le kernel farfield reste activable dans l'environnement, mais **n'est pas sollicité** par ce cas physique. Les observables comprennent les sections efficaces, les champs et matrices lorsqu'ils sont demandés, ainsi que `Cpr` et les forces **par dipôle** enregistrées dans `RadForce-X/Y` pour la campagne force. Les comparaisons passent les tolérances déclarées contre les sorties du binaire OpenCL officiel.

Les preuves sont conservées à quatre racines absolues :
`E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_combined_split_20261115`,
`E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_combined_mono_20261115`,
`E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_combined_force_split_20261115` et
`E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_combined_force_mono_20261115`.
Chaque dossier contient `REPORT.md`, `results.json` et `run_manifest.json` (options, commandes, temps, empreintes binaires et marqueurs d'exécution). **La présence de cinq interrupteurs activés ne signifie pas que tous les kernels s'exécutent dans chaque scénario** ; leur sollicitation dépend de la physique demandée. Ces validations ne démontrent pas la convergence absolue de `Csca` lorsque la quadrature Romberg signale une non-convergence.

## 7. Temps observés et gains : périmètres distincts

| Mesure | CPU / OpenCL | CUDA | Rapport |
|---|---:|---:|---:|
| Test force sphère `24³`, rubrique « Other sc.quantities », CPU contre GPU CUDA | 9,455 s | 0,021 s | **450,2×** |
| Même test, durée totale observée CPU contre GPU | 9,918 s | 0,486 s | **20,4×** |
| Full officiel v3, somme des durées `wall_s` des **36 seuls cas PASS**, OpenCL Release contre CUDA Debug | 28,034 s | 24,814 s | **1,13×**, indicatif |
| Exemple officiel `smoke_plane_sphere8_bcgs2`, durée `wall_s` | 0,448 s | 0,491 s | **0,91×** |

Les deux premières mesures proviennent de `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_force_performance_v1\adda_cuda\benchmark.json` et sont rapportées dans la documentation des forces. Le 450,2× mesure **une rubrique de calcul**, non le programme complet ; le 20,4× est la durée globale de ce test. La somme des temps des 36 PASS Full v3 est un agrégat descriptif calculé à partir des `wall_s` du manifest, sans équivalence stricte d'optimisation ni distribution statistique. OpenCL Release et CUDA Debug, coûts de lancement, caches et tailles de cas diffèrent ; ces valeurs **ne sont pas une démonstration de gain de production universel**. Un vrai comparatif de performance réclame deux builds Release contrôlés, répétitions, chronométrage par étape, tailles croissantes et précision comparable.

## 8. Full split Fortran officiel, six variantes : résultat brut terminé

Dossier brut : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_fortran_6variants_20261115`.

Les trois artefacts `REPORT.md`, `results.json` et `run_manifest.json` existent. **43 scénarios × 6 variantes CUDA = 258 comparaisons : 212 PASS, 8 FAIL, 38 SKIP**. Ces chiffres sont ceux de l'exécution **brute** ; ils restent inchangés pour assurer la traçabilité, même en présence d'un rapport de réconciliation ultérieur. Le backend OpenCL indépendant est celui du commit officiel `8f550a7786bd4cff5abf3cb2f2180690a08e1157`, empreinte EXE `ffdb1d82e987b552637996dd1235c14501825a71b0450e1db3eda2b3ffb86f09`.

### Huit FAIL : cause exacte et portée

| Scénario | Variantes touchées (quatre chacune) | Nombre de FAIL |
|---|---|---:|
| `full_surface_img_sphere8` | `adda_cuda_slice`, `adda_single_slice`, `adda_low_mem_double`, `adda_low_mem` | 4 |
| `full_surface_som_sphere8` | `adda_cuda_slice`, `adda_single_slice`, `adda_low_mem_double`, `adda_low_mem` | 4 |
| **Total brut** | **Slice / low_mem FP64 et FP32** | **8** |

Ces huit exécutions CUDA retournent le **code de sortie 1**, avant la production d'un journal ADDA CUDA exploitable. Chaque stderr brut renvoie à `E:/msna6/test_chat_on_steroid/adda-cuda/src/cudamatvec.c:92` et signale `CUDA error`. Pour les deux exécutables Slice, le texte est :

```text
in CUDA slice backend initialization: CUDA slice MatVec v1 does not support
surface mode; use adda_cuda.exe
```

Pour les deux exécutables low_mem, le texte est :

```text
in CUDA low-memory backend initialization: CUDA slice MatVec v1 does not support
surface mode; use adda_cuda.exe
```

Ces messages sont directement présents, pour chaque cas, dans `<dossier brut>/<identifiant du cas>/<nom de variante>.stderr.txt`. Il s'agit d'un **refus explicite de fonctionnalité de l'architecture CUDA Slice/LOW_MEM**, et non d'un écart de valeur physique démontré entre deux sorties calculées. Les modes surface `img` et `som` ne sont **pas validés** dans ces quatre variantes. Les voies full FP64/FP32 restent évaluées séparément dans leurs comparaisons PASS ; un succès full ne lève pas la limitation slice.

### Réconciliation dérivée : classification des exclusions, sans nouvelle simulation

Script : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\reconcile_full_official.py`.

Dossier dérivé : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_fortran_reconciled_20261115`.

La procédure vérifie que la source brute a 43 cas et le bon commit officiel ; elle classe uniquement les refus de capacité explicitement démontrés par les stderr, en conserve les SHA256 et relance **le comparateur sur les fichiers physiques déjà produits** sans exécuter de nouveau programme ADDA. Le dossier dérivé rapporte **212 PASS, 0 FAIL, 46 SKIP**, soit la requalification des huit FAIL bruts en huit SKIP supplémentaires. Les 212 PASS ne sont pas augmentés.

**État documentaire à cette vérification :** le dossier dérivé contient `REPORT.md` et `results.json` portant **212 PASS / 0 FAIL / 46 SKIP** et les informations `reconciliation` ; aucun `run_manifest.json` distinct n'y était présent au contrôle. Les SHA256 de provenance des sorties brutes et des huit stderr sont vérifiés par le packager avant inclusion. Ces données sont des **résultats dérivés**, et non un nouveau Full exécuté ni une preuve que les modes surface Slice/LOW_MEM fonctionnent. Il est interdit de présenter ce compteur comme le résultat brut ou comme un succès intégral des six variantes.

## 9. Full monolithique Fortran, six variantes : campagne terminée

Dossier : `E:\msna6\test_chat_on_steroid\adda-cuda\tests\results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115`.

Le dossier comporte désormais `REPORT.md`, `results.json` et `run_manifest.json` avec **43 scénarios × 6 variantes = 258 comparaisons, soit 212 PASS, 0 FAIL, 46 SKIP**. L'agent principal signale un **code de sortie global 2** pour la campagne ; ce code ne doit pas être assimilé à une exécution entièrement réussie, même si les comparaisons résumées affichent zéro FAIL. Les SKIP conservent leurs raisons dans le rapport et le manifest. Il faut vérifier leur caractère attendu et la politique de code de retour avant de conclure à une validation opérationnelle exhaustive.

| Vérification après exécution | Constat |
|---|---|
| 43 scénarios, six variantes, résultats `REPORT.md` et `results.json` | **Présents, 43 × 6** |
| Compteurs exacts | **212 PASS, 0 FAIL, 46 SKIP** |
| Provenance de chaque exécutable et de sa DLL | **Empreintes et chemins dans le manifest de la campagne** |
| Sorties physiques et logs | **Comparer les preuves de chaque PASS et vérifier les motifs des 46 SKIP** |
| Code de retour global communiqué | **EXIT 2, à qualifier** |

### Bilan des deux voies Full après qualification des exclusions

| Voie Full | Nature de la preuve | PASS | FAIL | SKIP |
|---|---|---:|---:|---:|
| Split réconcilié | **Dérivé** : mêmes exécutions, fichiers physiques re-comparés et huit refus de capacité reclassés | 212 | 0 | 46 |
| Monolithique | **Exécution distincte** sur backend monolithique | 212 | 0 | 46 |
| **Somme des deux matrices de comparaisons** | **N'implique pas deux exécutions Full split** | **424** | **0** | **92** |

Cette somme arithmétique **424 PASS / 0 FAIL / 92 SKIP** ne comprend ni le Full split brut (qui ferait double comptage avec sa réconciliation), ni les campagnes Smoke/Core historiques, ni les 416 sous-comparaisons des pipelines combinés. Elle ne signifie pas que les 92 configurations ignorées ont été calculées, ni que toutes les fonctions CUDA optionnelles ont été exécutées.

## 10. Conclusions démontrées, travail restant

Les tests officiels montrent une concordance numérique large du calcul MatVec CUDA et des sorties physiques pour les cas passés, avec une référence ADDA indépendante identifiée au commit précis. Les campagnes précédentes, les six variantes, les corrections Core et les pipelines CUDA combinés ont chacune un rôle propre et des limites documentées. **Le Full split Fortran brut a 8 FAIL architecturaux surface Slice/LOW_MEM et 38 SKIP ; sa réconciliation documente 46 SKIP, sans valider ces modes.** Le Full monolithique est achevé selon ses fichiers de résultats, avec 212 PASS, aucun FAIL et 46 SKIP, mais son EXIT 2 doit rester visible. Le FAIL Bessel officiel reste tracé dans le Full v3 historique ; les exclusions de solveurs et les deux SKIP des corrections Core demeurent visibles.

Le **Full officiel général** conserve les neuf variables opt-in CUDA à `0`. En complément, quatre campagnes officielles ciblées apportent désormais **24 PASS** avec cinq interrupteurs activés sur leurs scénarios physiques pertinents, en split et en monolithique ; elles démontrent la cohérence des kernels effectivement sollicités. Elles ne constituent **pas** une validation exhaustive de toutes les combinaisons d'options, de géométries, de solveurs et de kernels activés simultanément. Les anciennes preuves CPU/CUDA des pipelines combinés sont distinctes, et les succès numériques ne résolvent pas les alertes de convergence Romberg. Une conclusion globale exige de qualifier les motifs de SKIP et le code de retour monolithique, de démontrer la convergence des observables physiques et de mesurer les performances sur des builds comparables.

**Traçabilité :** les fichiers `REPORT.md`, `results.json`, `run_manifest.json` des dossiers ci-dessus font foi pour les lignes de commande et les chiffres. Le futur paquet autonome est construit par `E:\msna6\test_chat_on_steroid\adda-cuda\scripts\package_validation_cuda_ocl.py` et reste soumis à l'autorisation explicite de création ; aucun résultat provisoire ne doit être requalifié en PASS par le packaging.
