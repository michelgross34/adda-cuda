# Validation scientifique des options propres au port CUDA — 15 novembre 2026

## Périmètre, référence et principe

Options absentes de l'ADDA officiel au commit **8f550a7786bd4cff5abf3cb2f2180690a08e1157** : `-precon`, `-reliable_resid`, `-reliable_resid_force_restart`. Leur interprétation est issue de `src/param.c` et `src/iterative.c` du port CUDA. L'exécutable OpenCL indépendant est `build_reference_adda_8f550a7/release/bin/adda_ocl.exe` ; sa provenance est vérifiée en exigeant le checkout officiel propre, son SHA Git exact, les options CMake de la référence et le répertoire de build officiel. Les deux candidats sont `build_validation_bessel_fortran/bin/adda_cuda.exe` (FP64) et `adda_cuda_single.exe` (FP32), avec cache CMake confirmant **split=ON**, **NO_FORTRAN=OFF**.

Le validateur dédié est `tests/validate_cuda_only_options_20261115.py`. Chaque candidat reprend **les mêmes équations physiques et paramètres** que l'OpenCL officiel : sphère, `-grid 16`, `-m 2.0 0.5`, `-iter bcgs2`, `-eps 6`, `-int poi`, `-pol ldr`, `-sym no`, `-store_int_field`. L'option propre à CUDA est ajoutée **uniquement** au candidat, jamais à la référence. Une exécution CUDA sans option sert de contrôle supplémentaire.

Les fichiers `CrossSec-X/Y`, `IntField-X/Y`, les résidus des deux polarisations, les critères de convergence et les schémas de données sont comparés par le validateur scientifique existant `tests/compare_results.py`, **sans modifier ses tolérances** : le profil de tolérances est celui de `smoke_qmr_sphere8_fields` dans `tests/validation_cases.json`. La comparaison exige également les sorties du contrôle CUDA sans option. Le statut PASS exige enfin une preuve d'activation dans les logs, ou, pour `-precon none`, une preuve de désactivation (absence de tout préconditionneur avec la même sortie physique).

## Résultats exécutés

| Candidat | Option | Statut | Preuve et interprétation |
|---|---|---|---|
| FP64 split Fortran | `-precon none` | **PASS** | Contrôle négatif, aucun préconditionneur déclaré, convergence et comparaisons réussies |
| FP64 split Fortran | `-precon lanier` | **FAIL** | Marqueur d'initialisation Lanier présent ; les valeurs de sections et champs passent, mais **résidus X/Y trop différents** suivant le ratio maximal strict 5 |
| FP64 split Fortran | `-reliable_resid` | **SKIP** | Contrôleur spécifique CUDA FP32, aucune activation attendue FP64 |
| FP64 split Fortran | `-reliable_resid_force_restart` | **SKIP** | Même limite FP32 |
| FP32 split Fortran | `-precon none` | **PASS** | Contrôle négatif, aucune activation préconditionneur, parité scientifique et convergence |
| FP32 split Fortran | `-precon lanier` | **PASS** | Initialisation Lanier explicitement journalisée, absent du contrôle sans option ; comparaison réussie |
| FP32 split Fortran | `-reliable_resid` | **PASS** | Deux contrôles explicites du résidu vrai, absents du contrôle sans option ; comparaison réussie |
| FP32 split Fortran | `-reliable_resid_force_restart` | **FAIL** | Deux contrôles du résidu vrai, tous deux concluent à la convergence à l'itération 11 ; aucun `restarted` observé. La physique est conforme, mais **l'activation de la branche restart n'est pas démontrée** |

**Bilan de la campagne initiale : 4 PASS, 2 FAIL, 2 SKIP.** Tous les résultats, commandes exactes, SHA256 EXE/DLL, critères de comparaison, champs, sections, résidus et logs sont préservés dans `tests/results_validation_cuda_only_options_20261115/summary.json`, `report.md` et les dossiers d'exécution.

**Campagne complémentaire ciblée : 1 PASS et 1 FAIL.** Le cas `hard_probe_fp32_restart`, en `-grid 24 -m 3.0 0.2 -eps 6 -iter bcgs2`, démontre réellement **11 redémarrages Krylov** parmi 13 contrôles du résidu vrai, aux itérations périodiques 20/40/60/80 etc. La comparaison avec l'OpenCL officiel **réussit** avec les tolérances existantes, y compris les champs et résidus. Les commandes, SHA, valeurs, marqueurs et comparaison sont archivés sous `tests/results_validation_cuda_only_options_20261115/hard_probe_fp32_restart/summary.json`. Ce cas **valide l'activation effective** de `-reliable_resid_force_restart` en FP32, même si le scénario initial à convergence rapide demeure FAIL pour absence de restart observé.

Le cas supplémentaire `lanier_fp64_probe`, en `-grid 16 -m 1.5 0.1 -eps 4`, confirme que l'initialisation Lanier FP64 est effective mais révèle un **FAIL de parité des champs internes** : écart global normalisé maximal `1,170675e-4` sur `IntField-X/Y`. Son enregistrement est sous `tests/results_validation_cuda_only_options_20261115/lanier_fp64_probe/summary.json`. Aucune tolérance n'a été élargie.

La divergence FP64 Lanier est un **échec au seuil de résidu relatif**, et non une divergence des sections ou champs. Exemples X : résidu officiel `3.8841444433e-7`, candidat `3.2251310162e-8`, ratio **12,04** pour un maximum autorisé de **5** ; Y : ratio **12,06**. Le résidu du préconditionné est plus petit, mais les tolérances ne sont pas élargies pour masquer le FAIL.

L'option `-reliable_resid_force_restart` implique `-reliable_resid`, mais le code accepte directement un résidu vrai convergé sans redémarrage inutile. Les deux polarisations du scénario initial atteignent cette condition à l'itération 11, avant le premier contrôle périodique à 20 itérations. La campagne ciblée à grille 24 démontre ensuite effectivement la branche forcée sans changer le code.

## Commande de reproduction

Depuis `E:\msna6\test_chat_on_steroid\adda-cuda`, sur une machine avec GPU CUDA et OpenCL officiels fonctionnels :

```powershell
python tests/validate_cuda_only_options_20261115.py --output tests/results_validation_cuda_only_options_20261115_reprise
```

Le validateur refuse d'écraser un répertoire de résultats existant. Les valeurs par défaut visent les exécutables officiels et CUDA Fortran split identifiés ci-dessus ; les options `--official`, `--cuda-dir` et `--timeout` permettent de préciser les chemins et délais. Aucun `src`, ancien script, ancien rapport ou ZIP n'a été modifié.

Pour rejouer uniquement le cas ayant effectivement activé le restart :

```powershell
python tests/validate_cuda_only_options_20261115.py --output tests/results_validation_cuda_only_options_20261115_restart_reprise --precision fp32 --only reliable_resid_force_restart --grid 24 --mreal 3 --mimag 0.2 --eps 6 --timeout 240
```

## Prochain objectif expérimental

Pour Lanier FP64, investiguer les résidus de convergence et l'écart aux champs internes avec des paramètres homogènes, en conservant les tolérances scientifiques officielles. La validation explicite du restart forcé en FP32 est désormais acquise sur le scénario ciblé à grille 24.
