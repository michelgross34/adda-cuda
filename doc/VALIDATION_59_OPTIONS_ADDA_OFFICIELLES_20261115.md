# Couverture des 59 options de l'ADDA officiel — 15 novembre 2026

Référence immuable : ADDA 1.5.0-alpha3, commit `8f550a7786bd4cff5abf3cb2f2180690a08e1157`, `adda-8f550a7\src\param.c` (SHA256 `a5f2f917b791a9f36fad70b8c3337563f9e37b9a383e384d31084c928e291a74`).

**59/59 options officielles exercées (100 % de l'inventaire CLI)** : **51 PASS_NUMERIC**, **8 PASS_OPERATIONAL**, 0 SKIP, 0 FAIL. Ces statuts sont appuyés par des résultats déjà exécutés, vérifiés sans relancer les calculs. PASS_OPERATIONAL n'est pas une preuve de parité numérique directe.

| Option | Statut | Domaine | Scénario | Variante | Preuve / rapport | Exclusions |
|---|---|---|---|---|---|---|
| -alldir_inp | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_csca | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -anisotr | PASS_NUMERIC | scientific physics/solver/output | core_anisotropic_sphere12 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -asym | PASS_NUMERIC | scientific physics/solver/output | option_asymmetry_alldir | adda_cuda | tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json |  |
| -beam | PASS_NUMERIC | scientific physics/solver/output | smoke_gaussian_lminus8 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -beam_center | PASS_NUMERIC | scientific physics/solver/output | smoke_dipole8 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -chp_dir | PASS_OPERATIONAL | checkpoint save/resume | independent per-engine private checkpoint + CrossSec-Y | official_ocl, cuda_fp64_split_fortran, cuda_fp32_split_fortran | doc/CHECKPOINT_OPTIONS_OFFICIELLES_20261115.md |  |
| -chp_load | PASS_OPERATIONAL | checkpoint save/resume | independent per-engine private checkpoint + CrossSec-Y | official_ocl, cuda_fp64_split_fortran, cuda_fp32_split_fortran | doc/CHECKPOINT_OPTIONS_OFFICIELLES_20261115.md |  |
| -chp_type | PASS_NUMERIC | scientific physics/solver/output | option_checkpoint_always | adda_cuda | tests/results_validation_cuda_ocl_official_options_checkpoint_single_20261115/results.json |  |
| -chpoint | PASS_NUMERIC | scientific physics/solver/output | option_checkpoint_time | adda_cuda | tests/results_validation_cuda_ocl_official_options_checkpoint_single_20261115/results.json |  |
| -Cpr | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_force | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -Csca | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_csca | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -dir | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -dpl | PASS_NUMERIC | scientific physics/solver/output | option_dpl | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -eps | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -eq_rad | PASS_NUMERIC | scientific physics/solver/output | option_eq_rad | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -gpu | PASS_OPERATIONAL | OpenCL device | official OpenCL ocl:gpu0 exit=0 with expected output marker | official_ocl | doc\COVERAGE_OPTIONS_OPERATIONNELLES_20261115.md | -gpu is OpenCL-only; no CUDA -gpu parity |
| -granul | PASS_OPERATIONAL | stochastic granules | 3 operational engines, two fixed-geometry numeric PASS; independent random direct FAIL retained | official_ocl, adda_cuda, adda_cuda_single | tests\results_validation_granule_operational_20261115\REPORT.md | random independent realizations are not numerically comparable |
| -grid | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -h | PASS_OPERATIONAL | CLI metadata | official OpenCL ocl:help exit=0 with expected output marker | official_ocl | doc\COVERAGE_OPTIONS_OPERATIONNELLES_20261115.md |  |
| -init_field | PASS_NUMERIC | scientific physics/solver/output | option_init_zero | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -int | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -int_surf | PASS_NUMERIC | scientific physics/solver/output | full_surface_img_sphere8 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -iter | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -jagged | PASS_NUMERIC | scientific physics/solver/output | option_jagged | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -lambda | PASS_NUMERIC | scientific physics/solver/output | option_lambda | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -m | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -maxiter | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -no_reduced_fft | PASS_NUMERIC | scientific physics/solver/output | core_non_reduced_sphere12 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -no_vol_cor | PASS_NUMERIC | scientific physics/solver/output | option_no_vol_cor | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -ntheta | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_ellipsoid8_oblique | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -opt | PASS_NUMERIC | scientific physics/solver/output | option_opt_mem | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -orient | PASS_NUMERIC | scientific physics/solver/output | option_orient_euler | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -phi_integr | PASS_NUMERIC | scientific physics/solver/output | option_phi_integr_grid | adda_cuda | tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json |  |
| -pol | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -prognosis | PASS_OPERATIONAL | dry-run estimation | official OpenCL ocl:-prognosis exit=0 with expected output marker | official_ocl | doc\COVERAGE_OPTIONS_OPERATIONNELLES_20261115.md |  |
| -prop | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_ellipsoid8_oblique | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -recalc_resid | PASS_NUMERIC | scientific physics/solver/output | option_recalc_resid | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -rect_dip | PASS_NUMERIC | scientific physics/solver/output | option_rect_dip_igtso | adda_cuda | tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json |  |
| -save_geom | PASS_NUMERIC | scientific physics/solver/output | option_sg_format | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -scat | PASS_NUMERIC | scientific physics/solver/output | core_scat_fin_sphere16 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -scat_grid_inp | PASS_NUMERIC | scientific physics/solver/output | core_plane_sphere16_full_outputs | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -scat_matr | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -scat_plane | PASS_NUMERIC | scientific physics/solver/output | option_scat_plane_only | adda_cuda | tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json |  |
| -sg_format | PASS_NUMERIC | scientific physics/solver/output | option_sg_format | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -shape | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -size | PASS_NUMERIC | scientific physics/solver/output | option_size | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -so_buf | PASS_NUMERIC | scientific physics/solver/output | option_stdout_no_buffer | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -store_beam | PASS_NUMERIC | scientific physics/solver/output | smoke_gaussian_lminus8 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -store_dip_pol | PASS_NUMERIC | scientific physics/solver/output | smoke_qmr_sphere8_fields | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -store_force | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_force | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -store_grans | PASS_OPERATIONAL | stochastic granules | 3 operational engines, two fixed-geometry numeric PASS; independent random direct FAIL retained | official_ocl, adda_cuda, adda_cuda_single | tests\results_validation_granule_operational_20261115\REPORT.md | random independent realizations are not numerically comparable |
| -store_int_field | PASS_NUMERIC | scientific physics/solver/output | smoke_qmr_sphere8_fields | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -store_scat_grid | PASS_NUMERIC | scientific physics/solver/output | core_plane_sphere16_full_outputs | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -surf | PASS_NUMERIC | scientific physics/solver/output | full_surface_img_sphere8 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -sym | PASS_NUMERIC | scientific physics/solver/output | smoke_plane_sphere8_bcgs2 | adda_cuda | tests/results_validation_cuda_ocl_official_8f550a7_full_mono_fortran_6variants_20261115/results.json |  |
| -test | PASS_NUMERIC | scientific physics/solver/output | option_test_folder | adda_cuda | tests/results_validation_cuda_ocl_official_options_expanded_20261115/results.json |  |
| -V | PASS_OPERATIONAL | CLI metadata | official OpenCL ocl:version exit=0 with expected output marker | official_ocl | doc\COVERAGE_OPTIONS_OPERATIONNELLES_20261115.md |  |
| -vec | PASS_NUMERIC | scientific physics/solver/output | option_asymmetry_alldir | adda_cuda | tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json |  |
| -yz | PASS_NUMERIC | scientific physics/solver/output | option_yz_only | adda_cuda | tests/results_validation_cuda_ocl_official_options_corrections_20261115/results.json |  |

## Preuves additionnelles et limites

- Checkpoint : `-chp_dir` et `-chp_load`, cycle save/resume réel sur OpenCL officiel, CUDA FP64/FP32 split Fortran, fichiers chp.0 et marqueurs de reprise, parité numérique CrossSec-Y.
- Granules : `-granul` et `-store_grans`, trois moteurs stochastiques opérationnels et deux comparaisons physiques PASS après replay de la même géométrie officielle figée. **Les deux anciens FAIL de comparaison directe entre géométries aléatoires indépendantes restent FAIL.**
- `-V`, `-h`, `-gpu`, `-prognosis` : contrôles d'exécution officiels OpenCL ; **`-gpu` n'est pas revendiqué sur CUDA**.
- `-precon`, `-reliable_resid`, `-reliable_resid_force_restart` sont des extensions CUDA absentes des 59 options officielles.

## Sous-options et couverture dynamique indépendante

Inventaire source : **22** géométries `-shape`, **13** illuminations `-beam`, **11** polarisabilités `-pol`. Ces chiffres indiquent les variantes déclarées dans le code officiel, et ne constituent pas une preuve que chaque sous-option a une comparaison numérique PASS.

La campagne gcov C99 distincte comprend **134 cas**, **83.00 % des lignes** (6987/8418) et **63.64 % des branches** (3033/4766). La couverture C99 CPU ne mesure pas les lignes des kernels CUDA.

## Vérification reproductible sans calcul

```powershell
python tests/validate_59_official_options_20261115.py --verify
```

Le mode `--verify` contrôle le commit officiel, les 59 noms, les manifestes numériques, les fichiers et leurs SHA256, les marqueurs checkpoint, les contrôles stochastiques, la présence des preuves opérationnelles et l'intégrité du JSON/Markdown créé. Il ne modifie aucun résultat et ne lance aucun solveur.

Les commandes et métriques par cas figurent dans les `results.json` originaux et leurs rapports associés ; le JSON consolidé expose la provenance et le scénario de chaque option.

## Lanceur PowerShell
Depuis tout répertoire : `powershell -NoProfile -ExecutionPolicy Bypass -File E:\msna6\test_chat_on_steroid\adda-cuda\tests\run_validation_59_options.ps1` pour vérifier les preuves historiques sans calcul. Le paramètre `-Reexecute` démarre une nouvelle campagne numérique physique dans un dossier unique et ne revendique pas une nouvelle validation des huit options opérationnelles.
