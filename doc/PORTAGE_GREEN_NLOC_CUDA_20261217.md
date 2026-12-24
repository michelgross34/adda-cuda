# ADDA-CUDA — Portage de Green non local (NLOC/NLOC_AV) et fusion cuFFT
**Validation : 17 décembre 2026 — NVIDIA TITAN V 12 GiB, Windows, MinGW 11.2, NVCC/MSVC CUDA 11.8.**

## Objectif et intégration

Le portage conserve les interactions physiques historiques d'ADDA : \`-int nloc Rp\` (nonlocalité gaussienne) et \`-int nloc_av Rp\` (moyenne sur le cube). La référence est \`InterTerm_nloc_both\`, \`gamma_scaled\`, \`AverageGaussCube\` et \`InsideCube\` de \`src/interaction.c\`. **Aucune approximation point-dipole n'est utilisée pour produire le Green NLOC.**

Architecture préservée :

- C99/MinGW : \`src/fft.c\` sélectionne le modèle et orchestre l'appel ; définition de \`nloc_Rp\` dans \`src/param.c\`.
- C ABI opaque pour les complexes C99 : \`src/cudamatvec_backend.h\`.
- \`src/kernel.cu\` : calcul de six composantes sur GPU (kernels \`greenNlocSpatialKernel\`, wrapper \`adda_kernel_greenNlocSpatial\`).
- \`src/wrappermatvec_backend.cpp\` : validation des dimensions, allocations et appel du kernel, puis cuFFT si fusion.
- \`src/cudamatvec_backend.cu\` : backend monolithique équivalent, simple/double précision.
- \`src/kernel.def\`, \`src/cudamatvec_backend*.def\` : exports C ABI pour toutes les variantes.
- Toutes les autres formulations (\`poi\`, \`fcd\`, \`fcd_st\`, \`igt\`, \`igt_so\`, substrat) conservent leurs traitements existants.

Le kernel utilise l'arithmétique FP64 pour les évaluations spéciales (gamma incomplète, erf/erfc, calcul des composantes), avant conversion à \`float complex\` ou \`double complex\` selon le backend.

### Équations conservées

Pour les vecteurs de déplacement \(\mathbf r\ne0\), \(r=|\mathbf r|\), \(u=\mathbf r/r\), \(x=r^2/(2R_p^2)\) :

\[
G_{\mu\nu}=3t_1u_\mu u_\nu-(t_1+t_2)\delta_{\mu\nu}.
\]

Si \(R_p>0\), \`t1\` est calculé par la gamma incomplète d'ordre \(5/2\), avec la même frontière \(x=1\) et le même développement en série que C99. \`t2\` est soit le terme gaussien ponctuel, soit le produit des trois intégrales gaussiennes moyennées dans les voxels. La branche \(R_p=0\) reprend \`1/r³\` et \`InsideCube\` dans le cas moyenné. Le point singulier et le padding restent nuls.

Le tenseur réduit suit le layout historique \`[z][y][x][xx,xy,xz,yy,yz,zz]\`; le champ spectral \`[x][z][y][6]\` utilise les parités y/z et la normalisation \(-1/(N_xN_yN_z)\) déjà validées avec les FFT cuFFT.

## Modes d'exécution

Les **nouvelles fonctionnalités sont désactivées par défaut**. Pour comparer le même binaire avec la référence C99 :

\`\`\`powershell
$env:ADDA_CUDA_GREEN_NLOC = "0"
$env:ADDA_CUDA_GREEN_NLOC_FUSED = "0"
$env:ADDA_CUDA_GREEN_FFT = "0"
\`\`\`

Calcul spatial CUDA seul :

\`\`\`powershell
$env:ADDA_CUDA_GREEN_NLOC = "1"
$env:ADDA_CUDA_GREEN_NLOC_FUSED = "0"
\`\`\`

Calcul spatial CUDA et six cuFFT en deux étapes avec transfert intermédiaire :

\`\`\`powershell
$env:ADDA_CUDA_GREEN_NLOC = "1"
$env:ADDA_CUDA_GREEN_FFT = "1"
\`\`\`

**Calcul fusionné recommandé pour les grandes grilles** : Green spatial + six cuFFT exécutés sur GPU sans retour intermédiaire vers CPU :

\`\`\`powershell
$env:ADDA_CUDA_GREEN_NLOC_FUSED = "1"
\`\`\`

Le chemin fusionné a priorité sur le mode séparé. Le CPU ne récupère que le spectre final.

Restrictions : CUDA séquentiel, libre espace, FFT réduite, voxels cubiques, \`gridY\` et \`gridZ\` pairs, tailles et \`R_p\` valides, pas de \`SPARSE\`, \`PARALLEL\`, \`-surf\` ou \`-rect_dip\`. Hors de ce domaine, le calcul historique CPU reste en vigueur. Une erreur GPU dans le chemin activé produit une erreur explicite plutôt qu'un basculement silencieux.

Journal natif des chemins GPU :

\`\`\`text
Spatial Green backend: CUDA nonlocal (nloc).
Spatial Green backend: CUDA nonlocal (nloc_av).
Green backend: CUDA fused nonlocal (nloc).
Green backend: CUDA fused nonlocal (nloc_av).
\`\`\`

## Validation scientifique exécutée

Tous les tests ont été exécutés sur les binaires Debug construits avec MinGW et NVCC/MSVC. Les sorties de référence et candidates sont celles du **même exécutable**, avec variables de fonctionnalité désactivées / activées.

| Contrôle | Résultat |
|---|---:|
| Compilation des 6 variantes CUDA split et 2 monolithiques | **8/8 réussies** |
| Six composantes spatiales NLOC/NLOC_AV contre NumPy, 4 DLL × 3 grilles × 2 modèles | **24/24 PASS** |
| Spectre complexe 6 composantes fusionné contre ancien CUDA deux étapes et NumPy | **24/24 PASS** |
| ADDA complet, Green spatial CUDA seul, 6 split + 2 monolithiques | **20/20 PASS** |
| ADDA complet, Green spatial CUDA + cuFFT en deux étapes | **4/4 PASS** |
| ADDA complet, Green fusionné, 6 split + 2 monolithiques | **20/20 PASS** |
| ADDA complet avec Green NLOC fusionné + illumination + champs diffusés + sections + forces CUDA activés ensemble (2 split, 2 monolithiques) | **4/4 PASS** |

Les validations intégrées comparent \`CrossSec-X/Y\`, \`IntField-X/Y\`, amplitudes complexes \`ampl_scatgrid\` et matrices \`mueller_scatgrid\`. Les cas incluent sphère, ellipsoïde avec incidence oblique, \`R_p=0\`, les deux modèles NLOC et plusieurs tailles. Les essais combinés contrôlent aussi les forces \`RadForce-X/Y\` et vérifient les marqueurs natifs de routage.

Sur les 24 spectres directs, le résultat **fusionné est identique bit à bit** au résultat CUDA spatial + CUDA FFT séparés (\`max_abs=0\` pour chaque cas). L'écart normalisé par rapport à NumPy reste de l'ordre de \`1e-16\` en FP64 et \`1e-7\` en FP32. Sur les résultats intégrés FP32, l'écart global normalisé reste inférieur à \`2.2e-7\` dans les campagnes de base. La référence OpenCL officielle reste disponible dans le banc général préexistant ; la présente validation isole les nouvelles routines face à C99 et à NumPy.

### Scripts et preuves

\`\`\`powershell
python tests/validate_nloc_spatial_cuda.py
python tests/validate_nloc_fused_spectral_cuda.py
python tests/validate_nloc_pipeline_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --fused --results tests/une_nouvelle_validation
python tests/validate_full_cuda_pipeline_nloc.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --results tests/une_autre_validation
python tests/bench_nloc_cuda.py --grid 32 64 96 --model both --results tests/un_nouveau_benchmark
\`\`\`

Dossiers de preuves : \`tests/results_nloc_spatial_cuda\`, \`results_nloc_fused_spectral\`, \`results_nloc_pipeline_all_v2\`, \`results_nloc_pipeline_mono_v2\`, \`results_nloc_pipeline_cufft_v1\`, \`results_nloc_fused_pipeline_v1\`, \`results_nloc_fused_variants_v1\`, \`results_nloc_fused_mono_v1\`, \`results_nloc_combined_v1\`, \`results_nloc_combined_mono_v1\`, \`results_nloc_benchmark_fused_v2\` (tous sous \`tests/\`).

## Performance mesurée — initialisation Dmatrix, Debug, Titan V

| Modèle | Sphère | CPU C99+FFTW | CUDA spatial séparé + FFTW CPU | CUDA NLOC fusionné (cuFFT GPU) | CPU / fusionné |
|---|---:|---:|---:|---:|---:|
| NLOC | 32³ | 0,028 s | 0,166 s | 0,154 s | 0,18× |
| NLOC | 64³ | 0,301 s | 0,436 s | 0,170 s | **1,77×** |
| NLOC | 96³ | 1,667 s | 1,530 s | 0,226 s | **7,38×** |
| NLOC_AV | 32³ | 0,044 s | 0,164 s | 0,156 s | 0,28× |
| NLOC_AV | 64³ | 0,404 s | 0,430 s | 0,168 s | **2,40×** |
| NLOC_AV | 96³ | 1,966 s | 1,525 s | 0,224 s | **8,78×** |

Le GPU fusionné est moins rapide pour 32³, mais devient nettement plus performant à partir des plus grandes grilles testées. Ce sont les **temps internes \`init Dmatrix\`** : ne pas les présenter comme accélérations du solveur ou du programme complet. Les premiers lancements CUDA peuvent contenir un coût de contexte non représentatif ; la mesure complète de l'application reste utile.

## Limites / suite

- Le calcul de géométries générales reste sur CPU, car son coût est faible dans les benchmarks précédents et sa couverture physique est très large.
- Les prescriptions Green FCD, FCD_ST, IGT, IGT_SO et substrat ne sont **pas** portées dans ce jalon ; la FFT initiale CUDA précédente peut être activée séparément quand elle est compatible.
- Le comportement des très grandes grilles et les besoins réels de VRAM du mode NLOC fusionné restent à profiler.
- Le mode \`nloc_av\` doit préserver les intégrales gaussiennes propres à chaque axe ; il ne peut être remplacé par le modèle point sans changer la physique.
- Les options CUDA expérimentales demeurent opt-in jusqu'à validation Release et contrôle de la mémoire GPU.

## Archivage

Ce jalon est enregistré dans une **nouvelle archive indépendante** sous \`adda-cuda/zip/\`, sans remplacement d'anciennes archives. Elle contient les sources de projet, les fichiers de configuration et C ABI, les nouveaux tests, ce rapport et les résultats JSON/CSV compacts, un diff Git binaire et un manifeste SHA256. Les dossiers de compilation et les gros résultats bruts sont exclus.

