# ADDA-CUDA — Portage et validation des forces radiatives par somme directe
**Rapport scientifique et technique — 15 novembre 2026**

**Dépôt :** `E:\msna6\test_chat_on_steroid\adda-cuda`  
**Jalon :** accélération CUDA de `Frp_mat()` après validation des champs diffusés, de Green spatial/FFT, de la fusion Green+FFT, des sections efficaces et de l'illumination.  
**Statut :** implémentation et validations publiées **PASS** pour les configurations étudiées ; voie CUDA **opt-in**, chemin C99 historique conservé.  
**Traçabilité :** sources, scripts et JSON explicitement désignés ci-dessous. Les résultats ont été lus dans les fichiers réels ; aucun nouveau calcul de référence n'est prétendu dans ce rapport.

## 1. Objet, périmètre scientifique et audit CPU initial

La routine `Frp_mat()` de `src/crosssec.c` calcule la force radiative sur chaque dipôle occupé `j` : une contribution du champ incident et une contribution du champ diffusé, obtenue par somme sur **toutes les paires ordonnées `(j,k)` avec `k != j`**. La méthode historique exécute cette double boucle en C99 sur CPU, avec une complexité arithmétique `O(Ndip²)` et une mémoire auxiliaire plus limitée en mode séquentiel.

Le portage ne change **ni** la physique de la méthode des dipôles discrets (DDA), **ni** le modèle de polarisation, **ni** le solveur, **ni** la définition de la force. Il transfère exclusivement le calcul direct des forces vers des kernels GPU pour le cas physique supporté. Contrairement à une éventuelle méthode FFT sur les gradients du tenseur de Green, ce jalon conserve la **somme directe**, sans approximation supplémentaire ni omission d'interactions.

L'audit général précédent distingue :
- **CPU C99** : géométrie/voxelisation (`src/make_particle.c`), génération des illuminations générales (`src/GenerateB.c`), orchestration, réduction des observables et intégrations Romberg, fichiers `CrossSec-*`/`RadForce-*`/Mueller ; variantes CUDA optionnelles existent pour certains calculs déjà portés.
- **CUDA** : MatVec/cuFFT et opérations du solveur via wrappers C ABI, Green fusionné et, sous activation spécifique, champs diffusés, illumination plane, réductions de sections efficaces et désormais forces radiatives.
- **Frontière CPU/GPU** : les résultats de force restent des `double` sur CPU pour l'assemblage des observables `Cpr`/`Qpr`, les communications historiques et l'écriture des fichiers. Aucun accès disque CUDA n'a été ajouté.

Le code de référence inchangé est `src/crosssec.c`, branche CPU de `Frp_mat()` (approx. lignes 1413–1499 lors de l'audit) ; l'appel amont depuis `src/CalculateE.c` fait intervenir `-Cpr` et, facultativement, `-store_force`.

## 2. Formulation physique reproduite exactement

On note `P_j ∈ ℂ³` la polarisation du dipôle `j`, `E_j^{inc} ∈ ℂ³` son champ incident, `r_j ∈ ℝ³` sa position physique, `k_0 = WaveNum` le nombre d'onde et `p = prop` la direction d'incidence. Les produits scalaires complexes ci-dessous ne sont **pas** des produits hermitiens implicites : chaque conjugaison est écrite explicitement.

Pour chaque paire `j != k` :

\[
\mathbf r_{jk}=\mathbf r_j-\mathbf r_k,\qquad
r=\|\mathbf r_{jk}\|,\qquad
\mathbf n=\mathbf r_{jk}/r,\qquad
a=e^{i k_0 r}.
\]

Les deux coefficients complexes sont exactement ceux du code C99 :

\[
ab_1=\left(\frac{3}{r^4}-i\frac{3k_0}{r^3}-\frac{k_0^2}{r^2}\right)a,
\qquad
ab_2=\left(-\frac{k_0^2}{r^2}+i\frac{k_0^3}{r}\right)a.
\]

Avec la convention `x·y = Σ_c x_c y_c` :

\[
u=\overline{\mathbf P_j}\cdot\mathbf n,\quad
v=\mathbf P_k\cdot\mathbf n,\quad
w=\mathbf P_k\cdot\overline{\mathbf P_j},\quad t=-uv,
\]

\[
\mathbf c_1=(5t+w)\mathbf n+u\mathbf P_k+v\overline{\mathbf P_j},
\qquad
\mathbf c_2=(t+w)\mathbf n.
\]

La force diffusée par paire, composante par composante, vaut :

\[
\mathbf F^{sca}_{jk}
=\frac12\operatorname{Re}\!\left(ab_1\mathbf c_1+ab_2\mathbf c_2\right),
\quad
\mathbf F^{sca}_j=\sum_{k\ne j}\mathbf F^{sca}_{jk}.
\]

La force incidente, valable dans la branche activée uniquement pour l'**onde plane**, vaut :

\[
\mathbf F^{inc}_j
=\frac{k_0}{2}\operatorname{Im}
\!\left(\mathbf P_j\cdot\overline{\mathbf E^{inc}_j}\right)\mathbf p .
\]

Enfin :

\[
\mathbf F_j=\mathbf F^{inc}_j+\mathbf F^{sca}_j,\quad
\mathbf F^{inc}_{tot}=\sum_j\mathbf F^{inc}_j,\quad
\mathbf F^{sca}_{tot}=\sum_j\mathbf F^{sca}_j.
\]

**Points particulièrement sensibles :** signe `r_j-r_k`, phase `exp(+ik_0 r)`, coefficients `ab1/ab2`, facteur `1/2` dans les *deux* contributions, `conj(P_j)` et `conj(Einc_j)` (pas `conj(P_k)`), exclusion `j==k`, distinction `Finc/Fsca` et addition finale `Frp`. Les opérations de référence apparaissent dans `src/crosssec.c` ; les kernels sont dans `src/kernel.cu`, `radiationForcePairsKernel` et `radiationForceFinishKernel`.

La gestion d'une éventuelle paire de positions géométriques identiques `r_j=r_k` n'est pas une nouvelle règle introduite : les deux implémentations reposent sur la même hypothèse DDA de dipôles distincts.

## 3. Architecture, ABI et calcul GPU

### 3.1. Frontend C99 inchangé dans sa conception

`src/crosssec.c` reste compilé en C99/MinGW, sans `cuda_runtime.h`, sans types CUDA dans les structures scientifiques, sans lancement direct de kernels et sans appel CUDA/cuBLAS/cuFFT. Il invoque uniquement le wrapper C ABI documenté dans `src/cudamatvec_backend.h` :

```c
int adda_cuda_radiation_force(
    const void *pvec, const void *einc,
    const double *coords_xyz, size_t ndip,
    double wave_num, const double *prop_xyz,
    double *frp_xyz,
    double finc_tot_xyz[3], double fsca_tot_xyz[3]);
```

- `pvec`, `einc` : chacun `3*ndip` complexes C99 contigus (`float complex` ou `double complex` selon le binaire).
- `coords_xyz` : `3*ndip` coordonnées physiques `double`, provenant de `DipoleCoord`, **pas** d'indices réseau en entier.
- `wave_num`, `prop_xyz` : propriétés physiques conservées.
- `frp_xyz` : optionnel ; `NULL` autorisé si les forces dipôle par dipôle ne sont pas demandées.
- `finc_tot_xyz`, `fsca_tot_xyz` : deux tableaux obligatoires de trois `double`, séparés comme en C99.
- Retour `0` : succès ; non-zéro : erreur fatale propagée par `LogError(...)` avec `adda_cuda_matvec_last_error()`.

Le frontend teste `sizeof(doublecomplex)==2*sizeof(float/double)`, `adda_cuda_backend_real_bytes()` et les multiplications de tailles avant transfert. Il réalise ensuite les deux appels historiques `MyInnerProduct` sur les vecteurs totaux, puis retourne directement. Toute la branche CPU antérieure reste disponible et ses formules n'ont pas été réécrites.

### 3.2. Wrappers et kernels : séparation préservée

| Couche | Fichier | Responsabilité |
|---|---|---|
| Sélection scientifique C99 | `src/crosssec.c` | Conditions physiques, tailles, ABI, opt-in, résultats hôtes |
| Contrat C ABI indépendant de CUDA | `src/cudamatvec_backend.h` | Pointeurs opaques, tailles et statut |
| Mode Windows split | `src/wrappermatvec_backend.cpp` | Allocations, copies H2D/D2H, appels aux wrappers de kernels, erreurs |
| Kernels split NVCC | `src/kernel.cu`, `src/kernel.h`, `src/kernel.def` | Calcul par paires, réduction globale en GPU |
| Mode monolithique NVCC | `src/cudamatvec_backend.cu` | Même contrat C ABI, kernels et orchestrateur assemblés |
| Solveur d'origine | MatVec, cuBLAS, cuFFT existants | **Non modifiés par ce jalon** |

Implémentation GPU : un bloc de **256 threads par dipôle cible** `j` ; chacun parcourt les sources `k` par pas `blockDim.x` et accumule localement les composantes diffusées. Une réduction en mémoire partagée obtient `Fsca_j` ; le premier thread calcule `Finc_j`, écrit six composantes intermédiaires et, si `Frp != NULL`, trois composantes de force totale. Un **deuxième kernel** réduit les six sommes globales en `double`. Pas d'atomiques sur les sommes, pas de calcul des paires côté CPU.

**Précision :** les entrées complexes respectent FP32 ou FP64 selon le backend ; les calculs de paires, produits complexes internes, positions, forces `Frp` et réductions sont exécutés en **FP64 même avec des entrées FP32**. Cela ne rend pas les polarisations FP32 exactes : les erreurs introduites en amont par le solveur et l'arrondi des entrées persistent.

**Mémoire et sûreté :** allocation temporaire GPU pour `P`, `Einc`, positions (`3N` doubles), valeurs partielles (`6N` doubles), totaux (6 doubles) et facultativement `Frp` (`3N` doubles). La mémoire évolue en `O(N)` malgré le temps `O(N²)`. Les wrappers contrôlent notamment `ndip <= INT_MAX`, tailles et valeurs physiques finies, puis libèrent les buffers après l'appel. Le transfert des coordonnées et champs a un coût réel ; l'implémentation ne réutilise pas ici un buffer de paires persistant entre polarisations.

## 4. Activation strictement volontaire et limites de routage

`ADDA_CUDA_FORCE` est **désactivée par défaut** ; seule la valeur exacte `1` sélectionne la nouvelle voie. `0` (ou variable absente) conserve la méthode CPU.

```powershell
$env:ADDA_CUDA_FORCE = "1"   # somme directe de force sur GPU si le cas est admissible
$env:ADDA_CUDA_FORCE = "0"   # somme directe C99 historique, témoin de référence
```

Toutes les conditions doivent être remplies **simultanément** :
1. compilation `ADDA_CUDA`, sans `SPARSE` et sans `PARALLEL` ;
2. mode libre (`!surface`) ;
3. onde plane (`beamtype == B_PLANE`) ;
4. domaine entièrement local (`nvoid_Ndip == local_nvoid_Ndip` et `local_nvoid_d0 == 0`).

Si l'une de ces conditions n'est pas remplie, `Frp_mat()` prend la **branche CPU historique**, même lorsque la variable vaut `1`. Si les conditions sont réunies mais l'appel CUDA échoue, `LogError` est **fatal**, sans fallback silencieux. Un succès GPU écrit exactement :

```text
Radiation force backend: CUDA direct pair sum.
```

Le message est contrôlé pour **chaque polarisation** dans les validateurs. Le routage GPU ne change pas l'écriture `RadForce-X/Y` ni les définitions `Cext.a`, `Csca.g`, `Cpr` et `Qpr`.

## 5. Campagnes de vérification : constat sur artefacts réels

Toutes les campagnes ci-dessous ont été inspectées à partir de leurs `summary.json`, `benchmark.json` ou du journal propre au test. Un résultat « PASS » signifie que le **critère implémenté par le validateur** est satisfait, pas que toutes les configurations physiques d'ADDA ont été démontrées.

### 5.1. Référence mathématique indépendante : 16/16 PASS

Fichiers : `tests/validate_force_kernel_cuda.py` et `tests/results_force_direct/force_vs_numpy.json`.

- **4 DLL** : split/monolithique × FP64/FP32.
- **4 épreuves par DLL** : `ndip = 1`, `17`, `70` sans `Frp` et `70` avec `Frp`.
- Dipôles, champs et positions aléatoires complexes, directions non triviales, calcul de référence **NumPy indépendant en FP64**.
- Contrôles distincts de `Finc_tot`, `Fsca_tot` et, lorsque demandé, `Frp`.
- **16 entrées `passed:true` sur 16** ; écart relatif maximal normalisé observé **7,062 × 10⁻¹⁰** ; écart absolu maximal observé **1,630 × 10⁻⁹** (quantités de tailles différentes). L'arrondi des champs FP32 et les ordres de réduction sont à distinguer d'une erreur de formule.

Le validateur accepte une composante lorsque `erreur_relative <= 1e-9` **ou** `erreur_absolue <= 1e-9` ; les maxima ci-dessus ne constituent pas une borne universelle du noyau hors échantillons.

### 5.2. Intégration ADDA CPU/GPU : 32/32 PASS

Exécutable identique pour chaque paire de calculs ; seul `ADDA_CUDA_FORCE` passe de `0` à `1`. Les **autres voies CUDA optionnelles** (Green, illumination, far-field, réductions de sections efficaces) sont forcées à `0` par `tests/validate_force_cuda.py`, afin d'isoler la force.

| Famille d'exécutables | Précisions et modes | Résumé(s) | Cas PASS |
|---|---|---|---:|
| Split full | `adda_cuda` (FP64), `adda_cuda_single` (FP32) | `tests/results_force_pipeline_v1/<exe>/summary.json` | 8/8 |
| Split slice | `adda_cuda_slice` (FP64), `adda_single_slice` (FP32) | `tests/results_force_variants_v1/<exe>/summary.json` | 8/8 |
| Split low_mem | `adda_low_mem_double` (FP64), `adda_low_mem` (FP32) | `tests/results_force_variants_v1/<exe>/summary.json` | 8/8 |
| Monolithique | `adda_cuda` (FP64), `adda_cuda_single` (FP32) | `tests/results_force_mono_v1/<exe>/summary.json` | 8/8 |
| **Total** | **8 exécutables × 4 cas** | | **32/32** |

Cas : `sphere8`, `ellipsoid12`, `sphere12_nostore` (pas de sortie `Frp`), `sphere16`. Le validateur vérifie la présence du marqueur CUDA **deux fois** pour `force=1`, son absence pour `force=0`, le statut du processus, les valeurs finies, les sections `CrossSec-X/Y` et l'intégralité des lignes des `RadForce-X/Y` disponibles. La règle du comparateur est `relative <= 3e-6` en FP64 / `3e-4` en FP32, ou un plancher absolu adapté (`2e-10` / `2e-6` pour forces et sections). Les `summary.json` de ces huit campagnes contiennent bien **quatre `passed:true` chacun**.

Contrôle additionnel après ajustement ABI : `tests/results_force_after_abi_cleanup_v1/adda_cuda/summary.json` et `.../adda_cuda_single/summary.json`, chacun **2/2 PASS** sur `sphere8` et `ellipsoid12` ; ceci n'est **pas** ajouté artificiellement au total des 32 cas distincts.

### 5.3. Ensemble des voies CUDA activées : 8/8 PASS, split et monolithique FP64/FP32

Sources **examinées avant de conclure** :
- `tests/results_force_combined_v1/adda_cuda/summary.json` : `single:false`, `failures:[]`.
- `tests/results_force_combined_v1/adda_cuda_single/summary.json` : `single:true`, `failures:[]`.
- `tests/results_force_combined_variants_v1/{adda_cuda_slice,adda_low_mem_double,adda_single_slice,adda_low_mem}/summary.json` : quatre autres exécutables split, `failures:[]` pour chacun.
- `tests/results_force_combined_mono_v1/{adda_cuda,adda_cuda_single}/summary.json` : deux exécutables monolithiques, `failures:[]` pour chacun.
- `tests/validate_full_cuda_pipeline_force.py` : conditions et comparaisons.

Chacun des **huit exécutables** comporte **24 groupes de métriques**, représentant **52 sous-comparaisons**, toutes réussies (soit **8/8 pipelines combinés PASS**, 416 sous-comparaisons au total). Le cas commun est une sphère `12³` (912 dipôles occupés, `-iter bcgs2 -int poi -pol ldr -scat dr -Csca -Cpr -store_force`, grilles angulaires et Mueller). Les deux routes du **même exécutable** comparent :

- `0` : Green fusionné, illumination CUDA, far-field CUDA, sections CUDA et force CUDA **tous désactivés** ;
- `1` : **les cinq options activées ensemble**, avec contrôles des marqueurs individuels dans les logs.

Les 24 groupes couvrent `CrossSec-X/Y` (extinction, absorption, diffusion, quantités vectorielles de pression), `RadForce-X/Y` ligne par ligne, `ampl_scatgrid` et `mueller_scatgrid`. **Ce jeu de résultats ne prétend pas comparer des fichiers généraux `ampl`/`mueller` absents des sorties de ce scénario.**

| Résultat combiné | FP64 `adda_cuda` | FP32 `adda_cuda_single` |
|---|---:|---:|
| Groupes / sous-comparaisons passées | 24 / 52 | 24 / 52 |
| Défaillances | 0 | 0 |
| Écart max des colonnes `RadForce-X/Y` | **0** dans les fichiers comparés | **8,136 × 10⁻⁹** (absolu max), `9,371 × 10⁻⁷` (normalisé max) |
| Plus grand écart relatif brut sur toutes colonnes | ~**1,348** | ~**0,7285** |
| Exemple d'écart absolu pour ce grand relatif | `1,352 × 10⁻¹⁵`, composante transverse `Cpr` / `Csca.g` | `1,624 × 10⁻⁷` sur composante transverse `Cpr` / `Csca.g` |
| Temps mur exécution route 0 → route 1 | `1,001 s → 0,641 s` | `0,943 s → 0,685 s` |

**Lecture nécessaire des erreurs près de zéro.** Les ratios relatifs `1,348` (FP64) et `0,7285` (FP32) ne sont **pas** des erreurs de 134,8 % / 72,85 % sur la force physique principale : le dénominateur est ici une composante transverse dont la valeur est de l'ordre de `10⁻¹⁵` en FP64 ou `10⁻⁷` en FP32, issue d'annulations et de symétries. Le comparateur retient dans ce régime le **plancher absolu** et, pour les autres composantes, la tolérance normalisée. Les composantes longitudinales et forces dipôle par dipôle passent leurs seuils. Les niveaux de bruit FP32 restent supérieurs aux FP64, comme attendu.

**Prudence scientifique :** les logs de ce cas combiné signalent « 17 inner integrations did not converge » et une non-convergence de l'intégrale extérieure `Csca`. Ces avertissements de Romberg ne sont pas effacés par le succès de comparaison CPU/GPU. Cette campagne démontre la **cohérence numérique entre chemins** aux seuils testés, **pas** la convergence absolue de toute intégrale physique.

Les chiffres détaillés du tableau concernent les **deux exécutables full split** FP64/FP32. Les **six autres variantes** (slice, low_mem et monolithiques FP64/FP32) ont été relancées avec le même script et les mêmes marqueurs ; leurs six `summary.json` contiennent `failures:[]` et tous les critères individuels sont `passed:true` ou `pass:true`. Les huit comparaisons sont des validations distinctes d'architecture et de précision, **pas** huit géométries physiques différentes.

## 6. Performance : comparaison contrôlée de la force

Source **vérifiée** : `tests/results_force_performance_v1/adda_cuda/benchmark.json`, générée par `tests/bench_force_cuda.py`. Exécutable `build_farfield_cuda_debug/bin/adda_cuda.exe`, Windows Debug, architecture GPU `sm_70` (Titan V), `-grid N -shape sphere -m 1.5 0.1 -eps 4 -iter bcgs2 -int poi -pol ldr -scat dr -sym no -scat_matr none -Cpr`. Toutes les autres fonctions CUDA optionnelles sont désactivées dans l'environnement ; `ADDA_CUDA_FORCE=0` ou `1` est la variable comparée.

La mesure `Other sc.quantities` appartient au **chronométrage interne d'ADDA** et est ici dominée par `Frp_mat()`. Ce n'est **pas un chronométrage isolé du seul kernel**. Les temps « wall » sont relevés par `time.perf_counter()` autour du processus complet (initialisation, solveur, sorties et calcul des forces compris).

| Grille de la sphère | « Other sc.quantities » CPU | CUDA | Gain de la rubrique | Wall CPU | Wall CUDA | Gain wall |
|---|---:|---:|---:|---:|---:|---:|
| `8³` | **0,015 s** | **0,003 s** | **5,0×** | 0,618 s | 0,542 s | 1,14× |
| `12³` | **0,160 s** | **0,002 s** | **80,0×** | 0,578 s | 0,422 s | 1,37× |
| `16³` | **0,850 s** | **0,003 s** | **283,3×** | 1,264 s | 0,422 s | 2,99× |
| `24³` | **9,455 s** | **0,021 s** | **450,2×** | **9,918 s** | **0,486 s** | **20,4×** |

Les valeurs du tableau sont issues du JSON : pour `24³`, `wall_seconds` vaut exactement `9.917874899998424` (CPU) et `0.48593749999417923` (CUDA). Toutes les paires `CrossSec-X/Y` du benchmark satisfont les tolérances du script ; les composantes transversales extrêmement petites ne sont pas strictement identiques bit à bit.

**Interprétation :** la double somme sur CPU croît approximativement comme `N²` en dipôles occupés, alors que cette taille de calcul se prête à une forte parallélisation GPU. Sur les petites grilles, le coût des copies, des allocations, des kernels et des autres étapes limite fortement le gain **du programme entier**. Les facteurs 450× et 20,4× mesurent **deux périmètres temporels distincts** et ne sont pas interchangeables. Ces mesures ne sont pas des garanties de performance en Release, sur d'autres GPU, géométries ou illuminations.

## 7. Reproductibilité : scripts, commandes et chemins

Depuis la racine du dépôt, dans PowerShell avec le runtime CUDA et les bibliothèques du build sur le `PATH` :

```powershell
# Tests unitaires indépendants NumPy, 4 DLL x 4 cas.
# ATTENTION : ce script écrit à un chemin fixe déjà utilisé.
python tests/validate_force_kernel_cuda.py

# Quatre cas de validation ADDA force seule, FP64 puis FP32.
python tests/validate_force_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --results tests/results_force_REPRO_20261115_dp
python tests/validate_force_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda_single.exe --results tests/results_force_REPRO_20261115_sp

# Tous les chemins CUDA ensemble, FP64 puis FP32.
python tests/validate_full_cuda_pipeline_force.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --results tests/results_force_combined_REPRO_dp
python tests/validate_full_cuda_pipeline_force.py --exe build_farfield_cuda_debug/bin/adda_cuda_single.exe --results tests/results_force_combined_REPRO_sp

# Mesures sur 8, 12, 16 et 24 voxels par côté.
python tests/bench_force_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --grid 8 12 16 24 --results tests/results_force_bench_REPRO
```

**Précaution fichiers :** `validate_force_cuda.py`, `validate_full_cuda_pipeline_force.py` et `bench_force_cuda.py` refusent les sous-dossiers de cas déjà existants ; les destinations `REPRO` doivent être **nouvelles**. **Exception :** `validate_force_kernel_cuda.py` écrit dans le chemin fixe `tests/results_force_direct/force_vs_numpy.json` : préserver une copie de la référence existante avant de le relancer si sa conservation importe.

Répertoires de résultats historiques à consulter (ne pas les écraser) :
- Direct NumPy : `tests/results_force_direct/force_vs_numpy.json`.
- Force seule split : `tests/results_force_pipeline_v1/`, `tests/results_force_variants_v1/`.
- Force seule monolithique : `tests/results_force_mono_v1/`.
- Après contrôle ABI : `tests/results_force_after_abi_cleanup_v1/`.
- Pipeline combiné : `tests/results_force_combined_v1/{adda_cuda,adda_cuda_single}/summary.json` ; fichiers `0/` CPU et `1/` CUDA, et `0.stdout.txt` / `1.stdout.txt`.
- Pipeline combiné de variantes : `tests/results_force_combined_variants_v1/`, et monolithiques : `tests/results_force_combined_mono_v1/`.
- Performance : `tests/results_force_performance_v1/adda_cuda/benchmark.json`.
- Trace de build : `tests/build_force_cuda_20261115.log`.

Le log de compilation atteste les bibliothèques split FP64/FP32 et monolithiques FP64/FP32, `nvcc -arch=sm_70 -O3` pour les noyaux, et la compilation MinGW C du frontend. Les six exécutables split (full, slice, low_mem × FP32/FP64) et les deux monolithiques apparaissent dans les campagnes d'intégration. Les tests syntaxiques du frontend avaient également réussi en C99 strict pour CPU, CUDA FP32/FP64, SPARSE et PARALLEL.

## 8. Limites, suites et traçabilité d'archivage

- **Physique :** CUDA direct seulement pour onde plane, espace libre, séquentiel, FFT non-SPARSE et domaine complet. Substrat, faisceaux non plans, MPI, SPARSE suivent le CPU historique. Le modèle de force incidente du code original reste limité à l'onde plane ; ce jalon ne fournit pas de nouvelle formule pour les autres faisceaux.
- **Algorithmique :** gain matériel important mais `O(Ndip²)` demeure ; un éventuel algorithme convolutif/FFT des gradients serait un **autre jalon scientifique**, nécessitant vérification des auto-termes, parités, dérivées, signes et modes de Green. Aucun changement de méthode n'est revendiqué ici.
- **Validation :** les 16/16, 32/32 et 8/8 ne démontrent pas une exactitude universelle : ce sont des familles et paramètres testés ; ne pas confondre passage de comparateur, précision des entrées FP32 et convergence intégrale.
- **Mémoire :** allocations temporaires `O(N)` et transferts PCIe ; pour très grands `Ndip`, le coût mémoire et la limite de lancement de blocs restent à évaluer. Un usage résident des polarisations peut être étudié sans déplacer les contrôles scientifiques hors C99.
- **E/S :** `RadForce-*` et `CrossSec-*` demeurent écrits par le CPU ; aucune fonctionnalité de sortie n'est abandonnée.

### Archive autonome et SHA-256 — à compléter par l'agent principal

Ce rapport doit être inclus dans le **nouveau ZIP autonome du jalon force radiative**, distinct des quatre jalons antérieurs. **Ne pas déclarer ce ZIP produit ni son SHA-256 calculé avant vérification effective par l'agent principal.**

- Nom et chemin réels du ZIP : **à compléter par prime**.
- Contenu confirmé dans le ZIP, manifeste et éventuel patch Git : **à compléter après inspection de l'archive**.
- SHA-256 du ZIP et manifeste des éléments : **à calculer et renseigner par prime**.
- Dépôt et fichiers sources de référence : chemins explicités en `3` et `7`.

**Conclusion.** Sur les scénarios examinés, la force radiative directe conserve la formulation scientifique C99 et la frontière C ABI, reproduit les forces attendues dans les limites de tolérance documentées, et réduit fortement le coût de la somme sur GPU. Le chemin CPU reste accessible et constitue la référence de non-régression.
