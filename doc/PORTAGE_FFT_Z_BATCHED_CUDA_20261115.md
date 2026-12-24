# ADDA-CUDA — Septième jalon : FFT Z batched des trois composantes (SLICE/LOW_MEM)

**Rapport scientifique et technique comparatif — 15 novembre 2026**  
**Dépôt :** `E:\msna6\test_chat_on_steroid\adda-cuda`  
**Statut définitif :** validations old/new **24/24 PASS**, champs par dipôle **8/8 PASS**, non-régression FULL **8/8 PASS**, benchmark **12/12 configurations et 24/24 paires PASS**. L'archive du septième jalon et son SHA-256 restent à attester séparément par le prime.

## 1. Objet, invariants scientifiques et périmètre

Ce jalon optimise les FFT selon l'axe **Z** du produit matrice–vecteur (MatVec) CUDA **SLICE/LOW_MEM**, en traitant **les trois composantes vectorielles** dans une même exécution cuFFT Z aller et une même exécution Z inverse. Il s'agit d'une modification **de disposition mémoire et d'ordonnancement d'opérations FFT**, pas d'une transformation du problème électromagnétique ni d'une réécriture du solveur.

Les invariants de non-régression sont : mêmes polarisations et trois composantes complexes, même tenseur de Green et mêmes coefficients, mêmes prescriptions d'interaction (dont `IGT_SO`), mêmes multiplications spectrales, mêmes conventions de FFT et de normalisation, mêmes tests de convergence, mêmes résultats scientifiques `CrossSec-X/Y`, amplitudes `ampl` et matrices `mueller`.

**Explicitement hors périmètre :** voie CUDA **FULL**, traitement de **substrat/surface**, code CPU C99 et FFTW, modèles physiques, API C ABI externe, solution itérative, formules de champs, sorties scientifiques et autres kernels non concernés. La voie **XY reste identique** : FFT avant multiplication spectrale, produit par le Green, FFT inverse. Les noms de symboles de l'API et la frontière C99/CUDA sont conservés.

Deux implémentations produisent le même résultat :
- **Split** : `src/kernel.cu` (quatre kernels de transfert/indexation) et `src/wrappermatvec_backend.cpp` (planification et exécution cuFFT).
- **Monolithique** : `src/cudamatvec_backend.cu` (kernels et orchestration réunis).

Chaque architecture est disponible en précision **FP64** et **FP32**. Dans les sources, `CUFFT_Z2Z`/`cufftExecZ2Z` désignent directement le mode double ; les macros conditionnelles `ADDA_CUDA_SINGLE_BACKEND` les réorientent sur **`CUFFT_C2C`/`cufftExecC2C`** en simple précision. Aucune conversion implicite du mode FFT n'est recherchée.

## 2. Changement de disposition du scratch `d_slice`

Posons \(\text{boxXY}=\text{boxX}\times\text{boxY}\), \(B=3\,\text{boxXY}\) et \(\text{gridZ}\) la longueur de la FFT Z. Le scratch conserve exactement **\(3\,\text{boxXY}\,\text{gridZ}\)** éléments complexes (soit `3*sliceN` dans le code). La nouvelle réorganisation porte sur **leur ordre**, pas sur la taille allouée.

| Convention | Index linéaire d'un `(c,z,y,x)` | Conséquence |
|---|---|---|
| **Ancienne** `[c][z][y][x]` | `(c*gridZ + z)*boxXY + (y*boxX+x)` | Composantes dans trois grands blocs ; appels FFT Z historiquement séparés par composante |
| **Nouvelle** `[z][c][y][x]` | `(z*3 + c)*boxXY + (y*boxX+x)` | À `z` fixé, les trois plans composante sont adjacents ; **un seul batch de \(3\,\text{boxXY}\) séries Z** |

Pour le canal \(\,q=c\,\text{boxXY}+y\,\text{boxX}+x\) (avec \(0\le q<B\)), les échantillons de sa FFT Z sont désormais :

\[
A_q[z]=d_{\mathrm{slice}}[zB+q],\qquad
0\le z<\mathrm{gridZ}.
\]

Il y a \(\,B=3\,\text{boxXY}\) séries indépendantes, chacune de longueur \(\mathrm{gridZ}\). La **physique et la transformée de chaque série demeurent exactement les mêmes** ; seul leur adressage en mémoire change. Les quatre kernels qui réalisent les passages dipôles ↔ scratch ↔ plans XY ont été ajustés de manière cohérente :

1. `scatterSliceKernel` place les composantes `c=0,1,2` en `(z*3+c)*boxXY+xy` ;
2. `sliceToPlaneBatchKernel` prélève ce même index pour préparer les plans `[batch_z][c][y][x]` destinés aux FFT XY ;
3. `planeToSliceBatchKernel` réinjecte les plans spatiaux XY inversés à la nouvelle position dans `d_slice` ;
4. `gatherSliceKernel` reprend les trois composantes transformées dans la nouvelle disposition pour assembler le MatVec.

L'ordre des composantes vectorielles **dans les plans XY et dans les vecteurs d'ADDA reste inchangé**. L'accès Green, les parités/symétries, la multiplication spectrale, les facteurs de normalisation et les sous-espaces physiques ne sont pas modifiés.

**Localisation dans les sources :** `src/kernel.cu` (kernels `scatterSliceKernel`, `sliceToPlaneBatchKernel`, `planeToSliceBatchKernel`, `gatherSliceKernel`), équivalents monolithiques dans `src/cudamatvec_backend.cu`. Les commentaires historiques du type `d_slice /* [3][gridZ]... */`, s'ils demeurent dans une déclaration de contexte, ne représentent plus la disposition active **SLICE** : la référence correcte est l'indexation des quatre kernels.

## 3. Planification cuFFT : trois composants regroupés

La nouvelle planification `planZ` est un `cufftMakePlanMany` **1D, in-place**, sur l'axe Z, avec les paramètres :

| Paramètre | Valeur |
|---|---|
| `rank` | `1` |
| `n[0]` | `gridZ` |
| `inembed[0]`, `onembed[0]` | `gridZ` |
| `istride`, `ostride` | **`3*boxXY`** |
| `idist`, `odist` | **`1`** |
| `batch` | **`3*boxXY`** |
| Type | **`CUFFT_Z2Z`** en FP64 ; **`CUFFT_C2C`** en FP32 |
| Plan XY | Identique à l'ancienne implémentation |

Le couple **`stride=3*boxXY`, `dist=1` n'est pas une inversion** : il exprime que deux valeurs consécutives du **même** signal Z sont distantes de \(3\,\text{boxXY}\) éléments, tandis que les points de départ des **signaux distincts** sont contigus. Pour le dernier signal \(q=B-1\) et le dernier échantillon \(z=\mathrm{gridZ}-1\), le dernier indice est \(B\,\mathrm{gridZ}-1\), exactement le dernier élément du scratch alloué.

### Nombre d'appels par MatVec

| Étape | Ancien | Nouveau |
|---|---:|---:|
| Transformées Z directes, trois composantes | **3** exécutions cuFFT | **1** exécution cuFFT batched |
| Transformées Z inverses, trois composantes | **3** exécutions cuFFT | **1** exécution cuFFT batched |
| **Total appels de Z** | **6** | **2** |
| Transformées XY et produit spectral | Invariants | Invariants |

Cette réduction **6 → 2** est un fait **structurel vérifiable dans les appels au runtime**, pas une promesse que le temps MatVec soit trois fois plus court : le batch traite le même nombre total de signaux et d'éléments, et la performance dépend du GPU, du planning cuFFT, du lancement des kernels et de l'occupation mémoire.

## 4. Prévention des débordements et workspace cuFFT

L'indexation exige une vérification de taille tant côté calcul C++ (`size_t`) que côté API cuFFT (`int`). Le code prépare et vérifie les produits `boxX*boxY`, `boxXY*gridZ`, `3*sliceN` et le batch `3*boxXY` **avant allocation ou configuration** :

- **Split** : `boxXY` converti en `int` via `toInt`, contrôle explicite `boxXY <= INT_MAX/3` avant `zBatch=3*boxXY` ; erreurs traitées par `setError` et statut non nul.
- **Monolithique** : `checkedMul(3,boxXY,zBatchSize)`, puis `toInt(zBatchSize,` `"3*boxX*boxY"` `)` ; même prévention des limites d'entiers. `gridZ`, `gridX*gridY` et les tailles du scratch sont aussi contrôlés.
- `cufftCreate` puis `cufftSetAutoAllocation(planZ,0)` et `cufftMakePlanMany` permettent d'obtenir **`workZ`** ; le plan XY fournit **`workXY`**.
- L'aire de travail partagée est allouée avec **`max(workZ,workXY)`**, mise à disposition de `planZ` et `planXY` via `cufftSetWorkArea` ; aucune hypothèse selon laquelle le workspace du nouveau plan serait identique à l'ancien. Les échecs `cudaMalloc` et cuFFT sont propagés, sans repli silencieux.
- `d_slice` conserve sa taille en nombres complexes ; l'aire de **workspace cuFFT** est une allocation séparée dont la taille dépend du plan et doit être **mesurée**, pas présumée nulle.

La réorganisation ne modifie pas l'ABI mémoire des champs transmis depuis C99, des arguments dipolaires, ni des matrices du solveur. En particulier, les formules et chemins **FULL** et **surface** restent distincts et inchangés.

## 5. Référence binaire figée et chaîne de reproductibilité

Au lieu de recompiler l'ancienne implémentation à partir des sources modifiées, les comparateurs utilisent les **binaires pré-jalon figés** dans :

`tests/fft_z_reference_binaries_v1/`

Le dossier comprend exécutables split et monolithiques, DLL backend split/mono FP64/FP32 et DLL kernels split. Le manifeste `SHA256_reference.json` référence **12 fichiers**. **Contrôle en lecture seule effectué : 12/12 empreintes SHA-256 calculées correspondent au manifeste**. Cette vérification garantit la stabilité de la référence utilisée ; elle ne constitue pas la somme SHA-256 du futur ZIP du jalon 7.

Deux dossiers de mise en correspondance ABI des exécutables monolithiques, sans changement du code scientifique, servent aux comparaisons ancien/nouveau :

- `tests/fft_z_mono_legacy_shim_v1/` — anciennes DLL monolithiques ;
- `tests/fft_z_mono_batched_shim_v1/` — nouvelles DLL monolithiques.

Les shims réutilisent des exécutables `SLICE/LOW_MEM` compatibles et des DLL placées à proximité pour résoudre les symboles C ABI. **Ils ne constituent ni un nouveau solveur ni une troisième implémentation numérique**.

### Commandes du comparateur (dossiers de destination nouveaux)

```powershell
# Validation intégrée split : 4 exécutables x 3 configurations.
python -B tests/validate_fft_z_batched_cuda.py --backend split --results tests/results_fft_z_batched_split_REPRO

# Validation ancienne/nouvelle DLL monolithique au travers des deux shims.
python -B tests/validate_fft_z_batched_cuda.py --backend mono --legacy-bin-dir tests/fft_z_mono_legacy_shim_v1 --candidate-bin-dir tests/fft_z_mono_batched_shim_v1 --results tests/results_fft_z_batched_mono_REPRO

# Benchmark répété et ordre alterné old/new, dédié à la mesure MatVec.
python -B tests/bench_fft_z_batched_cuda.py --grid 48 64 96 --repeat 2 --results tests/results_fft_z_batched_benchmark_REPRO
```

Les scripts `tests/validate_fft_z_batched_cuda.py` et `tests/bench_fft_z_batched_cuda.py` refusent de remplacer un répertoire `--results` existant. La comparaison old/new conserve **le même jeu de paramètres physiques**, même GPU et même solveur, et désactive explicitement les autres voies CUDA optionnelles (`ADDA_CUDA_GREEN_*`, illumination, far-field, sections et force). Le programme effectue normalement ses MatVec pendant les itérations : il ne s'agit pas d'une comparaison factice sans solveur.


## 6. Validations scientifiques définitives : **24/24 ancien/nouveau PASS**

Les synthèses ont été relues après clôture. Chaque architecture couvre quatre exécutables SLICE/LOW_MEM FP64/FP32 × trois géométries : `sphere16`, `ellipsoid24_oblique` et `sphere48_igt_so`. Chaque cas compare les **10 familles de sorties** : `CrossSec-X/Y` avec `Cext`, `Qext`, `Cabs` et `Qabs`, ainsi que `ampl` et `mueller`. La référence est constituée de binaires anciens figés, confrontés aux nouveaux binaires CUDA sans changer le solveur ni les paramètres physiques.

| Architecture | Source JSON | Cas PASS | Métriques | Maximum `normalized_linf` |
|---|---|---:|---:|---:|
| **Split** | `tests/results_fft_z_batched_split_v1/summary.json` | **12/12** | **120** | **0,0** |
| **Monolithique** | `tests/results_fft_z_batched_mono_v1/summary.json` | **12/12** | **120** | **0,0** |
| **Total** | Deux synthèses définitives | **24/24** | **240** | **0,0** |

L'égalité constatée est celle des **fichiers décimaux enregistrés**, non une garantie d'identité bit à bit de toute la mémoire GPU. Les critères du script `tests/validate_fft_z_batched_cuda.py` autorisent `normalized_linf <= 5e-6` en FP64 et `5e-4` en FP32, **ou** un plancher absolu `1e-9` FP64 / `2e-6` FP32 : les écarts observés sont ici tous **nuls à la précision d'écriture**. Le validateur contrôle également les itérations, les nombres de MatVec et les empreintes des binaires comparés.

La compilation de la famille monolithique a été annoncée réussie **6/6**. Les shims `tests/fft_z_mono_legacy_shim_v1` et `tests/fft_z_mono_batched_shim_v1` permettent la comparaison ABI-compatible des DLL monolithiques anciennes/nouvelles. Le statut monolithique **12/12 PASS est définitif**, et non plus provisoire.

Une campagne indépendante du worker kernel a aussi signalé **16/16 PASS**, quatre exécutables × quatre cas, avec les trois combinaisons de Green attendues ; ordre des erreurs **1e-14 FP64** et **2,1e-7 FP32**. Ces résultats restent documentés séparément des 24 confrontations binaires et ne sont pas fusionnés artificiellement avec elles.

### 6.1. Validation des champs internes et des dipôles : **8/8 PASS**

Deux campagnes comparent directement les valeurs scientifiques **dipôle par dipôle** avec les options `-store_int_field -store_dip_pol`. Les quatre fichiers `IntField-X`, `IntField-Y`, `DipPol-X` et `DipPol-Y` sont comparés **ancien contre nouveau** pour chacune des quatre variantes de chaque architecture. Chaque fichier contient **2176 lignes de dipôles, dix colonnes numériques**, incluant coordonnées et composantes complexes. La vérification contrôle nombres de lignes/colonnes, finitude et erreurs.

| Architecture | Synthèse | Variantes | Jeux de champs comparés | Bilan | Max `normalized_linf` |
|---|---|---:|---:|---:|---:|
| Split | `tests/results_fft_z_batched_split_fields_v1/summary.json` | 4 | 16 | **4/4 PASS** | **0,0** |
| Monolithique | `tests/results_fft_z_batched_mono_fields_v1/summary.json` | 4 | 16 | **4/4 PASS** | **0,0** |
| **Total** | Deux synthèses | **8** | **32** | **8/8 PASS** | **0,0** |

**Chaque jeu de champs : 2176 dipôles × 10 colonnes**. Les synthèses incluent en outre les 10 familles `CrossSec-X/Y`, `ampl` et `mueller`, soit **14 métriques par cas, 56 par architecture, 112 en tout**. Les champs ont le même seuil de comparaison que les observables globales : `relative <= 5e-6` FP64 / `5e-4` FP32, ou `absolute <= 1e-9` / `2e-6`. **Toutes les métriques de ces deux campagnes ont un écart normalisé nul à la précision des fichiers.**

### 6.2. Voie FULL non modifiée : **8/8 PASS**

Les campagnes de non-régression examinent la voie **FULL**, hors périmètre des changements sur `d_slice`. Chaque architecture comporte **deux exécutables FP64/FP32 × deux cas = 4/4 PASS**, avec trois routes de Green et trois comparaisons croisées (*pairwise*) entre routes.

| Architecture | Fichier de preuve | Validation |
|---|---|---:|
| Split | `tests/results_fft_z_batched_full_regression_split_v1/summary.json` | **4/4 PASS** |
| Monolithique | `tests/results_fft_z_batched_full_regression_mono_v1/summary.json` | **4/4 PASS** |
| **Total** | `passed=true` dans chaque synthèse | **8/8 PASS** |

Les écarts normalisés maximaux communiqués pour cette vérification sont de l'ordre de **7,4×10⁻¹⁸ en FP64** et de **1,0×10⁻⁷ en FP32**. Les synthèses documentent des tolérances de matrices de **5e-6 FP64 / 5e-4 FP32**, et de sections de **8e-6 FP64 / 5e-4 FP32** avec planchers absolus **1e-10 / 1e-6**. La réussite garantit la non-régression **pour les cas FULL vérifiés** ; elle ne signifie pas que FULL utilise le nouveau batch Z.

## 7. Benchmark complet : **12/12 configurations, 24/24 paires PASS**

Le gain **structurel** est la réduction **6 -> 2 appels cuFFT Z par MatVec**, non une réduction du nombre de points transformés. Source vérifiée : `tests/results_fft_z_batched_benchmark_v1/summary.json`. **Quatre variantes × trois grilles 48³/64³/96³ × deux répétitions = 24 paires old/new**, toutes PASS sur les comparaisons numériques. Chaque configuration est exécutée deux fois, en alternant l'ordre ancien/nouveau ; les chiffres du tableau sont les rapports des **médianes** des chronométrages `ancien / nouveau`. **Un rapport inférieur à 1 est un ralentissement.**

| Variante | MatVec 48³ | MatVec 64³ | MatVec 96³ | Wall 48³ | Wall 64³ | Wall 96³ |
|---|---:|---:|---:|---:|---:|---:|
| `adda_cuda_slice.exe` FP64 SLICE | 1,069× | **0,979×** | **0,990×** | 1,051× | **0,979×** | **1,012×** |
| `adda_low_mem_double.exe` FP64 LOW_MEM | 1,027× | 1,007× | **1,019×** | **0,994×** | **0,994×** | **1,004×** |
| `adda_single_slice.exe` FP32 SLICE | **1,108×** | 1,002× | **1,061×** | **1,085×** | 1,000× | **0,952×** |
| `adda_low_mem.exe` FP32 LOW_MEM | 1,047× | 1,059× | **1,020×** | 1,011× | 1,057× | **1,063×** |

| Agrégat sur les **12 configurations** | **MatVec** | **Wall global** |
|---|---:|---:|
| **Moyenne géométrique des gains** | **1,031606×** (environ **+3,16 %**) | **1,016161×** (environ **+1,62 %**) |
| Minimum (ralentissement) | **0,979×** | **0,952×** |
| Maximum | **1,108×** | **1,085×** |

**Précision 96³** : FP64 SLICE **wall 1,012×, MatVec 0,990×** ; FP64 LOW_MEM **wall 1,004×, MatVec 1,019×** ; FP32 SLICE **wall 0,952×, MatVec 1,061×** ; FP32 LOW_MEM **wall 1,063×, MatVec 1,020×**. Plusieurs configurations **ralentissent** ; le FP32 SLICE à 96³ accélère même MatVec tout en ralentissant le programme complet.

Les moyennes géométriques sont calculées sur les **12 rapports de médianes** inscrits au JSON, non sur 24 rapports artificiellement regroupés. Le temps MatVec est extrait de la rubrique `matvec products:` **agrégée pour une solution**, les sous-totaux du journal étant imbriqués. Le wall inclut préparation GPU, solveur, E/S et autres étapes ; il est sensible au bruit matériel. **Ces gains modestes ne justifient aucune promesse d'accélération globale forte ou universelle.**

## 8. Traçabilité et archivage

- Garder intacts les **12 binaires anciens** du dossier `tests/fft_z_reference_binaries_v1` ; les **12/12 SHA-256 du manifeste `SHA256_reference.json` ont été recalculés et vérifiés**.
- Conserver toutes les preuves : `tests/results_fft_z_batched_split_v1`, `tests/results_fft_z_batched_mono_v1`, `tests/results_fft_z_batched_split_fields_v1`, `tests/results_fft_z_batched_mono_fields_v1`, `tests/results_fft_z_batched_full_regression_split_v1`, `tests/results_fft_z_batched_full_regression_mono_v1` et `tests/results_fft_z_batched_benchmark_v1`. Utiliser des répertoires de reproduction **nouveaux** : les validateurs refusent l'écrasement des résultats existants.
- Les bilans **24/24 scientifiques**, **8/8 champs**, **8/8 FULL** et **12/12 configurations/24 paires benchmark** constituent des campagnes de périmètres différents, non un compteur unique de cas scientifiques.
- La frontière C99/C ABI, FULL, substrat, CPU et formules physiques est préservée.

### Archive du septième jalon — responsabilité du prime

**Les six ZIP antérieurs doivent être conservés sans modification.** Après cette actualisation, le prime préparera le septième ZIP avec le présent rapport, les sources/projets et les résultats. Il vérifiera le manifeste, le SHA-256 du ZIP final et les empreintes des six archives précédentes avant/après. **Aucun nouveau ZIP ni SHA-256 de cette nouvelle archive n'est revendiqué par ce rapport.**

---

**Conclusion scientifique définitive.** Le regroupement des composantes pour une FFT Z batched aller et une inverse préserve les méthodes scientifiques tout en réduisant **6 à 2 appels cuFFT Z par MatVec**. Non-régressions : **24/24 sorties scientifiques**, **8/8 champs dipolaires** et **8/8 FULL** PASS. Le benchmark **12/12 configurations et 24/24 paires** indique des gains moyens **modestes** (**1,031606× MatVec**, **1,016161× wall**) et plusieurs ralentissements ; le changement structurel ne garantit pas une forte accélération.
