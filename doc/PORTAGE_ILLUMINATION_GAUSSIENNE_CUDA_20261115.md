# ADDA-CUDA — Sixième jalon : illumination gaussienne CUDA (L−, Davis3, Barton5)

**Rapport scientifique et technique — 15 novembre 2026**  
**Dépôt Windows :** `E:\msna6\test_chat_on_steroid\adda-cuda`  
**Statut :** portage opt-in validé sur les configurations testées, CPU historique conservé ; **36/36 tests directs**, **48/48 tests intégrés**, benchmark Barton5 **4/4 grilles**.

## 1. Objectif, état initial et principe de conservation

Le sixième jalon déporte sur GPU la **génération du champ incident gaussien sur chaque dipôle** pour les trois familles de faisceaux déjà définies dans `src/GenerateB.c` :

| Code ADDA | CLI | Ordre de l’approximation | Identifiant de l’API |
|---|---|---|---:|
| `B_LMINUS` | `-beam lminus 4` | L− | 1 |
| `B_DAVIS3` | `-beam davis3 4` | Davis, troisième ordre | 3 |
| `B_BARTON5` | `-beam barton5 4` | Barton, cinquième ordre | 5 |

La référence est la boucle originale de `src/GenerateB.c` (actuellement autour des lignes **555–615**, formules construites dès les lignes 514 et suivantes). **Les approximations analytiques préexistantes sont conservées telles quelles** : il ne s'agit ni d'une nouvelle approximation paraxiale, ni d'une substitution de méthode. Chaque dipôle est indépendant des autres pendant la génération du champ, ce qui rend le calcul naturellement parallélisable en `O(Ndip)` opérations.

Auparavant la branche C99 créait les trois composantes complexes du champ de chaque dipôle sur CPU. La nouvelle branche est activée exclusivement par une variable d'environnement et appelle un wrapper C ABI ; elle n'affecte pas le calcul du champ diffusé, les équations du solveur ni les fichiers scientifiques écrits par ADDA.

## 2. Formulation scientifique : reproduction des expressions C99

### 2.1. Repère, échelles et champ commun

Soit \(\mathbf r\) la position physique d’un dipôle, \(\mathbf r_0\) le centre du faisceau, \(\mathbf e_x\) et \(\mathbf e_y\) les vecteurs transversaux de polarisation du faisceau et \(\mathbf p\) sa direction de propagation. Il est essentiel de conserver **les deux axes \(\mathbf e_x,\mathbf e_y\)** : le cinquième ordre comprend une composante transverse en \(\mathbf e_y\), absente au troisième ordre.

La largeur \(\,w_0>0\) est celle fournie à `-beam`, \(\,k=\texttt{WaveNum}\), et :

\[
s=\frac1{kw_0},\qquad s^2=s\,s,\qquad
\mathrm{scale}_x=\frac1{w_0},\qquad
\mathrm{scale}_z=\frac{s}{w_0}.
\]

En coordonnées locales **adimensionnées** :

\[
\Delta\mathbf r=\mathbf r-\mathbf r_0,\qquad
x=(\Delta\mathbf r\cdot\mathbf e_x)\,\mathrm{scale}_x,\quad
y=(\Delta\mathbf r\cdot\mathbf e_y)\,\mathrm{scale}_x,\quad
z=(\Delta\mathbf r\cdot\mathbf p)\,\mathrm{scale}_z,
\qquad \rho^2=x^2+y^2.
\]

Le socle complexe **exact** de la routine historique est :

\[
Q=\frac1{2z-i},\qquad
\psi_0=-iQ\,\exp(iQ\rho^2),\qquad
c_{\mathrm{temp}}=\exp\!\left(ik\,\frac{z}{\mathrm{scale}_z}\right)\psi_0.
\]

Le terme \(\,z/\mathrm{scale}_z\) représente la coordonnée physique le long de la propagation ; remplacer cette phase par \(\exp(ikz)\) serait incorrect. Les conventions de phases, signes, conjugaisons et unités sont celles de `GenerateB.c`.

### 2.2. L− (modèle 1)

\[
\mathbf E^{inc}_{\mathrm{L-}}(\mathbf r)=c_{\mathrm{temp}}\,\mathbf e_x.
\]

Aucun terme de correction \(\mathbf e_y\) ou \(\mathbf p\) n'est ajouté.

### 2.3. Variables intermédiaires Davis3 et Barton5

Pour les deux ordres supérieurs, poser :

\[
Q_2=Q^2,\quad \rho^4=(\rho^2)^2,\quad
a_x=\begin{cases}x^2/\rho^2,&\rho^2\ne0\\0,&\rho^2=0,\end{cases}
\quad
a_{xy}=\begin{cases}xy/\rho^2,&\rho^2\ne0\\0,&\rho^2=0,\end{cases}
\]

\[
t_4=s^2\rho^2 Q^2,\quad t_5=i\rho^2Q,\quad
t_6=\rho^4 Q^2,\quad t_7=xsQ,\quad t_8=8+2t_5.
\]

**Cas \(\rho^2=0\)** : `GenerateB.c` impose précisément `x2_s=0`, et pour Barton5 `xy_s=0`. Il ne faut **pas** effectuer une division par zéro, appliquer une régularisation non prévue ou éliminer les contributions résiduelles de phase. Cette convention est testée avec un dipôle exactement sur l’axe et un autre quasiment sur l’axe.

### 2.4. Davis3 (modèle 3)

\[
t_1=1-t_4(4a_x+t_5),\qquad t_2=0,
\]

\[
t_3=2t_7\left[-1+iQs^2(-4t_5+t_6-2)\right],
\qquad
\mathbf E^{inc}_{\mathrm{Davis3}}
=c_{\mathrm{temp}}\left(t_1\mathbf e_x+t_2\mathbf e_y+t_3\mathbf p\right).
\]

### 2.5. Barton5 (modèle 5)

\[
\begin{aligned}
t_1&=1+t_4\left[-1-2a_x-t_5+
t_4\left(2+3t_5-\tfrac12 t_6+a_xt_8\right)\right],\\
t_2&=a_{xy}t_4(-2+t_4t_8),\\
t_3&=t_7\left[-2+t_4\left(6+2t_5+
t_4(-20-10t_5+t_6)\right)\right],\\
\mathbf E^{inc}_{\mathrm{Barton5}}
&=c_{\mathrm{temp}}\left(t_1\mathbf e_x+t_2\mathbf e_y+t_3\mathbf p\right).
\end{aligned}
\]

Ces expressions reproduisent les formules historiques de `src/GenerateB.c:555–615` (notamment `Q`, `psi0`, `ctemp`, `t1/t2/t3`) et l'oracle séparé de `tests/validate_gaussian_kernel_cuda.py:34–67`. Les coefficients ne sont pas simplifiés en abandonnant les termes d'ordre élevé.

## 3. Architecture conservée : C99, ABI C et CUDA

Le code scientifique **reste C99 pur** côté ADDA/MinGW. Aucun en-tête CUDA, type `cuComplex`, lancement `<<< >>>`, appel cuBLAS, cuFFT ou `cudaMemcpy` n'est introduit dans le frontend. Le code CUDA est masqué derrière les wrappers et le contrat C ABI suivant, déclaré dans `src/cudamatvec_backend.h` :

```c
int adda_cuda_incident_gaussian_beam(
    const double *coords_xyz, size_t ndip,
    const double *beam_center_xyz,
    const double *prop_xyz,
    const double *ex_xyz, const double *ey_xyz,
    double wave_num, double scale_x,
    double scale_z, double s, int model,
    void *out_xyz_complex);
```

Le frontend `src/GenerateB.c` transmet les `3*ndip` coordonnées doubles (`DipoleCoord`), les trois vecteurs physiques, les facteurs d'échelle et la destination complexe existante `b`. Le modèle est `1`, `3` ou `5`. La sortie contient **trois complexes par dipôle** : paires réel/imaginaire contiguës, au format **FP32 ou FP64 du binaire** ; les calculs internes complexes sont en **FP64 dans les deux précisions**, puis convertis uniquement à l'écriture de la sortie. La qualité des données d'entrée et du solveur aval dépend toutefois de la précision globale sélectionnée.

| Couche | Fichiers | Fonction |
|---|---|---|
| Frontend C99 | `src/GenerateB.c` | Admissibilité scientifique, préparation des axes, dispatch des modèles, chemin CPU original |
| En-tête C ABI | `src/cudamatvec_backend.h` | Déclaration C sans types CUDA, taille/précision et erreur |
| Split CUDA | `src/wrappermatvec_backend.cpp`, `src/kernel.cu/.h/.def` | Allocation/transferts via wrapper, calcul CUDA par dipôle |
| Monolithique CUDA | `src/cudamatvec_backend.cu` | Même API externe et calcul GPU |
| Fonctionnalités précédentes | MatVec/cuBLAS/cuFFT existants | Architecture et chemins historiques préservés |

Les compilations validées couvrent **4 DLL backend** (split FP32/FP64 et monolithique FP32/FP64), et **8 exécutables ADDA** : six variantes split `full`, `slice`, `low_mem` en simple/double précision, plus deux variantes monolithiques. Les paramètres de génération et la sémantique des champs sont identiques d'une variante à l'autre.

### Activation, contrôles de sécurité et retour CPU

```powershell
$env:ADDA_CUDA_ILLUMINATION_GAUSSIAN = "1"  # GPU uniquement si admissible
$env:ADDA_CUDA_ILLUMINATION_GAUSSIAN = "0"  # boucle C99 originale
```

**Opt-in strict :** la voie CUDA est désactivée par défaut. Son activation exige simultanément :

- compilation avec `ADDA_CUDA`, sans `SPARSE` ni `PARALLEL` ;
- absence de substrat (`!surface`) ;
- faisceau `B_LMINUS`, `B_DAVIS3` ou `B_BARTON5` ;
- variable exactement égale à `1` ;
- précision et disposition mémoire valides : `sizeof(doublecomplex)==2*sizeof(float/double)` et valeur cohérente de `adda_cuda_backend_real_bytes()` ;
- absence de débordement des tailles `3*local_nvoid_Ndip` pour les coordonnées et les complexes.

La branche GPU ne traite que les voxels locaux ; les domaines MPI/SPARSE conservent leur chemin historique. **Si un cas n'est pas admissible, la boucle CPU reste inchangée**. **Si le wrapper GPU est appelé mais échoue, `LogError` est fatal** (aucun fallback silencieux). Le journal fournit, pour chaque polarisation calculée :

```text
Incident field backend: CUDA (Gaussian beam, model 1).
Incident field backend: CUDA (Gaussian beam, model 3).
Incident field backend: CUDA (Gaussian beam, model 5).
```

Chaque ligne correspond au modèle exécuté, non à trois modèles simultanés dans un seul lancement.

## 4. Validation scientifique et numérique — résultats vérifiés

### 4.1. Compilations : 8/8 exécutables et 4/4 DLL

Les 4 DLL couvrent les précisions et architectures split/monolithique. Les exécutables testés couvrent les six variantes split et deux monolithiques. Les contrôles CPU et GPU se font toujours sur **un même exécutable** par scénario, en changeant uniquement les variables `ADDA_CUDA_ILLUMINATION_GAUSSIAN=0/1` et en maintenant les autres voies CUDA optionnelles désactivées.

### 4.2. Tests directs indépendants NumPy : 36/36 PASS

Source inspectée : **`tests/results_gaussian_direct_v1/gaussian_vs_numpy.json`**. Script : `tests/validate_gaussian_kernel_cuda.py`.

| Dimension de couverture | Valeur |
|---|---|
| DLL | 4 : split/mono × FP32/FP64 |
| Modèles | 3 : L−, Davis3, Barton5 |
| Tailles | `ndip=1,17,70` |
| Total | **4 × 3 × 3 = 36 tests PASS** |
| Max. erreur relative FP64 enregistrée | **1,58 × 10⁻¹⁵** |
| Max. erreur absolue FP64 enregistrée | **1,13 × 10⁻¹⁵** |
| Max. erreur relative FP32 enregistrée | **4,46 × 10⁻⁸** |
| Max. erreur absolue FP32 enregistrée | **3,20 × 10⁻⁸** |

La comparaison utilise un oracle NumPy mathématiquement indépendant du code CUDA, des centres et axes non triviaux, des coordonnées aléatoires et des positions sur/quasi sur l'axe. `precision_bytes=4/8` est contrôlé via le wrapper.

**Tolérances des scripts :** la comparaison directe accepte `relative <= 2e-5` (FP32) / `2e-10` (FP64), **ou** `absolute <= 2e-6` / `2e-10` respectivement. Ces seuils ne doivent pas être confondus avec les maxima réellement observés ci-dessus.

### 4.3. Validation intégrée ADDA contre C99 : 48/48 PASS

Sources inspectées : `tests/results_gaussian_pipeline_v1/<exe>/summary.json` et `tests/results_gaussian_mono_v1/<exe>/summary.json`. Script : `tests/validate_gaussian_illumination_cuda.py`.

| Architecture | Exécutables | Cas par exécutable | Total PASS |
|---|---|---:|---:|
| Split full | `adda_cuda`, `adda_cuda_single` | 6 | 12/12 |
| Split slice | `adda_cuda_slice`, `adda_single_slice` | 6 | 12/12 |
| Split low_mem | `adda_low_mem_double`, `adda_low_mem` | 6 | 12/12 |
| Monolithique | `adda_cuda`, `adda_cuda_single` | 6 | 12/12 |
| **Total** | **8 exécutables** | **3 faisceaux × 2 configurations** | **48/48** |

Chaque exécutable a été confronté pour les **six** scénarios :

- `lminus_centered8` et `lminus_oblique12` ;
- `davis3_centered8` et `davis3_oblique12` ;
- `barton5_centered8` et `barton5_oblique12`.

Le cas centré utilise une sphère `8³` et le centre `(0,0,0)`. Le cas oblique utilise une sphère `12³`, le centre `(0.2,-0.3,0.7)` et la propagation `(1,2,3)` normalisée par ADDA. Paramètres communs : `-shape sphere -m 1.5 0.1 -eps 4 -iter bcgs2 -int poi -pol ldr -sym no -scat_matr none -store_beam`.

Contrôles réellement effectués pour **chaque** scénario et les deux polarisations X/Y :

- **`IncBeam-X` et `IncBeam-Y`** : tous les dipôles enregistrés, les **10 colonnes** (coordonnées, intensité, parties réelle/imaginaire des trois composantes), finitude et égalité du nombre de lignes ;
- **`CrossSec-X` et `CrossSec-Y`** : champs scalaires, avec présence obligatoire de `Cext`, `Qext`, `Cabs`, `Qabs` ;
- journal : **deux occurrences exactes** du marqueur modèle `1/3/5` en GPU, aucune en CPU ;
- réussite du processus et conservation des options/du binaire entre les deux routes.

Tolérances de `validate_gaussian_illumination_cuda.py` : normalisées **`3e-6` FP64** et **`3e-4` FP32**, ou plancher absolu pour les champs `2e-10` FP64 / `2e-6` FP32, pour les coordonnées `1e-10` / `1e-8`, et pour les sections `2e-10` / `2e-6`.

**Mesures présentes dans les huit synthèses :** toutes les colonnes de champ et sections des **quatre** variantes FP64 présentent un écart publié nul après arrondi d'écriture ; en FP32, le maximum normalisé observé sur les colonnes de champ vaut environ **3,94 × 10⁻⁷**, et celui des sections environ **1,07 × 10⁻⁷**. Ces résultats correspondent à des fichiers décimaux produits par ADDA, et ne constituent **pas** une garantie d'identité binaire des calculs internes.

## 5. Mesures de performance : trois périmètres à ne pas confondre

### 5.1. Audit préalable au sixième jalon : pipeline ancien CPU/GPU

Source : `tests/results_remaining_pipeline_v2/adda_cuda/benchmark.json`, script `tests/bench_remaining_cuda_pipeline.py`.

| Sphère | Ancien pipeline options CPU, temps mur | Ancien pipeline options CUDA, temps mur | Gain |
|---|---:|---:|---:|
| `48³` | 1,275 s | 0,714 s | 1,79× |
| `64³` | 2,459 s | 1,260 s | 1,95× |
| `96³` | 9,487 s | 5,106 s | 1,86× |

Ces chiffres concernent les **anciennes voies optionnelles GPU**, non la nouvelle illumination gaussienne. Ils sont **présentés comme contexte de profilage pré-jalon seulement** : il serait incorrect de leur attribuer le gain au kernel Gaussian.

### 5.2. Benchmark Barton5 propre au sixième jalon : quatre grilles contrôlées

Source **vérifiée au moment de la rédaction** : `tests/results_gaussian_barton5_benchmark_v1/adda_cuda/benchmark.json`, script `tests/bench_gaussian_illumination_cuda.py`. Les **quatre** entrées `16/32/48/96` existent, avec `passed:true` et `failures:[]` pour chacune.

Un même binaire `adda_cuda.exe`, une sphère, `-beam barton5 4`, deux polarisations, **sans `-Cpr`**, et toutes les autres voies CUDA facultatives fixées à `0`. Seul `ADDA_CUDA_ILLUMINATION_GAUSSIAN` commute de `0` à `1`. Le script vérifie les marqueurs GPU et `CrossSec-X/Y`, mesure `wall_seconds` avec `perf_counter` et extrait du log, lorsqu'il existe, le temps **`incident beam:`**.

| Grille | Temps `incident beam` CPU | Temps `incident beam` CUDA | Gain rubrique | Wall CPU | Wall CUDA | Gain wall |
|---|---:|---:|---:|---:|---:|---:|
| `16³` | 0,001 s | **0,000 s (arrondi)** | non calculable | 0,531 s | 0,411 s | **1,29×** |
| `32³` | 0,003 s | 0,001 s | 3,00× | 0,528 s | 0,527 s | **1,00×** |
| `48³` | 0,010 s | 0,003 s | 3,33× | 0,828 s | 0,813 s | **1,02×** |
| `96³` | **0,092 s** | **0,009 s** | **10,22×** | **7,089 s** | **6,969 s** | **1,017×** |

Le temps `incident beam` est **un chronométrage d'ADDA** avec résolution et arrondi limités, **pas le temps du seul kernel CUDA**. À `16³`, `0.000 s` signifie « inférieur à la résolution de sortie », pas « aucun calcul » ; aucun quotient de ce temps n'est présenté. Le temps `wall` inclut initialisation, solveur, autres opérations et E/S : la forte accélération locale à `96³` **ne se transforme pas** en gain global équivalent. Le nombre de dipôles et la configuration matérielle gouvernent le point d'équilibre ; aucun gain universel n'est garanti.

Les chiffres précis du JSON à `96³` sont `cpu.wall_seconds=7.08860519999871`, `gpu.wall_seconds=6.968541499998537`, `cpu.incident_beam_s=0.092`, `gpu.incident_beam_s=0.009`.

## 6. Reproduction et traçabilité

Depuis `E:\msna6\test_chat_on_steroid\adda-cuda` sous PowerShell, avec les bibliothèques CUDA et le runtime Windows disponibles :

```powershell
# 36 vérifications NumPy : 4 bibliothèques x 3 modèles x 3 tailles.
# Fournir un répertoire inédit.
python -B tests/validate_gaussian_kernel_cuda.py --results tests/results_gaussian_direct_REPRO_v2

# Six cas intégrés par exécutable : ne jamais réutiliser un dossier déjà peuplé.
python -B tests/validate_gaussian_illumination_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --results tests/results_gaussian_pipeline_REPRO_dp
python -B tests/validate_gaussian_illumination_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda_single.exe --results tests/results_gaussian_pipeline_REPRO_sp

# Comparaison du coût de l'illumination Barton5 seule (sans -Cpr).
python -B tests/bench_gaussian_illumination_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --grid 16 32 48 96 --results tests/results_gaussian_barton5_REPRO_v2
```

Pour couvrir les **8 exécutables** intégrés, répéter le deuxième validateur avec `--exe` pointant vers chacun des six exécutables split et les deux monolithiques du répertoire de compilation correspondant. Le nom de l'exécutable et son chemin dans `summary.json` identifient la variante : les deux noms `adda_cuda` et `adda_cuda_single` se rencontrent dans les dossiers split **et** monolithiques, qu'il ne faut pas confondre.

Les artefacts originaux, à **conserver sans écrasement**, sont :

- `tests/results_gaussian_direct_v1/gaussian_vs_numpy.json` — 36 tests directs, erreurs FP64/FP32.
- `tests/results_gaussian_pipeline_v1/<exe>/summary.json` — six exécutables split, 36 cas.
- `tests/results_gaussian_mono_v1/<exe>/summary.json` — deux exécutables monolithiques, 12 cas.
- `tests/results_gaussian_barton5_benchmark_v1/adda_cuda/benchmark.json` — quatre grilles Barton5, chronométrage et comparaison CrossSec.
- `tests/results_remaining_pipeline_v2/adda_cuda/benchmark.json` — comparaison d'anciennes étapes CUDA, **hors périmètre du gain Gaussian**.

Le validateur intégré écrit aussi `IncBeam-X/Y`, `CrossSec-X/Y` et les journaux sous `<résultats>/<exe>/<modèle>_<configuration>/0` ou `1`; le benchmark écrit ses dossiers `barton5_sphere_<N>/0` et `1`. Les scripts contrôlent l'existence des sorties et refusent les dossiers de cas déjà présents. Utiliser un nouveau suffixe `REPRO` pour une reproduction, jamais les dossiers `_v1` archivés.

## 7. Limites scientifiques et techniques

1. **Familles couvertes** : les approximations **L−, Davis3 et Barton5** sont portées, pas tous les faisceaux d'ADDA. Les sources dipolaires, faisceaux Bessel et autres prescriptions continuent selon leurs chemins précédents CPU/Fortran ou leur disponibilité historique. Le mode Gaussian avec substrat est rejeté par ADDA ; il ne devient pas pris en charge par ce jalon.
2. **Configuration GPU** : séquentiel, non-SPARSE, sans surface, opt-in explicite. CPU reste la référence de comparaison et de reproduction ; pas de réorganisation des algorithmes de diffusion, solveurs ou fichiers.
3. **Précision** : arithmétique interne double en GPU, **sortie FP32** lorsque le binaire ADDA est simple précision. Les écarts dans les sorties intégrées reflètent les seuils/arrondis et peuvent être plus importants pour les quantités proches de zéro ; ne pas utiliser des pourcentages relatifs non régularisés pour conclure à une différence physique.
4. **Performance** : le kernel est `O(Ndip)` mais les copies vers et depuis le GPU et le reste d'ADDA dominent sur certains problèmes. Les gains observés (jusqu'à **10,22×** pour la rubrique beam à `96³`) ne prouvent ni un gain comparable sur l'exécution entière ni un bénéfice systématique pour toutes les grilles.
5. **Portabilité et validation** : la validation couvre 4 DLL, 8 variantes, 3 modèles et deux géométries représentatives ; elle ne couvre pas toutes les tailles d'objet, orientations, configurations optiques, architectures GPU ni la totalité des interactions ADDA. Les critères de validation restent ceux des scripts cités.

## 8. Archivage du sixième jalon — action réservée à l'agent principal

**Archive attendue :** `zip/adda-cuda_20261115_illumination_gaussienne_cuda_validee_sources_projets.zip`, à créer **après l'ajout de ce rapport** en préservant toutes les archives précédentes. L'archive devrait contenir les sources/projets, scripts et synthèses pertinentes, un manifeste et les éléments de traçabilité retenus par l'agent principal.

**État à la rédaction :** ce rapport est rédigé sous `doc/` uniquement. **Aucun ZIP n'a été produit, inspecté ou haché par ce rédacteur** ; le chemin de l'archive est un nom cible et **aucun SHA-256 n'est revendiqué**. L'agent principal renseignera le contenu réel, le manifeste et la somme SHA-256 après création et vérification.

---

**Conclusion.** Le sixième jalon préserve les expressions C99 historiques de trois faisceaux gaussiens et les expose à un backend CUDA par C ABI sans dévier de l'architecture ADDA. Les vérifications directes (36/36) et intégrées (48/48) sont réussies. Le benchmark Barton5 complet confirme une réduction marquée du coût local de génération du faisceau sur la plus grande grille testée, mais un gain très modeste sur le temps total du programme.
