# Portage CUDA des champs diffusés : validation du 15 novembre 2026

Dépôt : `E:\msna6\test_chat_on_steroid\adda-cuda`
Révision de départ : `4145144`.

## Périmètre

Les **amplitudes de champ diffusé en champ lointain** sont calculées par GPU
dans les configurations CUDA prises en charge. Les projections vers les
polarités Epar/Eper, l'intégration angulaire, le calcul des matrices de
Mueller et les fichiers de sortie restent dans le code **C99/MinGW**.

Le calcul GPU reprend le modèle CPU de `CalcFieldFree` :
sommation des polarisations des dipôles avec les facteurs de phase,
projection transverse et correction IGT_SO optionnelle. La partie
CUDA calcule simultanément plusieurs directions et réduit les contributions
des dipôles sans copier toutes les sommes partielles sur CPU.

## Architecture préservée

- Frontend C99 : `src/crosssec.c`, `src/crosssec.h`, `src/CalculateE.c`.
- Interface binaire C ABI / buffers complexes sans types CUDA exposés à C99 :
  `src/cudamatvec_backend.h`.
- Backend partagé MinGW/G++ : `src/wrappermatvec_backend.cpp`.
- Kernels NVCC/MSVC : `src/kernel.cu`, `src/kernel.h`, `src/kernel.def`.
- Backend monolithique historique : `src/cudamatvec_backend.cu` et ses
  définitions d'exports `src/cudamatvec_backend*.def`.
- cuFFT et cuBLAS existants, utilisés pour le solveur, sont **inchangés**.
- Le calcul GPU est effectué en simple ou double précision selon la cible.
- `ADDA_CUDA_FARFIELD=0` force le calcul traditionnel sur CPU, ce qui
  permet une comparaison numérique avec **le même exécutable**.
- Sous modes substrat/surface, SPARSE ou PARALLEL, la méthode CPU est
  conservée. Aucune accélération CUDA n'est prétendue pour ces modes.
- Lorsque le backend CUDA annoncé est activé, les erreurs de GPU sont
  signalées explicitement, sans basculer silencieusement sur CPU.

## Validation de compilation

**Six cibles CUDA Windows Debug, toutes compilées et liées** :

| Cible | Précision | Organisation FFT |
|---|---|---|
| `adda_cuda` | double | full |
| `adda_cuda_slice` | double | slice |
| `adda_low_mem_double` | double | low_mem |
| `adda_cuda_single` | simple | full |
| `adda_single_slice` | simple | slice |
| `adda_low_mem` | simple | low_mem |

En outre, la compilation des 2 cibles monolithiques historiques
(`adda_cuda`, `adda_cuda_single`) a abouti à partir des bibliothèques
monolithiques NVCC reconstruites.

## Validation numérique

Même exécutable, `ADDA_CUDA_FARFIELD=0` pour le témoin CPU et `=1`
pour les nouveaux kernels. Comparaison numérique des amplitudes complexes,
matrices de Mueller et sections efficaces `CrossSec-X`, `CrossSec-Y` :

- `adda_cuda` : sphère 8³, ellipsoïde 16³ avec illumination oblique,
  sphère 12³ avec correction IGT_SO : **3/3 PASS**.
- `adda_cuda_single` : mêmes 3 cas : **3/3 PASS**.
- `adda_cuda_slice`, `adda_low_mem_double`,
  `adda_single_slice`, `adda_low_mem` :
  sphère 8³ et ellipsoïde 16³ oblique : **8/8 PASS**.
- Backend monolithique historique double et simple :
  sphère 8³ et ellipsoïde 16³ oblique : **4/4 PASS**.

Au total **18 comparaisons numériques de référence réussies**
pour les six variantes split et les deux chemins monolithiques.

La tolérance utilisée dans le validateur est le maximum de l'écart absolu
rapporté au maximum de l'amplitude présente dans chaque fichier,
`3e-6` pour le double et `3e-4` pour le simple.
Il s'agit d'une mesure globale, non d'une erreur relative composante par
composante aux zéros de champ. Les fichiers comparés incluent `ampl_scatgrid`,
`mueller_scatgrid`, `CrossSec-X`, `CrossSec-Y`.

### Test plus lourd en double précision

Sphère `-grid 48` : 57 856 dipôles, `-ntheta 180` angles, intégration
`-Csca` et matrices de diffusion. Les fichiers d'amplitudes `ampl`,
de Mueller `mueller`, `CrossSec-X` et `CrossSec-Y` sont conformes.
Les sections `Cext`, `Cabs`, `Csca` sont égales aux chiffres enregistrés
dans la référence CPU.

- Première exécution : champ diffusé CPU `0.810 s`, GPU `0.005 s` ;
  temps total interne CPU `1.4522 s`, GPU `0.6372 s`.
- Deuxième exécution, GPU initialisé : champ diffusé CPU `0.820 s`,
  GPU sous la résolution `0.005 s` du journal ;
  temps total interne CPU `1.4617 s`, GPU `0.6488 s`.
- Le gain total de programme est d'environ **2,25 à 2,28 fois** sur ce
  scénario. Le gain du noyau de diffusion lui-même est beaucoup plus
  élevé mais les chiffres `0.000` sont limités par la résolution
  du chronométrage ; il serait incorrect de calculer un facteur infini.

Le premier démarrage GPU peut être sensiblement plus long en raison de
l'initialisation du contexte et ne doit pas être utilisé pour extrapoler
les performances courantes.

## Reproduction

Depuis le répertoire racine du dépôt :

```powershell
cmake --build .\build_farfield_cuda_debug --target adda_cuda adda_cuda_slice adda_low_mem_double adda_cuda_single adda_single_slice adda_low_mem -j 6
python .\tests\validate_farfield_cuda.py --exe .\build_farfield_cuda_debug\bin\adda_cuda.exe
python .\tests\validate_farfield_cuda.py --exe .\build_farfield_cuda_debug\bin\adda_cuda_single.exe
python .\tests\validate_farfield_cuda.py --exe .\build_farfield_cuda_debug\bin\adda_cuda_slice.exe --quick
python .\tests\validate_farfield_cuda.py --exe .\build_farfield_cuda_debug\bin\adda_low_mem_double.exe --quick
python .\tests\validate_farfield_cuda.py --exe .\build_farfield_cuda_debug\bin\adda_single_slice.exe --quick
python .\tests\validate_farfield_cuda.py --exe .\build_farfield_cuda_debug\bin\adda_low_mem.exe --quick
```

Le script de validation refuse de remplacer un dossier de test existant.
Utiliser `--results .\tests\nouveau_resultat` lors d'un nouveau passage.

Mesures du cas plus lourd : `tests/bench_farfield_48.py` et
`tests/bench_farfield_48_repeat.py`.

## Archivage

Les sources, scripts et fichiers de configuration du projet sont réunis
dans le ZIP du dossier **`zip`** (dossier préexistant du dépôt).
Les fichiers volumineux des builds et les journaux bruts restent
dans le répertoire de travail. Un manifeste SHA-256 et un patch de
modifications sont inclus dans l'archive.

## Limites restantes

- Seul le **champ lointain sans substrat** est porté en CUDA ;
  les autres modes gardent le calcul CPU.
- Les sections d'extinction et d'absorption, intégrations et fichiers
  n'ont pas été portés et ne nécessitaient pas de l'être pour ce chantier.
- Le code a été validé sur une Titan V CUDA 11.8 avec MinGW 11.2 et MSVC,
  en Debug ; la reproductibilité sous Linux doit encore être testée.
- Aucun test à très grande taille (plusieurs millions de dipôles)
  n'a été exécuté pour ce portage particulier.

