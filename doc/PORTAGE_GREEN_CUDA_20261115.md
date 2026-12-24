# Portage CUDA : illumination et construction du tenseur de Green — validation du 15/11/2026

## Architecture conservée

- Frontend et algorithmes ADDA : C99, compilateur MinGW.
- Kernels parallèles : `src/kernel.cu`, compilé par NVCC avec MSVC, exposé par les fonctions `adda_kernel_*` de `src/kernel.h`.
- Wrappers C ABI pour les buffers complexes C99 opaques : `src/cudamatvec_backend.h`, `src/wrappermatvec_backend.cpp`.
- Backend historique monolithique `src/cudamatvec_backend.cu` maintenu, y compris double et simple précision.
- Les six variantes CUDA (full, slice, low_mem, FP32/FP64), cuBLAS et les calculs de solveur cuFFT préexistants sont préservés.
- Les autres prescriptions physiques, les fichiers de géométrie et les écritures disque restent sur CPU.

## Modifications

1. **Illumination onde plane** : `GenerateB.c` peut générer par CUDA le champ `b_i=e_pol exp(i*k*dot(r_i-r_center,prop))`. Les autres illuminations ne sont pas modifiées. Le code C99 pilote la génération via un wrapper, sans exposer le type `doublecomplex` au compilateur MSVC.
2. **Tenseur de Green spatial, point dipole** : six composantes complexes `xx,xy,xz,yy,yz,zz` calculées en CUDA selon `InterTerm_core()` pour la méthode `G_POINT_DIP`. Le centre singulier et le padding sont forcés à zéro ; dimensions anisotropes admises.
3. **FFT initiale du tenseur de Green** : les six FFT 3D de la construction `Dmatrix`, autrefois effectuées par FFTW sur CPU, sont calculées par cuFFT sur GPU, une composante à la fois. Les symétries selon y et z sont reconstruites avec les signes correspondants, puis les six spectres sont normalisés par `-1/(gridX*gridY*gridZ)` et réordonnés au format ADDA. La formule spatiale C99 peut aussi alimenter cette FFT lorsqu'une prescription différente est utilisée.
4. Le portage précédent des **champs diffusés** n'est pas supprimé.

## Activation et contrôle de concordance

Les deux nouvelles étapes Green restent **désactivées par défaut**, car les mesures de performance ne démontrent pas encore un bénéfice systématique sur des petites/moyennes grilles.

```powershell
$env:ADDA_CUDA_GREEN_POINT = "1"   # génération spatiale Green G_POINT_DIP en CUDA
$env:ADDA_CUDA_GREEN_FFT   = "1"   # six FFT initiales via cuFFT
$env:ADDA_CUDA_ILLUMINATION = "0"  # optionnel : référence C99 pour illumination
$env:ADDA_CUDA_FARFIELD    = "0"   # optionnel : référence CPU champs diffusés
```

Pour comparer exactement les mêmes binaires, placer `ADDA_CUDA_GREEN_POINT=0` et `ADDA_CUDA_GREEN_FFT=0` dans la campagne témoin.

La génération spatiale point-dipole CUDA exige `ADDA_CUDA`, `reduced_FFT`, pas de substrat, pas de MPI / PARALLEL, ni SPARSE. Toutes les autres configurations retiennent le calcul CPU initial. La FFT initiale CUDA ne prend en charge que la grille réduite, sans substrat.

L'illumination standard par onde plane CUDA est active par défaut pour les configurations CUDA séquentielles compatibles ; `ADDA_CUDA_ILLUMINATION=0` force l'original C99.

## Résultats de validation

Tests effectués en mode **Debug** sur Titan V, NVCC CUDA 11.8 + MSVC / MinGW 11.2 :

- **Compilation : 6/6 exécutables CUDA split** et bibliothèques monolithiques FP64/FP32 compilés et liés.
- **Spectres de Green : 12/12 PASS** contre NumPy `fft.fftn`, trois grilles non cubiques et quatre bibliothèques CUDA (split/monolithique, simple/double). Six composantes complexes comparées, avec parités et normalisation.
- **Green spatial point dipole : 12/12 PASS** contre les formules analytiques en NumPy, y compris voxel anisotrope ; même ensemble de bibliothèques et trois grilles.
- **Green spatial + FFT + solveur complet, CPU vs CUDA : 13/13 PASS** pour les six variantes split (3 doubles full, 2 simples full et 2 chacune des 4 variantes slice/low_mem).
- **Backends monolithiques : 4/4 PASS** (2 cas double et 2 cas simple).
- **Autre formulation FCD : 2/2 PASS**, la génération spatiale garde son calcul C99 et la FFT initiale peut passer par cuFFT.
- **Illumination onde plane : 6/6 PASS** sur les variantes full double/simple et trois cas.
- **Sphère 48³, 57 856 dipôles : PASS**, sections efficaces `CrossSec-X` et `CrossSec-Y` identiques à la précision publiée ; amplitudes et Mueller restent conformes avec la génération spatiale et les FFT sur CUDA.

Seuil utilisé pour les observables des campagnes complètes : écart maximal normalisé par le maximum des données du fichier, 5e-6 en FP64 et 5e-4 en FP32 ; pour les FFT NumPy les seuils sont 2e-12 FP64 et 2e-5 FP32 ; Green spatial direct 2e-13 FP64 et 3e-6 FP32. Ne pas interpréter ce critère global comme une erreur relative composante par composante près des zéros.

### Performance contrôlée

Sphère 48³, 57 856 dipôles, deux exécutions séparées sous CUDA Debug :

- `init Dmatrix` **CPU** : 0,130 s.
- `init Dmatrix` **GPU Green spatial + cuFFT** : 0,171 s.
- Temps total interne CPU ~1,462 s, GPU ~1,419 s. La variation globale inclut d'autres étapes et ne prouve pas une accélération du Green.

**Conclusion : exactitude numérique validée, pas de gain de vitesse pour cette taille.** Une prochaine optimisation devrait supprimer l'aller-retour mémoire GPU→CPU→GPU intermédiaire entre génération du Green et FFT avant de mettre ce chemin par défaut.

## Scripts reproductibles

```powershell
python tests/validate_green_fft_cuda.py
python tests/validate_green_spatial_cuda.py
python tests/validate_green_full_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe
python tests/validate_green_full_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda_single.exe --quick
python tests/validate_green_fcd_fft_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe --quick
python tests/validate_illumination_cuda.py --exe build_farfield_cuda_debug/bin/adda_cuda.exe
```

Pour éviter le refus d'écrasement du validateur, utiliser un nouveau dossier `--results` à chaque nouvelle campagne.

## Sauvegarde

Archive **nouvelle et indépendante** dans `adda-cuda/zip/adda-cuda_20261115_green_cuda_valide_sources_projets.zip`. Contient les fichiers suivis de Git (sources, CMake, fichiers projet, scripts), les nouvelles sources de validation et les rapports, plus manifeste SHA256, patch Git et petits fichiers JSON de synthèse. Ne contient pas les builds temporaires ni fichiers bruts de résultats. L'archive précédente du portage des champs diffusés n'est pas touchée.

## Limites du portage intégral

- La génération de la géométrie arbitraire et sa lecture à partir de fichiers restent sur CPU.
- Les prescriptions de Green FCD, FCD_ST, NLOC, NLOC_AV, IGT et les interactions de surface restent évaluées spatialement sur CPU ; seul le cas point dipole standard est GPU.
- Les quantités globales Cext/Cabs, les forces mécaniques et les intégrations adaptatives sont encore gérées en C99.
- Le GPU Green a été validé sur de petites grilles variées et une sphère 48³, pas sur les très grands problèmes ni Linux.

