# Sixième jalon ADDA-CUDA — vérification post-archivage

Date : 15 novembre 2026.
Archive : `zip/
adda-cuda_20261115_illumination_gaussienne_cuda_validee_sources_projets.zip
`.
Taille : **2 335 496 octets**.
SHA-256 ZIP : `
296cbdc2be2fdef5b012f6c72bc44359764c459cd109a9f6b46d91c0049e3cde
`.
SHA-256 manifeste interne : `dbf17f0bf4ae1953125174a69805224733d02a60245c12c18a0199b8b839232a`.

Validation scientifique archivée : **36/36** tests directs NumPy, **48/48** scénarios ADDA CPU/CUDA (8 exécutables, 6 cas chacun), **4/4** grilles Barton5, 3 tailles de profilage du pipeline antérieur.

Lancement `python scripts/package_gaussian_validated.py` terminé avec `GAUSSIAN_ILLUMINATION_ARCHIVE_VERIFIED`, **261 fichiers**, dont **157 suivis Git** et **69 preuves compactes**. Vérification CRC complète, tailles et SHA-256 de chaque entrée, manifeste et patch Git ; **cinq archives précédentes conservées avec SHA-256 inchangés**.

Cette attestation postérieure à la création du ZIP et son fichier checksum sidecar restent volontairement hors de l'archive, afin de conserver l'archive immuable et éviter de lui faire contenir sa propre empreinte. Le rapport scientifique `doc/PORTAGE_ILLUMINATION_GAUSSIENNE_CUDA_20261115.md` est inclus dans l'archive.

Pour vérifier : `Get-FileHash -Algorithm SHA256 zip\
adda-cuda_20261115_illumination_gaussienne_cuda_validee_sources_projets.zip
`.