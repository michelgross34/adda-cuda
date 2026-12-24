# ADDA-CUDA: seventh-milestone ZIP verification

Date: 2026-11-15.

ZIP: `zip/
adda-cuda_20261115_fft_z_batched_cuda_validee_sources_projets.zip
`.

Size: 2392498 bytes.

ZIP SHA256: `
c84129ab9534d97ee7abecda65f4c2a10ccc77b12abfa4da695042f92a6278ca
`.

Internal manifest SHA256: `ecfd98e26b452c66838406ee5a03775b099437ee88ca88f2ec752020525e10dc`.

Full package validation completed: 273 project entries including 157 tracked Git files, 77 compact evidence files, SHA256 manifest and binary Git patch; full ZIP CRC and per-entry size/SHA256 checked.

Scientific validation: old/new GPU split 12/12, monolithic 12/12; all per-dipole complex fields split 4/4 and monolithic 4/4; unaffected FULL route split 4/4 and monolithic 4/4; benchmark 12/12 configurations and 24/24 paired repetitions.

Average geometric speedup based on 12 paired medians: 1.031606x MatVec and 1.016161x total wall time; some configurations were slower.

All six earlier milestone ZIP files retained and verified SHA256 unchanged both before and after packaging.

This attestation and the .zip.sha256 sidecar were created AFTER the archive was finalized; they are intentionally kept outside the immutable ZIP.

PowerShell verification: `Get-FileHash -Algorithm SHA256 zip\
adda-cuda_20261115_fft_z_batched_cuda_validee_sources_projets.zip
`.