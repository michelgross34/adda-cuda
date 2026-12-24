# Dependencies for the ADDA OpenCL build

- [VkFFT](https://github.com/DTolm/VkFFT), version 1.3.4, commit `066a17c17068c0f11c9298d848c2976c71fad1c1`. The library headers and MIT license are in `VkFFT/`.
- [Khronos OpenCL-Headers](https://github.com/KhronosGroup/OpenCL-Headers), tag `v2025.07.22`, commit `8a97ebc88daa3495d6f57ec10bb515224400186f`.
- [Khronos OpenCL-ICD-Loader](https://github.com/KhronosGroup/OpenCL-ICD-Loader), tag `v2025.07.22`, commit `ad770a1b64c6b8d5f2ed4e153f22e4f45939f27f`.
- CLBlast, built from the installation used by `CUDA_OCL`; headers, CMake
  package files, import library, DLL and license are in `CLBlast/`.

The Khronos source directories retain their upstream license files. The loader
dispatches to an installed GPU vendor driver. The OpenCL target does not need
a CUDA Toolkit installation or an OpenCL SDK, but it requires the local CLBlast
runtime for complex dot products.
