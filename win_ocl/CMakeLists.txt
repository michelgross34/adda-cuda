cmake_minimum_required(VERSION 3.20)

# Windows/OpenCL entry point.  The implementation and source lists remain in
# the repository-root CMakeLists.txt.
project(ADDA_WINDOWS_OPENCL LANGUAGES C)

if(NOT WIN32)
    message(FATAL_ERROR "win_ocl/CMakeLists.txt is intended for Windows.")
endif()

set(_ADDA_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

# OpenCL uses the C host implementation and runtime-compiled OpenCL kernels.
# No CUDA compiler or CUDA DLL is required for this configuration.
set(ADDA_OPENCL ON CACHE BOOL "Build the OpenCL executable" FORCE)
set(ADDA_OPENCL_SINGLE ON CACHE BOOL "Build single-precision OpenCL target" FORCE)
set(ADDA_OPENCL_SLICE ON CACHE BOOL "Build double-precision OpenCL slice target" FORCE)
set(ADDA_OPENCL_LOW_MEM ON CACHE BOOL "Build double-precision OpenCL low-memory target" FORCE)
set(ADDA_OPENCL_SINGLE_SLICE ON CACHE BOOL "Build single-precision OpenCL slice target" FORCE)
set(ADDA_OPENCL_LOW_MEM_SINGLE ON CACHE BOOL "Build single-precision OpenCL low-memory target" FORCE)
set(ADDA_CUDA OFF CACHE BOOL "Disable CUDA double-precision targets" FORCE)
set(ADDA_CUDA_SLICE OFF CACHE BOOL "Disable CUDA slice target" FORCE)
set(ADDA_CUDA_LOW_MEM OFF CACHE BOOL "Disable CUDA low-memory target" FORCE)
set(ADDA_CUDA_SINGLE OFF CACHE BOOL "Disable CUDA single-precision target" FORCE)
set(ADDA_CUDA_SINGLE_SLICE OFF CACHE BOOL "Disable CUDA single slice target" FORCE)
set(ADDA_CUDA_LOW_MEM_SINGLE OFF CACHE BOOL "Disable CUDA single low-memory target" FORCE)
set(ADDA_CUDA_SPLIT_BACKEND OFF CACHE BOOL "Do not build the CUDA split backend" FORCE)
# Keep the optional Fortran routines enabled so besselCS/bjndd_ are available.
# Select the compiler through CMAKE_Fortran_COMPILER in CLion when it is not on PATH.
set(ADDA_NO_FORTRAN OFF CACHE BOOL "Disable the optional Fortran routines" FORCE)

add_subdirectory("${_ADDA_ROOT}" "adda-core")

if(TARGET adda_ocl)
    set_target_properties(adda_ocl PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

