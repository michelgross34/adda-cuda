#ifndef ADDA_GPU_UTILS_H
#define ADDA_GPU_UTILS_H

#include <stddef.h>

#ifdef ADDA_GPU_USE_OPENCL
#include <CL/cl.h>
typedef cl_int AddaGpuStatus;
#define ADDA_GPU_SUCCESS CL_SUCCESS
#else
#include <cuda_runtime_api.h>
typedef cudaError_t AddaGpuStatus;
#define ADDA_GPU_SUCCESS cudaSuccess
#endif

#ifdef __cplusplus
extern "C" {
#endif

AddaGpuStatus gpu_initialize(void);
AddaGpuStatus gpu_synchronize(void);
AddaGpuStatus gpu_shutdown(void);
const char *gpu_error_string(AddaGpuStatus status);

AddaGpuStatus allocate_gpu(void **dst, size_t bytes);
AddaGpuStatus free_gpu(void *ptr);
AddaGpuStatus copy_cpu_to_gpu(void *dst, const void *src, size_t bytes);
AddaGpuStatus copy_gpu_to_cpu(void *dst, const void *src, size_t bytes);
AddaGpuStatus copy_gpu_to_gpu(void *dst, const void *src, size_t bytes);
AddaGpuStatus gpu_memset(void *ptr, int value, size_t bytes);

#ifdef ADDA_GPU_USE_OPENCL
AddaGpuStatus adda_gpu_opencl_attach(cl_context context,
                                     cl_command_queue queue);
void adda_gpu_opencl_detach(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
