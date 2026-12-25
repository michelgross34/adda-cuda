#ifndef ADDA_GPU_UTILS_H
#define ADDA_GPU_UTILS_H

#include <stddef.h>

#if defined(ADDA_GPU_USE_OPENCL) || defined(OPENCL)
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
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

typedef struct AddaGpuFftPlan AddaGpuFftPlan;

typedef struct {
    unsigned int rank;
    size_t dims[3];
    size_t batches;
    size_t element_bytes;
    int normalize;
} AddaGpuFftConfig;

AddaGpuStatus gpu_fft_plan_create(AddaGpuFftPlan **plan,
                                  const AddaGpuFftConfig *config,
                                  void *buffer);
AddaGpuStatus gpu_fft_plan_execute(AddaGpuFftPlan *plan,
                                   void *buffer,
                                   int inverse);
AddaGpuStatus gpu_fft_plan_destroy(AddaGpuFftPlan *plan);

typedef struct {
    #if defined(ADDA_CUDA_SINGLE_BACKEND) || defined(ADDA_GPU_SINGLE_BACKEND)
    float x;
    float y;
    #else
    double x;
    double y;
    #endif
} Complex;

typedef struct {
    void *ptr;
} ComplexGPUPtr;

typedef struct {
    Complex *ptr;
} ComplexCPUPtr;

AddaGpuStatus gpu_dot_complex(ComplexGPUPtr a,
                              ComplexGPUPtr b,
                              size_t n,
                              int conjugate_b,
                              Complex *result);

AddaGpuStatus gpu_fft_backend_plan_create(AddaGpuFftPlan **plan,
                                          const AddaGpuFftConfig *config,
                                          void *buffer);
AddaGpuStatus gpu_fft_backend_plan_execute(AddaGpuFftPlan *plan,
                                           void *buffer,
                                           int inverse);
AddaGpuStatus gpu_fft_backend_plan_destroy(AddaGpuFftPlan *plan);

#if defined(ADDA_GPU_USE_OPENCL) || defined(OPENCL)
AddaGpuStatus adda_gpu_opencl_attach(cl_context context,
                                     cl_command_queue queue);
void adda_gpu_opencl_detach(void);
#endif

#ifdef __cplusplus
}
#endif

#endif
