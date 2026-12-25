#include "gpu_utils.h"
#include <limits.h>
#include <stdlib.h>
#include <stdint.h>

#if defined(ADDA_GPU_USE_OPENCL) || defined(OPENCL)

#include "oclcore.h"
#include <clblast_c.h>
#define VKFFT_BACKEND 3
#include <vkFFT.h>
#define ADDA_GPU_INVALID_VALUE CL_INVALID_VALUE

static cl_context gpu_context;
static cl_command_queue gpu_queue;
static ComplexGPUPtr dot_output;

struct AddaGpuFftPlan {
    VkFFTApplication application;
    cl_context context;
    cl_device_id device;
    pfUINT buffer_bytes;
    size_t scratch_bytes;
};

AddaGpuStatus adda_gpu_opencl_attach(cl_context context,
                                     cl_command_queue queue)
{
    if (!context || !queue) return CL_INVALID_CONTEXT;
    gpu_context = context;
    gpu_queue = queue;
    return CL_SUCCESS;
}

void adda_gpu_opencl_detach(void)
{
    gpu_context = NULL;
    gpu_queue = NULL;
}

AddaGpuStatus gpu_initialize(void)
{
    return gpu_context && gpu_queue ? CL_SUCCESS : CL_INVALID_CONTEXT;
}

AddaGpuStatus gpu_synchronize(void)
{
    return gpu_queue ? clFinish(gpu_queue) : CL_INVALID_COMMAND_QUEUE;
}

AddaGpuStatus gpu_shutdown(void)
{
    AddaGpuStatus status = CL_SUCCESS;
    if (dot_output.ptr) {
        status = free_gpu(dot_output.ptr);
        if (status == CL_SUCCESS) dot_output.ptr = NULL;
    }
    adda_gpu_opencl_detach();
    return status;
}

const char *gpu_error_string(AddaGpuStatus status)
{
    switch (status) {
    case CL_SUCCESS: return "CL_SUCCESS";
    case CL_INVALID_VALUE: return "CL_INVALID_VALUE";
    case CL_INVALID_CONTEXT: return "CL_INVALID_CONTEXT";
    case CL_INVALID_COMMAND_QUEUE: return "CL_INVALID_COMMAND_QUEUE";
    case CL_INVALID_MEM_OBJECT: return "CL_INVALID_MEM_OBJECT";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_OUT_OF_HOST_MEMORY: return "CL_OUT_OF_HOST_MEMORY";
    case CL_OUT_OF_RESOURCES: return "CL_OUT_OF_RESOURCES";
    default: return "OpenCL error";
    }
}

AddaGpuStatus allocate_gpu(void **dst, size_t bytes)
{
    cl_int status;
    cl_mem memory;
    if (!dst || *dst || !bytes) return CL_INVALID_VALUE;
    if (!gpu_context) return CL_INVALID_CONTEXT;
    memory = clCreateBuffer(gpu_context, CL_MEM_READ_WRITE, bytes, NULL, &status);
    if (status == CL_SUCCESS) *dst = (void *)memory;
    return status;
}

AddaGpuStatus free_gpu(void *ptr)
{
    return ptr ? clReleaseMemObject((cl_mem)ptr) : CL_SUCCESS;
}

AddaGpuStatus copy_cpu_to_gpu(void *dst, const void *src, size_t bytes)
{
    if (!bytes) return CL_SUCCESS;
    if (!dst || !src) return CL_INVALID_VALUE;
    if (!gpu_queue) return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueWriteBuffer(gpu_queue, (cl_mem)dst, CL_TRUE, 0, bytes,
                                src, 0, NULL, NULL);
}

AddaGpuStatus copy_gpu_to_cpu(void *dst, const void *src, size_t bytes)
{
    if (!bytes) return CL_SUCCESS;
    if (!dst || !src) return CL_INVALID_VALUE;
    if (!gpu_queue) return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueReadBuffer(gpu_queue, (cl_mem)src, CL_TRUE, 0, bytes,
                               dst, 0, NULL, NULL);
}

AddaGpuStatus copy_gpu_to_gpu(void *dst, const void *src, size_t bytes)
{
    if (!bytes) return CL_SUCCESS;
    if (!dst || !src) return CL_INVALID_VALUE;
    if (!gpu_queue) return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueCopyBuffer(gpu_queue, (cl_mem)src, (cl_mem)dst,
                               0, 0, bytes, 0, NULL, NULL);
}

AddaGpuStatus gpu_memset(void *ptr, int value, size_t bytes)
{
    unsigned char pattern = (unsigned char)value;
    if (!bytes) return CL_SUCCESS;
    if (!ptr) return CL_INVALID_MEM_OBJECT;
    if (!gpu_queue) return CL_INVALID_COMMAND_QUEUE;
    return clEnqueueFillBuffer(gpu_queue, (cl_mem)ptr, &pattern,
                               sizeof(pattern), 0, bytes, 0, NULL, NULL);
}

AddaGpuStatus gpu_fft_plan_create(AddaGpuFftPlan **plan,
                                  const AddaGpuFftConfig *config,
                                  void *buffer)
{
    size_t elements = 1;
    unsigned int i;
    if (!plan || *plan || !config || !buffer ||
        config->rank < 1 || config->rank > 3 ||
        !config->batches || !config->element_bytes) {
        return ADDA_GPU_INVALID_VALUE;
    }
    for (i = 0; i < config->rank; ++i) {
        if (!config->dims[i] || elements > SIZE_MAX / config->dims[i])
            return ADDA_GPU_INVALID_VALUE;
        elements *= config->dims[i];
    }
    if (elements > SIZE_MAX / config->batches)
        return ADDA_GPU_INVALID_VALUE;
    return gpu_fft_backend_plan_create(plan, config, buffer);
}

AddaGpuStatus gpu_fft_plan_execute(AddaGpuFftPlan *plan, void *buffer, int inverse)
{
    if (!plan || !buffer || (inverse != 0 && inverse != 1))
        return ADDA_GPU_INVALID_VALUE;
    return gpu_fft_backend_plan_execute(plan, buffer, inverse);
}

AddaGpuStatus gpu_fft_plan_destroy(AddaGpuFftPlan *plan)
{
    return gpu_fft_backend_plan_destroy(plan);
}

AddaGpuStatus gpu_fft_backend_plan_create(AddaGpuFftPlan **out,
                                          const AddaGpuFftConfig *cfg,
                                          void *buffer)
{
    AddaGpuFftPlan *plan;
    cl_context active_context = gpu_context ? gpu_context : context;
    cl_command_queue active_queue = gpu_queue ? gpu_queue : command_queue;
    cl_int status;
    size_t bytes;
    size_t elements = 1;
    unsigned int i;
    VkFFTConfiguration vk_config = VKFFT_ZERO_INIT;
    VkFFTResult result;

    if (!out || *out || !cfg || !buffer || !active_context || !active_queue)
        return CL_INVALID_VALUE;
    plan = (AddaGpuFftPlan *)calloc(1, sizeof(*plan));
    if (!plan) return CL_OUT_OF_HOST_MEMORY;
    plan->context = active_context;
    status = clGetCommandQueueInfo(active_queue, CL_QUEUE_DEVICE,
                                   sizeof(plan->device), &plan->device, NULL);
    if (status != CL_SUCCESS) { free(plan); return status; }
    status = clGetMemObjectInfo((cl_mem)buffer, CL_MEM_SIZE,
                                sizeof(bytes), &bytes, NULL);
    if (status != CL_SUCCESS) { free(plan); return status; }
    for (i = 0; i < cfg->rank; ++i) {
        if (!cfg->dims[i] || elements > SIZE_MAX / cfg->dims[i]) {
            free(plan);
            return CL_INVALID_VALUE;
        }
        elements *= cfg->dims[i];
    }
    if (elements > SIZE_MAX / cfg->batches ||
        elements * cfg->batches > bytes / cfg->element_bytes) {
        free(plan);
        return CL_INVALID_VALUE;
    }
    plan->buffer_bytes = bytes;
    vk_config.FFTdim = cfg->rank;
    for (i = 0; i < cfg->rank; ++i) vk_config.size[i] = cfg->dims[i];
    vk_config.numberBatches = cfg->batches;
    vk_config.doublePrecision = (cfg->element_bytes == 2 * sizeof(double));
    vk_config.normalize = cfg->normalize ? 1 : 0;
    vk_config.device = &plan->device;
    vk_config.context = &plan->context;
    vk_config.bufferSize = &plan->buffer_bytes;
    vk_config.buffer = (cl_mem *)&buffer;
    result = initializeVkFFT(&plan->application, vk_config);
    if (result != VKFFT_SUCCESS) {
        free(plan);
        return CL_INVALID_OPERATION;
    }
    if (plan->application.configuration.tempBuffer &&
        plan->application.configuration.tempBuffer[0]) {
        status = clGetMemObjectInfo(plan->application.configuration.tempBuffer[0],
                                    CL_MEM_SIZE, sizeof(plan->scratch_bytes),
                                    &plan->scratch_bytes, NULL);
        if (status != CL_SUCCESS) {
            deleteVkFFT(&plan->application);
            free(plan);
            return status;
        }
        oclMem += plan->scratch_bytes;
        if (oclMemPeak < oclMem) oclMemPeak = oclMem;
        if (oclMemMaxObj < plan->scratch_bytes) oclMemMaxObj = plan->scratch_bytes;
    }
    *out = plan;
    return CL_SUCCESS;
}

AddaGpuStatus gpu_fft_backend_plan_execute(AddaGpuFftPlan *plan,
                                           void *buffer,
                                           int inverse)
{
    VkFFTLaunchParams params = VKFFT_ZERO_INIT;
    cl_command_queue active_queue = gpu_queue ? gpu_queue : command_queue;
    if (!plan || !buffer || !active_queue || (inverse != 0 && inverse != 1))
        return CL_INVALID_VALUE;
    params.commandQueue = &active_queue;
    params.buffer = (cl_mem *)&buffer;
    return VkFFTAppend(&plan->application, inverse ? 1 : -1, &params)
               == VKFFT_SUCCESS ? CL_SUCCESS : CL_INVALID_OPERATION;
}

AddaGpuStatus gpu_fft_backend_plan_destroy(AddaGpuFftPlan *plan)
{
    if (!plan) return CL_SUCCESS;
    deleteVkFFT(&plan->application);
    oclMem -= plan->scratch_bytes;
    free(plan);
    return CL_SUCCESS;
}

AddaGpuStatus gpu_dot_complex(ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
                              int conjugate_b, Complex *result)
{
    const ComplexGPUPtr x = conjugate_b ? b : a;
    const ComplexGPUPtr y = conjugate_b ? a : b;
    CLBlastStatusCode status;
    cl_command_queue active_queue = gpu_queue ? gpu_queue : command_queue;
    if (!result || (conjugate_b != 0 && conjugate_b != 1) || n > INT_MAX)
        return CL_INVALID_VALUE;
    if (!n) {
        result->x = 0.0;
        result->y = 0.0;
        return CL_SUCCESS;
    }
    if (!a.ptr || !b.ptr) return CL_INVALID_VALUE;
    if (!active_queue) return CL_INVALID_COMMAND_QUEUE;
    if (!dot_output.ptr) {
        AddaGpuStatus allocation = allocate_gpu(&dot_output.ptr, sizeof(Complex));
        if (allocation != CL_SUCCESS) return allocation;
    }
#if defined(ADDA_GPU_SINGLE_BACKEND)
    status = (conjugate_b ? CLBlastCdotc : CLBlastCdotu)(
        n, (cl_mem)dot_output.ptr, 0, (cl_mem)x.ptr, 0, 1,
        (cl_mem)y.ptr, 0, 1, &active_queue, NULL);
#else
    status = (conjugate_b ? CLBlastZdotc : CLBlastZdotu)(
        n, (cl_mem)dot_output.ptr, 0, (cl_mem)x.ptr, 0, 1,
        (cl_mem)y.ptr, 0, 1, &active_queue, NULL);
#endif
    if (status != CLBlastSuccess) return CL_INVALID_OPERATION;
    return copy_gpu_to_cpu(result, dot_output.ptr, sizeof(Complex));
}

#else

#include <cufft.h>
#include <cublas_v2.h>
#define ADDA_GPU_INVALID_VALUE cudaErrorInvalidValue

struct AddaGpuFftPlan {
    cufftHandle handle;
    int precision_single;
};

static cublasHandle_t blas_handle;

AddaGpuStatus gpu_initialize(void)
{
    return cudaSuccess;
}

AddaGpuStatus gpu_synchronize(void)
{
    return cudaDeviceSynchronize();
}

AddaGpuStatus gpu_shutdown(void)
{
    AddaGpuStatus status = cudaDeviceSynchronize();
    if (blas_handle) {
        if (cublasDestroy(blas_handle) != CUBLAS_STATUS_SUCCESS &&
            status == cudaSuccess) status = cudaErrorUnknown;
        blas_handle = NULL;
    }
    return status;
}

const char *gpu_error_string(AddaGpuStatus status)
{
    return cudaGetErrorString(status);
}

AddaGpuStatus allocate_gpu(void **dst, size_t bytes)
{
    if (!dst || *dst || !bytes) return cudaErrorInvalidValue;
    return cudaMalloc(dst, bytes);
}

AddaGpuStatus free_gpu(void *ptr)
{
    return cudaFree(ptr);
}

AddaGpuStatus copy_cpu_to_gpu(void *dst, const void *src, size_t bytes)
{
    if (!bytes) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

AddaGpuStatus copy_gpu_to_cpu(void *dst, const void *src, size_t bytes)
{
    if (!bytes) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

AddaGpuStatus copy_gpu_to_gpu(void *dst, const void *src, size_t bytes)
{
    if (!bytes) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    return cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
}

AddaGpuStatus gpu_memset(void *ptr, int value, size_t bytes)
{
    if (!bytes) return cudaSuccess;
    if (!ptr) return cudaErrorInvalidValue;
    return cudaMemset(ptr, value, bytes);
}

AddaGpuStatus gpu_fft_plan_create(AddaGpuFftPlan **plan,
                                  const AddaGpuFftConfig *config,
                                  void *buffer)
{
    size_t elements = 1;
    unsigned int i;
    if (!plan || *plan || !config || !buffer ||
        config->rank < 1 || config->rank > 3 ||
        !config->batches || !config->element_bytes) {
        return ADDA_GPU_INVALID_VALUE;
    }
    for (i = 0; i < config->rank; ++i) {
        if (!config->dims[i] || elements > SIZE_MAX / config->dims[i])
            return ADDA_GPU_INVALID_VALUE;
        elements *= config->dims[i];
    }
    if (elements > SIZE_MAX / config->batches)
        return ADDA_GPU_INVALID_VALUE;
    return gpu_fft_backend_plan_create(plan, config, buffer);
}

AddaGpuStatus gpu_fft_plan_execute(AddaGpuFftPlan *plan, void *buffer, int inverse)
{
    if (!plan || !buffer || (inverse != 0 && inverse != 1))
        return ADDA_GPU_INVALID_VALUE;
    return gpu_fft_backend_plan_execute(plan, buffer, inverse);
}

AddaGpuStatus gpu_fft_plan_destroy(AddaGpuFftPlan *plan)
{
    return gpu_fft_backend_plan_destroy(plan);
}

static AddaGpuStatus cufft_status(cufftResult status)
{
    return status == CUFFT_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

AddaGpuStatus gpu_fft_backend_plan_create(AddaGpuFftPlan **out,
                                          const AddaGpuFftConfig *cfg,
                                          void *buffer)
{
    int dims[3];
    size_t elements = 1;
    unsigned int i;
    cufftResult status;
    if (!out || *out || !cfg || !buffer ||
        cfg->rank < 1 || cfg->rank > 3 || !cfg->batches ||
        !cfg->element_bytes) return cudaErrorInvalidValue;
    if (cfg->element_bytes != 2 * sizeof(float) &&
        cfg->element_bytes != 2 * sizeof(double)) return cudaErrorInvalidValue;
    for (i = 0; i < cfg->rank; ++i) {
        if (!cfg->dims[i] || cfg->dims[i] > INT_MAX ||
            elements > SIZE_MAX / cfg->dims[i]) return cudaErrorInvalidValue;
        elements *= cfg->dims[i];
        dims[cfg->rank - 1 - i] = (int)cfg->dims[i];
    }
    if (cfg->batches > INT_MAX || elements > SIZE_MAX / cfg->batches)
        return cudaErrorInvalidValue;
    {
        AddaGpuFftPlan *plan = (AddaGpuFftPlan *)calloc(1, sizeof(*plan));
        if (!plan) return cudaErrorMemoryAllocation;
        plan->precision_single = (cfg->element_bytes == 2 * sizeof(float));
        status = cufftPlanMany(&plan->handle, (int)cfg->rank, dims,
                               NULL, 1, (int)elements,
                               NULL, 1, (int)elements,
                               plan->precision_single ? CUFFT_C2C : CUFFT_Z2Z,
                               (int)cfg->batches);
        if (status != CUFFT_SUCCESS) {
            free(plan);
            return cufft_status(status);
        }
        *out = plan;
    }
    return cudaSuccess;
}

AddaGpuStatus gpu_fft_backend_plan_execute(AddaGpuFftPlan *plan,
                                           void *buffer,
                                           int inverse)
{
    int direction;
    if (!plan || !buffer || (inverse != 0 && inverse != 1))
        return cudaErrorInvalidValue;
    direction = inverse ? CUFFT_INVERSE : CUFFT_FORWARD;
    if (plan->precision_single)
        return cufft_status(cufftExecC2C(plan->handle,
                                         (cufftComplex *)buffer,
                                         (cufftComplex *)buffer, direction));
    return cufft_status(cufftExecZ2Z(plan->handle,
                                     (cufftDoubleComplex *)buffer,
                                     (cufftDoubleComplex *)buffer, direction));
}

AddaGpuStatus gpu_fft_backend_plan_destroy(AddaGpuFftPlan *plan)
{
    cufftResult status;
    if (!plan) return cudaSuccess;
    status = cufftDestroy(plan->handle);
    free(plan);
    return cufft_status(status);
}

AddaGpuStatus gpu_dot_complex(ComplexGPUPtr a, ComplexGPUPtr b, size_t n,
                              int conjugate_b, Complex *result)
{
    const ComplexGPUPtr x = conjugate_b ? b : a;
    const ComplexGPUPtr y = conjugate_b ? a : b;
    cublasStatus_t status;
    if (!result || (conjugate_b != 0 && conjugate_b != 1) || n > INT_MAX)
        return cudaErrorInvalidValue;
    if (!n) {
        result->x = 0.0;
        result->y = 0.0;
        return cudaSuccess;
    }
    if (!a.ptr || !b.ptr) return cudaErrorInvalidValue;
    if (!blas_handle) {
        status = cublasCreate(&blas_handle);
        if (status != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    }
#if defined(ADDA_CUDA_SINGLE_BACKEND)
    status = (conjugate_b ? cublasCdotc : cublasCdotu)(
        blas_handle, (int)n, (const cuFloatComplex *)x.ptr, 1,
        (const cuFloatComplex *)y.ptr, 1, (cuFloatComplex *)result);
#else
    status = (conjugate_b ? cublasZdotc : cublasZdotu)(
        blas_handle, (int)n, (const cuDoubleComplex *)x.ptr, 1,
        (const cuDoubleComplex *)y.ptr, 1, (cuDoubleComplex *)result);
#endif
    return status == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

#endif
