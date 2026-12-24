#include "gpu_utils.h"

#ifdef ADDA_GPU_USE_OPENCL

static cl_context gpu_context;
static cl_command_queue gpu_queue;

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
    adda_gpu_opencl_detach();
    return CL_SUCCESS;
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

#else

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
    return cudaDeviceSynchronize();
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

#endif
