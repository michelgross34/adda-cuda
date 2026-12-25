/* CUDA implementation of ADDA's sequential FFT MatVec.
 *
 * Two execution modes share the same C ABI:
 *   - full mode: the existing three-component zero-padded 3-D grid and cuFFT 3-D plan;
 *   - slice mode: a compact [3][gridZ][boxY][boxX] buffer, a batched 1-D Z
 *     transform, and ADDA_CUDA_SLICE_BATCH zero-padded XY slices processed
 *     together.  With the default batch=4, one cuFFT call performs 12 2-D
 *     transforms (4 kz slices x 3 vector components).
 *
 * In slice mode the transforms are
 *     FFT_Z -> for kz batches { FFT2_XY -> D(k)* -> IFFT2_XY } -> IFFT_Z .
 *
 * 1-D and 2-D transforms commute, so this is the same unnormalised 3-D DFT as
 * the full plan. Dmatrix already contains ADDA's -1/Ngrid normalization.
 */

#include "cudamatvec_backend.h"

#include <cuda_runtime.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <cuComplex.h>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <stdint.h>

/* The same CUDA source is compiled twice: once as the historical double
 * backend, and once with ADDA_CUDA_SINGLE_BACKEND for float32 data/FFT/BLAS.
 * The C ABI deliberately remains identical (scalar results cross it as
 * doubles), so MinGW C code needs no CUDA headers and both backends can share
 * cudamatvec.c. */
#ifdef ADDA_CUDA_SINGLE_BACKEND
/* Preserve access to the real FP64 cuBLAS entry points before the historical
 * token aliases below remap the main numerical data path to float32.  The
 * single-precision backend stores all large vectors as cuFloatComplex, but
 * scalar reductions are performed chunk-by-chunk on temporary
 * cuDoubleComplex buffers and accumulated on the CPU in double precision. */
typedef cuDoubleComplex AddaCudaDoubleComplex;
static inline cublasStatus_t addaCublasZdotu(cublasHandle_t h,int n,
                                              const AddaCudaDoubleComplex *x,int incx,
                                              const AddaCudaDoubleComplex *y,int incy,
                                              AddaCudaDoubleComplex *result)
{
    return cublasZdotu(h,n,x,incx,y,incy,result);
}
static inline cublasStatus_t addaCublasZdotc(cublasHandle_t h,int n,
                                              const AddaCudaDoubleComplex *x,int incx,
                                              const AddaCudaDoubleComplex *y,int incy,
                                              AddaCudaDoubleComplex *result)
{
    return cublasZdotc(h,n,x,incx,y,incy,result);
}
static inline cublasStatus_t addaCublasDznrm2(cublasHandle_t h,int n,
                                               const AddaCudaDoubleComplex *x,int incx,
                                               double *result)
{
    return cublasDznrm2(h,n,x,incx,result);
}

#  define cuDoubleComplex cuFloatComplex
#  define make_cuDoubleComplex make_cuFloatComplex
#  define cufftDoubleComplex cufftComplex
#  define cufftExecZ2Z cufftExecC2C
#  define CUFFT_Z2Z CUFFT_C2C
#  ifdef cublasZdotu
#    undef cublasZdotu
#  endif
#  ifdef cublasZdotc
#    undef cublasZdotc
#  endif
#  ifdef cublasDznrm2
#    undef cublasDznrm2
#  endif
#  define cublasZdotu cublasCdotu
#  define cublasZdotc cublasCdotc
#  define cublasDznrm2 cublasScnrm2
typedef float AddaCudaReal;
#else
typedef cuDoubleComplex AddaCudaDoubleComplex;
typedef double AddaCudaReal;
#endif

#include "lanier_full_ai_cuda.inc"

namespace {

static_assert(sizeof(cuDoubleComplex) == 2 * sizeof(AddaCudaReal),
              "CUDA complex type must be two packed scalar values");

/* LANIER_NESTED / LANIER_MULTIZONE keep one independent FULL6 coefficient set
 * and one lightweight cuFFT plan per ADDA domain block.  V2 shares a single
 * FFT grid and a single manually managed cuFFT work area across all blocks.
 * MAX_NMAT is 60 in ADDA; keep the backend limit equal to that public domain
 * limit without changing the C ABI. */
static const int LANIER_NESTED_MAX_SLOTS=60;
static const char *LANIER_MULTIZONE_BACKEND_VERSION="V2 shared-grid/shared-workspace";
/* Optional post-correction for reverse multiplicative Schwarz.
 * beta=0 preserves the historical V1 operator exactly.
 * beta!=0 applies
 *   P_beta r = P_R r + beta P_BJ (r - A P_R r),
 * where P_R is reverse multiplicative Schwarz and P_BJ is the existing
 * strict-mask additive multizone (block-Jacobi) operator.  This adds no
 * persistent GPU vectors; the existing nested scratch is reused. */
static double schwarzReverseGlobalBeta()
{
    static int initialized=0;
    static double beta=0.0;
    if(!initialized){
        const char *env=std::getenv("ADDA_LANIER_REVERSE_GLOBAL_BETA");
        if(env!=nullptr && *env!='\0'){
            char *end=nullptr;
            const double value=std::strtod(env,&end);
            if(end!=env && end!=nullptr && *end=='\0' && value==value){
                beta=value;
                if(beta < -1.0) beta=-1.0;
                if(beta >  1.0) beta= 1.0;
            }
        }
        initialized=1;
    }
    return beta;
}
struct NestedLanierState {
    bool initialized=false;
    int active_material=-1;
    size_t origin_x=0,origin_y=0,origin_z=0;
    size_t nx=0,ny=0,nz=0,n=0;
    size_t rx=0,ry=0,rz=0,nred=0;
    size_t gridComplexCount=0,coeffComplexCount=0;
    size_t fftWorkSize=0;
    cufftHandle plan=0;
    cuDoubleComplex *coeff=nullptr;
};

struct Context {
    bool initialized = false;
    AddaCudaMatVecConfig cfg{};
    bool slice_fft = false;
    bool low_mem_green = false; /* store only 0..Nx/2 Green tensor planes on GPU */
    size_t boxX = 0, boxY = 0, boxZ = 0;
    size_t DsizeX = 0;
    size_t gridYZ = 0;
    size_t gridN = 0;
    size_t gridComplexCount = 0;
    size_t boxXY = 0;
    size_t sliceN = 0;
    size_t sliceComplexCount = 0;
    size_t planeN = 0;
    size_t planeComplexCount = 0;
    size_t dComplexCount = 0;
    size_t rComplexCount = 0;

    cuDoubleComplex *d_D = nullptr;
    cuDoubleComplex *d_R = nullptr;
    cuDoubleComplex *d_cc = nullptr;
    size_t ccCapacity = 0;
    unsigned char *d_material = nullptr;
    unsigned short *d_position = nullptr;
    cuDoubleComplex *d_arg = nullptr;
    cuDoubleComplex *d_result = nullptr;
    /* ADDA_LANIER_REFERENCE15X_V4: independent box-sized circulant. */
    cuDoubleComplex *d_lanier_tmp = nullptr;   /* compact M^-1*v */
    cuDoubleComplex *d_lanier_grid = nullptr;  /* [3][nz][ny][nx] */
    cuDoubleComplex *d_lanier_coeff = nullptr; /* six reduced inverse spectra */
    size_t lanier_nx=0,lanier_ny=0,lanier_nz=0,lanierN=0;
    size_t lanier_rx=0,lanier_ry=0,lanier_rz=0,lanierNred=0;
    size_t lanierGridComplexCount=0,lanierCoeffComplexCount=0;
    cufftHandle planLanier3d = 0;
    bool lanier_initialized = false;
    AddaCudaReal lanier_full_sqrt_dipvol = static_cast<AddaCudaReal>(1);
    /* LANIER_PARTITION_V2: when >=0, FULL6 addresses only this material
     * inside its local bounding box. The normal global FULL6 path keeps -1. */
    int lanier_active_material = -1;
    size_t lanier_origin_x = 0, lanier_origin_y = 0, lanier_origin_z = 0;
    /* Row projection for local partition solves. -1 means full physical A. */
    int project_material = -1;
    /* LANIER_NESTED / LANIER_MULTIZONE strict-mask block-Jacobi states and compact scratch. */
    NestedLanierState nested[LANIER_NESTED_MAX_SLOTS]{};
    int nested_count=0;
    bool nested_initialized=false;
    cuDoubleComplex *d_nested_grid_shared=nullptr; /* max [3][nz][ny][nx] over zones */
    size_t nestedGridCapacity=0;
    void *d_nested_fft_work=nullptr; /* one cuFFT work area shared by all zone plans */
    size_t nestedFftWorkCapacity=0;
    cuDoubleComplex *d_nested_tmp1=nullptr; /* in-place input preservation */
    cuDoubleComplex *d_nested_tmp2=nullptr; /* per-slot accumulation */
    /* LANIER_MULTIZONE_SCHUR V2.1: two extra compact vectors allocated lazily.
     * The three legacy nested scratch vectors are reused for interface actions. */
    cuDoubleComplex *d_schur_corr=nullptr;  /* one-zone Schur/LDU correction */
    cuDoubleComplex *d_schur_input=nullptr; /* preserves src only for in-place application */
    double schur_omega=0.10; /* V2.1 signed damping of the first-order Schur feedback term */
    cuDoubleComplex *d_grid = nullptr;
    cuDoubleComplex *d_gridR = nullptr;
    cuDoubleComplex *d_slice = nullptr; /* [3][gridZ][boxY][boxX] */
    cuDoubleComplex *d_plane = nullptr; /* [batch][3][gridY][gridX] */
#ifdef ADDA_CUDA_SINGLE_BACKEND
    /* FP64 scratch used only for mixed-precision scalar reductions.
     * Large Krylov vectors remain float32. */
    AddaCudaDoubleComplex *d_reduce_a = nullptr;
    AddaCudaDoubleComplex *d_reduce_b = nullptr;
    size_t reduceCapacity = 0;
#endif
    void *d_fftWork = nullptr;          /* slice mode: shared Z/XY cuFFT workspace */
    size_t fftWorkSize = 0;

    /* Memory accounting. cudaMemGetInfo snapshots are device-wide; the
     * explicit counters describe only allocations owned by this backend. */
    size_t deviceTotalBytes = 0;
    size_t freeAfterContextBytes = 0;
    size_t freeAfterLibrariesBytes = 0;
    size_t explicitPeakBytes = 0;

    cufftHandle plan3d = 0; /* three component-major full 3-D transforms */
    cufftHandle planXY = 0; /* surface: 2-D XY transform for every z/component */
    cufftHandle planZ = 0;  /* surface: Z transform, executed once per component */
    cudaEvent_t matvec_start = nullptr;
    cudaEvent_t matvec_stop = nullptr;
    cublasHandle_t cublas = nullptr;

    /* CUDA-resident iterative-solver vectors. Host addresses are stable
     * identities. d_arg and d_result are reused for xvec and rvec; only the
     * remaining registered vectors require extra allocations. GPBiCGStab(2)
     * needs x/r/p + vec1..vec7 + Avecbuffer = 11 device vectors. */
    static const int ITER_VECTOR_MAX = 32;
    const void *iter_host[ITER_VECTOR_MAX] = {};
    cuDoubleComplex *iter_device[ITER_VECTOR_MAX] = {};
    size_t iter_count = 0;
    cuDoubleComplex *d_iter_extra = nullptr;
    size_t iter_extra_capacity = 0; /* number of complete nrows vectors */
    bool iter_initialized = false;
};

Context g;
char g_error[512] = {0};

/* Far-field storage is separate from the MatVec and Krylov scratch. All
 * per-angle scratch is capped independently of the number of requested
 * directions; dipole groups use a grid-stride loop for large particles. */
static const unsigned int FARFIELD_ANGLES_PER_TILE=32;
static const unsigned int FARFIELD_MAX_GROUPS=256;
static const unsigned int FARFIELD_THREADS=256;
struct FarfieldState {
    size_t ndip=0;
    unsigned int groups=0;
    cuDoubleComplex *d_pvec=nullptr;
    unsigned short *d_position=nullptr;
    double *d_directions=nullptr;
    cuDoubleComplex *d_partials=nullptr;
    cuDoubleComplex *d_output=nullptr;
    bool initialized=false;
};
FarfieldState ff;

void farfieldReleaseNoFail()
{
    if(ff.d_output) cudaFree(ff.d_output);
    if(ff.d_partials) cudaFree(ff.d_partials);
    if(ff.d_directions) cudaFree(ff.d_directions);
    if(ff.d_position) cudaFree(ff.d_position);
    if(ff.d_pvec) cudaFree(ff.d_pvec);
    ff=FarfieldState{};
}

__host__ __device__ inline cuDoubleComplex cmul(const cuDoubleComplex a, const cuDoubleComplex b)
{
    return make_cuDoubleComplex(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}

__host__ __device__ inline cuDoubleComplex cadd_hd(const cuDoubleComplex a, const cuDoubleComplex b)
{
    return make_cuDoubleComplex(a.x + b.x, a.y + b.y);
}

__host__ __device__ inline cuDoubleComplex csub_hd(const cuDoubleComplex a, const cuDoubleComplex b)
{
    return make_cuDoubleComplex(a.x - b.x, a.y - b.y);
}

__host__ __device__ inline cuDoubleComplex cscale_hd(const cuDoubleComplex a, const AddaCudaReal s)
{
    return make_cuDoubleComplex(a.x*s,a.y*s);
}

__host__ __device__ inline cuDoubleComplex cdiv_hd(const cuDoubleComplex a, const cuDoubleComplex b)
{
    const AddaCudaReal den=b.x*b.x+b.y*b.y;
    return make_cuDoubleComplex((a.x*b.x+a.y*b.y)/den,
                                (a.y*b.x-a.x*b.y)/den);
}

__host__ __device__ inline AddaCudaReal cabs2_hd(const cuDoubleComplex a)
{
    return a.x*a.x+a.y*a.y;
}

__host__ __device__ inline cuDoubleComplex cneg_hd(const cuDoubleComplex a)
{
    return make_cuDoubleComplex(-a.x, -a.y);
}

__host__ __device__ inline cuDoubleComplex cconj_hd(const cuDoubleComplex a)
{
    return make_cuDoubleComplex(a.x, -a.y);
}

void setError(const char *msg)
{
    std::snprintf(g_error,sizeof(g_error),"%s",msg != nullptr ? msg : "unknown CUDA MatVec error");
}

void setDetailedError(const char *what,const char *detail)
{
    std::snprintf(g_error,sizeof(g_error),"%s: %s",what,detail);
}

int failCuda(cudaError_t err, const char *what)
{
    if (err == cudaSuccess) return 0;
    setDetailedError(what,cudaGetErrorString(err));
    return -1;
}

const char *cufftErrorString(cufftResult err)
{
    switch (err) {
        case CUFFT_SUCCESS: return "CUFFT_SUCCESS";
        case CUFFT_INVALID_PLAN: return "CUFFT_INVALID_PLAN";
        case CUFFT_ALLOC_FAILED: return "CUFFT_ALLOC_FAILED";
        case CUFFT_INVALID_TYPE: return "CUFFT_INVALID_TYPE";
        case CUFFT_INVALID_VALUE: return "CUFFT_INVALID_VALUE";
        case CUFFT_INTERNAL_ERROR: return "CUFFT_INTERNAL_ERROR";
        case CUFFT_EXEC_FAILED: return "CUFFT_EXEC_FAILED";
        case CUFFT_SETUP_FAILED: return "CUFFT_SETUP_FAILED";
        case CUFFT_INVALID_SIZE: return "CUFFT_INVALID_SIZE";
        case CUFFT_UNALIGNED_DATA: return "CUFFT_UNALIGNED_DATA";
#if defined(CUFFT_INCOMPLETE_PARAMETER_LIST)
        case CUFFT_INCOMPLETE_PARAMETER_LIST: return "CUFFT_INCOMPLETE_PARAMETER_LIST";
#endif
#if defined(CUFFT_INVALID_DEVICE)
        case CUFFT_INVALID_DEVICE: return "CUFFT_INVALID_DEVICE";
#endif
#if defined(CUFFT_PARSE_ERROR)
        case CUFFT_PARSE_ERROR: return "CUFFT_PARSE_ERROR";
#endif
#if defined(CUFFT_NO_WORKSPACE)
        case CUFFT_NO_WORKSPACE: return "CUFFT_NO_WORKSPACE";
#endif
#if defined(CUFFT_NOT_IMPLEMENTED)
        case CUFFT_NOT_IMPLEMENTED: return "CUFFT_NOT_IMPLEMENTED";
#endif
#if defined(CUFFT_LICENSE_ERROR)
        case CUFFT_LICENSE_ERROR: return "CUFFT_LICENSE_ERROR";
#endif
#if defined(CUFFT_NOT_SUPPORTED)
        case CUFFT_NOT_SUPPORTED: return "CUFFT_NOT_SUPPORTED";
#endif
        default: return "unknown cuFFT error";
    }
}

int failCufft(cufftResult err, const char *what)
{
    if (err == CUFFT_SUCCESS) return 0;
    setDetailedError(what,cufftErrorString(err));
    return -1;
}

const char *cublasErrorString(cublasStatus_t err)
{
    switch (err) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
#if defined(CUBLAS_STATUS_NOT_SUPPORTED)
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
#endif
#if defined(CUBLAS_STATUS_LICENSE_ERROR)
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
#endif
        default: return "unknown cuBLAS error";
    }
}

int failCublas(cublasStatus_t err, const char *what)
{
    if (err == CUBLAS_STATUS_SUCCESS) return 0;
    setDetailedError(what,cublasErrorString(err));
    return -1;
}

bool checkedMul(size_t a, size_t b, size_t &out)
{
    if (a != 0 && b > SIZE_MAX / a) return false;
    out = a * b;
    return true;
}

bool checkedAddBytes(size_t a, size_t b, size_t &out)
{
    if (b > SIZE_MAX-a) return false;
    out=a+b;
    return true;
}

size_t explicitAllocationBytes()
{
    size_t total=0, bytes=0;
#define ADD_BYTES_IF(ptr,count,type) \
    do { \
        if ((ptr) != nullptr) { \
            if (!checkedMul((count),sizeof(type),bytes) || !checkedAddBytes(total,bytes,total)) return SIZE_MAX; \
        } \
    } while (0)
    ADD_BYTES_IF(g.d_D,g.dComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_R,g.rComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_cc,g.ccCapacity,cuDoubleComplex);
    ADD_BYTES_IF(g.d_material,g.cfg.ndip,unsigned char);
    ADD_BYTES_IF(g.d_position,g.cfg.nrows,unsigned short);
    ADD_BYTES_IF(g.d_arg,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(g.d_result,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(ff.d_pvec,3*ff.ndip,cuDoubleComplex);
    ADD_BYTES_IF(ff.d_position,3*ff.ndip,unsigned short);
    ADD_BYTES_IF(ff.d_directions,3*FARFIELD_ANGLES_PER_TILE,double);
    ADD_BYTES_IF(ff.d_partials,3*FARFIELD_ANGLES_PER_TILE*FARFIELD_MAX_GROUPS,cuDoubleComplex);
    ADD_BYTES_IF(ff.d_output,3*FARFIELD_ANGLES_PER_TILE,cuDoubleComplex);
    ADD_BYTES_IF(g.d_lanier_tmp,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(g.d_lanier_grid,g.lanierGridComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_lanier_coeff,g.lanierCoeffComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_nested_tmp1,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(g.d_nested_tmp2,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(g.d_schur_corr,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(g.d_schur_input,g.cfg.nrows,cuDoubleComplex);
    ADD_BYTES_IF(g.d_nested_grid_shared,g.nestedGridCapacity,cuDoubleComplex);
    if (g.d_nested_fft_work != nullptr) {
        if (!checkedAddBytes(total,g.nestedFftWorkCapacity,total)) return SIZE_MAX;
    }
    for(int ns=0;ns<LANIER_NESTED_MAX_SLOTS;ns++) {
        ADD_BYTES_IF(g.nested[ns].coeff,g.nested[ns].coeffComplexCount,cuDoubleComplex);
    }
    ADD_BYTES_IF(g.d_grid,g.gridComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_gridR,g.gridComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_slice,g.sliceComplexCount,cuDoubleComplex);
    ADD_BYTES_IF(g.d_plane,g.planeComplexCount,cuDoubleComplex);
#ifdef ADDA_CUDA_SINGLE_BACKEND
    ADD_BYTES_IF(g.d_reduce_a,g.reduceCapacity,AddaCudaDoubleComplex);
    ADD_BYTES_IF(g.d_reduce_b,g.reduceCapacity,AddaCudaDoubleComplex);
#endif
    if (g.d_fftWork != nullptr) {
        if (!checkedAddBytes(total,g.fftWorkSize,total)) return SIZE_MAX;
    }
    if (g.d_iter_extra != nullptr) {
        size_t vectors=0;
        if (!checkedMul(g.iter_extra_capacity,g.cfg.nrows,vectors) ||
            !checkedMul(vectors,sizeof(cuDoubleComplex),bytes) ||
            !checkedAddBytes(total,bytes,total)) return SIZE_MAX;
    }
#undef ADD_BYTES_IF
    return total;
}

void updateExplicitPeak()
{
    const size_t current=explicitAllocationBytes();
    if (current != SIZE_MAX && current > g.explicitPeakBytes) g.explicitPeakBytes=current;
}

int toInt(size_t x, const char *name)
{
    if (x > static_cast<size_t>(INT_MAX)) {
        std::snprintf(g_error,sizeof(g_error),"cuFFT dimension exceeds INT_MAX: %s",name);
        return -1;
    }
    return static_cast<int>(x);
}

int requestedDevice(int configured)
{
    if (configured >= 0) return configured;
    const char *env = std::getenv("ADDA_CUDA_DEVICE");
    if (env == nullptr || *env == '\0') return 0;
    errno = 0;
    char *end = nullptr;
    long v = std::strtol(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0' || v < 0 || v > INT_MAX) {
        setError("ADDA_CUDA_DEVICE must be a non-negative integer");
        return -1;
    }
    return static_cast<int>(v);
}

void freeContext()
{
    farfieldReleaseNoFail();
    if (g.cublas) { cublasDestroy(g.cublas); g.cublas = nullptr; }
    if (g.matvec_stop) { cudaEventDestroy(g.matvec_stop); g.matvec_stop = nullptr; }
    if (g.matvec_start) { cudaEventDestroy(g.matvec_start); g.matvec_start = nullptr; }
    if (g.planZ) { cufftDestroy(g.planZ); g.planZ = 0; }
    if (g.planXY) { cufftDestroy(g.planXY); g.planXY = 0; }
    if (g.planLanier3d) { cufftDestroy(g.planLanier3d); g.planLanier3d = 0; }
    for(int ns=0;ns<LANIER_NESTED_MAX_SLOTS;ns++) {
        if(g.nested[ns].plan){cufftDestroy(g.nested[ns].plan);g.nested[ns].plan=0;}
    }
    if (g.plan3d) { cufftDestroy(g.plan3d); g.plan3d = 0; }

    /* Do not call cudaFree(NULL) here. On CUDA 11.8 a null cudaFree is the
     * conventional way to force runtime/context initialization; doing that in
     * freeContext() before cudaSetDevice() would initialize the wrong/default
     * device. Only free allocations that actually exist. */
    if (g.d_iter_extra) { cudaFree(g.d_iter_extra); g.d_iter_extra = nullptr; }
#ifdef ADDA_CUDA_SINGLE_BACKEND
    if (g.d_reduce_b) { cudaFree(g.d_reduce_b); g.d_reduce_b = nullptr; }
    if (g.d_reduce_a) { cudaFree(g.d_reduce_a); g.d_reduce_a = nullptr; }
#endif
    if (g.d_fftWork) { cudaFree(g.d_fftWork); g.d_fftWork = nullptr; }
    if (g.d_plane) { cudaFree(g.d_plane); g.d_plane = nullptr; }
    if (g.d_slice) { cudaFree(g.d_slice); g.d_slice = nullptr; }
    if (g.d_gridR) { cudaFree(g.d_gridR); g.d_gridR = nullptr; }
    if (g.d_grid) { cudaFree(g.d_grid); g.d_grid = nullptr; }
    if (g.d_lanier_coeff) { cudaFree(g.d_lanier_coeff); g.d_lanier_coeff = nullptr; }
    if (g.d_lanier_grid) { cudaFree(g.d_lanier_grid); g.d_lanier_grid = nullptr; }
    for(int ns=0;ns<LANIER_NESTED_MAX_SLOTS;ns++) {
        if(g.nested[ns].coeff){cudaFree(g.nested[ns].coeff);g.nested[ns].coeff=nullptr;}
    }
    if (g.d_nested_fft_work) { cudaFree(g.d_nested_fft_work); g.d_nested_fft_work = nullptr; }
    if (g.d_nested_grid_shared) { cudaFree(g.d_nested_grid_shared); g.d_nested_grid_shared = nullptr; }
    if (g.d_schur_input) { cudaFree(g.d_schur_input); g.d_schur_input = nullptr; }
    if (g.d_schur_corr) { cudaFree(g.d_schur_corr); g.d_schur_corr = nullptr; }
    if (g.d_nested_tmp2) { cudaFree(g.d_nested_tmp2); g.d_nested_tmp2 = nullptr; }
    if (g.d_nested_tmp1) { cudaFree(g.d_nested_tmp1); g.d_nested_tmp1 = nullptr; }
    if (g.d_lanier_tmp) { cudaFree(g.d_lanier_tmp); g.d_lanier_tmp = nullptr; }
    if (g.d_result) { cudaFree(g.d_result); g.d_result = nullptr; }
    if (g.d_arg) { cudaFree(g.d_arg); g.d_arg = nullptr; }
    if (g.d_position) { cudaFree(g.d_position); g.d_position = nullptr; }
    if (g.d_material) { cudaFree(g.d_material); g.d_material = nullptr; }
    if (g.d_cc) { cudaFree(g.d_cc); g.d_cc = nullptr; }
    if (g.d_R) { cudaFree(g.d_R); g.d_R = nullptr; }
    if (g.d_D) { cudaFree(g.d_D); g.d_D = nullptr; }

    g = Context{};
}

cuDoubleComplex *iterDeviceVector(const void *host_id)
{
    if (!g.iter_initialized || host_id == nullptr) {
        setError("CUDA iterative-solver vectors are not initialized");
        return nullptr;
    }
    for (size_t i=0; i<g.iter_count; ++i) {
        if (g.iter_host[i] != nullptr && g.iter_host[i] == host_id) return g.iter_device[i];
    }
    setError("unknown host vector passed to CUDA iterative backend");
    return nullptr;
}

__global__ void scatterKernel(const cuDoubleComplex *arg,
                              cuDoubleComplex *grid,
                              const unsigned char *material,
                              const unsigned short *position,
                              const cuDoubleComplex *cc,
                              size_t ndip,
                              size_t gridX,
                              size_t gridY,
                              size_t gridN,
                              int her)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= ndip) return;

    const size_t p = 3 * i;
    const size_t x = position[p];
    const size_t y = position[p + 1];
    const size_t z = position[p + 2];
    const size_t index = (z * gridY + y) * gridX + x;
    const size_t mat = material[i];

#pragma unroll
    for (int c = 0; c < 3; ++c) {
        cuDoubleComplex a = arg[p + static_cast<size_t>(c)];
        if (her) a = cconj_hd(a);
        grid[static_cast<size_t>(c) * gridN + index] =
            cmul(cc[3 * mat + static_cast<size_t>(c)], a);
    }
}

__device__ inline void symMatVec(const cuDoubleComplex f[6],
                                 const cuDoubleComplex x[3],
                                 cuDoubleComplex y[3])
{
    y[0] = cadd_hd(cadd_hd(cmul(f[0],x[0]), cmul(f[1],x[1])), cmul(f[2],x[2]));
    y[1] = cadd_hd(cadd_hd(cmul(f[1],x[0]), cmul(f[3],x[1])), cmul(f[4],x[2]));
    y[2] = cadd_hd(cadd_hd(cmul(f[2],x[0]), cmul(f[4],x[1])), cmul(f[5],x[2]));
}

__device__ inline void reflMatVec(const cuDoubleComplex f[6],
                                  const cuDoubleComplex x[3],
                                  cuDoubleComplex y[3])
{
    y[0] = cadd_hd(cadd_hd(cmul(f[0],x[0]), cmul(f[1],x[1])), cmul(f[2],x[2]));
    y[1] = cadd_hd(cadd_hd(cmul(f[1],x[0]), cmul(f[3],x[1])), cmul(f[4],x[2]));
    y[2] = cadd_hd(cadd_hd(cneg_hd(cmul(f[2],x[0])), cneg_hd(cmul(f[4],x[1]))), cmul(f[5],x[2]));
}

__global__ void spectralMultiplyKernel(cuDoubleComplex *grid,
                                       const cuDoubleComplex *gridR,
                                       const cuDoubleComplex *D,
                                       const cuDoubleComplex *R,
                                       size_t gridX,
                                       size_t gridY,
                                       size_t gridZ,
                                       size_t gridN,
                                       size_t DsizeY,
                                       size_t DsizeZ,
                                       size_t RsizeY,
                                       int reduced,
                                       int transposed,
                                       int surface)
{
    const size_t index = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (index >= gridN) return;

    const size_t x0 = index % gridX;
    const size_t yz = index / gridX;
    const size_t y0 = yz % gridY;
    const size_t z0 = yz / gridY;

    cuDoubleComplex xv[3], yv[3], f[6];
#pragma unroll
    for (int c=0; c<3; ++c) xv[c] = grid[static_cast<size_t>(c)*gridN + index];

    size_t x=x0, y=y0, z=z0;
    if (transposed) {
        if (x>0) x=gridX-x;
        if (y>0) y=gridY-y;
        if (z>0) z=gridZ-z;
    }
    else {
        if (y>=DsizeY) y=gridY-y;
        if (z>=DsizeZ) z=gridZ-z;
    }
    const size_t dbase = 6 * ((x*DsizeZ + z)*DsizeY + y);
#pragma unroll
    for (int k=0; k<6; ++k) f[k]=D[dbase + static_cast<size_t>(k)];

    if (reduced) {
        if (y0>=DsizeY) {
            f[1]=cneg_hd(f[1]);
            if (z0>=DsizeZ) f[2]=cneg_hd(f[2]);
            else f[4]=cneg_hd(f[4]);
        }
        else if (z0>=DsizeZ) {
            f[2]=cneg_hd(f[2]);
            f[4]=cneg_hd(f[4]);
        }
    }
    symMatVec(f,xv,yv);

    if (surface) {
        cuDoubleComplex xr[3], yr[3];
#pragma unroll
        for (int c=0; c<3; ++c) xr[c] = gridR[static_cast<size_t>(c)*gridN + index];

        x=x0; y=y0; z=z0;
        if (transposed) {
            if (x>0) x=gridX-x;
            if (y>0) y=gridY-y;
        }
        else if (y>=RsizeY) y=gridY-y;

        const size_t rbase = 6 * ((x*gridZ + z)*RsizeY + y);
#pragma unroll
        for (int k=0; k<6; ++k) f[k]=R[rbase + static_cast<size_t>(k)];
        if (reduced && y0>=RsizeY) {
            f[1]=cneg_hd(f[1]);
            f[4]=cneg_hd(f[4]);
        }
        if (transposed) {
            f[2]=cneg_hd(f[2]);
            f[4]=cneg_hd(f[4]);
        }
        reflMatVec(f,xr,yr);
#pragma unroll
        for (int c=0; c<3; ++c) yv[c]=cadd_hd(yv[c],yr[c]);
    }

#pragma unroll
    for (int c=0; c<3; ++c) grid[static_cast<size_t>(c)*gridN + index]=yv[c];
}

__global__ void gatherKernel(const cuDoubleComplex *arg,
                             cuDoubleComplex *result,
                             const cuDoubleComplex *grid,
                             const unsigned char *material,
                             const unsigned short *position,
                             const cuDoubleComplex *cc,
                             size_t ndip,
                             size_t gridX,
                             size_t gridY,
                             size_t gridN,
                             int her)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= ndip) return;

    const size_t p = 3 * i;
    const size_t x = position[p];
    const size_t y = position[p + 1];
    const size_t z = position[p + 2];
    const size_t index = (z * gridY + y) * gridX + x;
    const size_t mat = material[i];

#pragma unroll
    for (int c=0; c<3; ++c) {
        cuDoubleComplex a = arg[p + static_cast<size_t>(c)];
        if (her) a = cconj_hd(a);
        cuDoubleComplex r = cadd_hd(a,
            cmul(cc[3*mat + static_cast<size_t>(c)],
                 grid[static_cast<size_t>(c)*gridN + index]));
        if (her) r = cconj_hd(r);
        result[p + static_cast<size_t>(c)] = r;
    }
}



/* ---------------- ADDA_LANIER_REFERENCE15X_V4 ----------------
 * Source-faithful three-level circulant application.
 * The CPU builder (lanier_precon.c) has already performed axis-wise
 * Chan/Lanier averaging, Fourier transformation, 3x3 inversion, and the
 * 1/N inverse-FFT normalization.  CUDA only scatters, FFTs, multiplies by the
 * reduced inverse spectrum, inverse FFTs, and gathers.
 */
__global__ void lanierBoxScatterKernel(const cuDoubleComplex *arg,
                                       cuDoubleComplex *grid,
                                       const unsigned short *position,
                                       size_t ndip,size_t nx,size_t ny,size_t n)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(i>=ndip) return;
    const size_t p=3*i;
    const size_t index=(static_cast<size_t>(position[p+2])*ny+position[p+1])*nx+position[p];
#pragma unroll
    for(int c=0;c<3;c++) grid[static_cast<size_t>(c)*n+index]=arg[p+static_cast<size_t>(c)];
}

__global__ void lanierBoxGatherKernel(const cuDoubleComplex *grid,
                                      cuDoubleComplex *out,
                                      const unsigned short *position,
                                      size_t ndip,size_t nx,size_t ny,size_t n)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(i>=ndip) return;
    const size_t p=3*i;
    const size_t index=(static_cast<size_t>(position[p+2])*ny+position[p+1])*nx+position[p];
#pragma unroll
    for(int c=0;c<3;c++) out[p+static_cast<size_t>(c)]=grid[static_cast<size_t>(c)*n+index];
}

/* LANIER_FULL uses the DDSCAT lattice-unit circulant M_hat ~= alpha_opt^-1-G_hat.
 * ADDA solves a symmetrically transformed system. With alpha_hat=cc/dipvol,
 * the corresponding right preconditioner is P=S_hat^-1 M_hat^-1 S_hat^-1,
 * S_hat=sqrt(alpha_hat). These kernels therefore multiply each 1/cc_sqrt by
 * sqrt(dipvol), without modifying the validated reference Lanier path. */
__global__ void lanierFullBoxScatterKernel(const cuDoubleComplex *arg,
                                           cuDoubleComplex *grid,
                                           const unsigned short *position,
                                           const unsigned char *material,
                                           const cuDoubleComplex *cc,
                                           size_t ndip,size_t nx,size_t ny,size_t n,AddaCudaReal sqrt_dipvol,
                                           int active_material,size_t x0,size_t y0,size_t z0)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(i>=ndip) return;
    const size_t mat=material[i];
    if(active_material>=0 && mat!=static_cast<size_t>(active_material)) return;
    const size_t p=3*i;
    const size_t gx=position[p],gy=position[p+1],gz=position[p+2];
    if(gx<x0 || gy<y0 || gz<z0) return;
    const size_t lx=gx-x0,ly=gy-y0,lz=gz-z0;
    if(lx>=nx || ly>=ny) return;
    const size_t index=(lz*ny+ly)*nx+lx;
    if(index>=n) return;
#pragma unroll
    for(int c=0;c<3;c++) {
        cuDoubleComplex v=cdiv_hd(arg[p+static_cast<size_t>(c)],cc[3*mat+static_cast<size_t>(c)]);
        grid[static_cast<size_t>(c)*n+index]=make_cuDoubleComplex(v.x*sqrt_dipvol,v.y*sqrt_dipvol);
    }
}

__global__ void lanierFullBoxGatherKernel(const cuDoubleComplex *grid,
                                          cuDoubleComplex *out,
                                          const unsigned short *position,
                                          const unsigned char *material,
                                          const cuDoubleComplex *cc,
                                          size_t ndip,size_t nx,size_t ny,size_t n,AddaCudaReal sqrt_dipvol,
                                          int active_material,size_t x0,size_t y0,size_t z0)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(i>=ndip) return;
    const size_t p=3*i;
    const size_t mat=material[i];
    if(active_material>=0 && mat!=static_cast<size_t>(active_material)) {
#pragma unroll
        for(int c=0;c<3;c++) out[p+static_cast<size_t>(c)]=make_cuDoubleComplex(0,0);
        return;
    }
    const size_t gx=position[p],gy=position[p+1],gz=position[p+2];
    if(gx<x0 || gy<y0 || gz<z0) {
#pragma unroll
        for(int c=0;c<3;c++) out[p+static_cast<size_t>(c)]=make_cuDoubleComplex(0,0);
        return;
    }
    const size_t lx=gx-x0,ly=gy-y0,lz=gz-z0;
    const size_t index=(lz*ny+ly)*nx+lx;
    if(lx>=nx || ly>=ny || index>=n) {
#pragma unroll
        for(int c=0;c<3;c++) out[p+static_cast<size_t>(c)]=make_cuDoubleComplex(0,0);
        return;
    }
#pragma unroll
    for(int c=0;c<3;c++) {
        cuDoubleComplex v=cdiv_hd(grid[static_cast<size_t>(c)*n+index],cc[3*mat+static_cast<size_t>(c)]);
        out[p+static_cast<size_t>(c)]=make_cuDoubleComplex(v.x*sqrt_dipvol,v.y*sqrt_dipvol);
    }
}

/* Project a compact physical MatVec result onto one material partition. */
__global__ void materialProjectionKernel(cuDoubleComplex *v,const unsigned char *material,
                                         size_t ndip,int active_material)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(i>=ndip || material[i]==static_cast<unsigned char>(active_material)) return;
    const size_t p=3*i;
    v[p]=v[p+1]=v[p+2]=make_cuDoubleComplex(0,0);
}

__global__ void lanierReducedMultiplyKernel(cuDoubleComplex *grid,
                                            const cuDoubleComplex *coef,
                                            size_t nx,size_t ny,size_t nz,size_t n,
                                            size_t rx,size_t ry,size_t rz,size_t nred)
{
    const size_t index=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if(index>=n) return;
    const size_t x=index%nx, yz=index/nx, y=yz%ny, z=yz/ny;
    const bool xr=x>nx/2, yr=y>ny/2, zr=z>nz/2;
    const size_t mx=xr ? nx-x : x;
    const size_t my=yr ? ny-y : y;
    const size_t mz=zr ? nz-z : z;
    const size_t ridx=(mx*ry+my)*rz+mz;
    (void)rx;
    const AddaCudaReal sxy=(xr^yr) ? static_cast<AddaCudaReal>(-1) : static_cast<AddaCudaReal>(1);
    const AddaCudaReal sxz=(xr^zr) ? static_cast<AddaCudaReal>(-1) : static_cast<AddaCudaReal>(1);
    const AddaCudaReal syz=(yr^zr) ? static_cast<AddaCudaReal>(-1) : static_cast<AddaCudaReal>(1);
    cuDoubleComplex m[6],v[3],w[3];
    m[0]=coef[0*nred+ridx];
    m[1]=cscale_hd(coef[1*nred+ridx],sxy);
    m[2]=cscale_hd(coef[2*nred+ridx],sxz);
    m[3]=coef[3*nred+ridx];
    m[4]=cscale_hd(coef[4*nred+ridx],syz);
    m[5]=coef[5*nred+ridx];
#pragma unroll
    for(int c=0;c<3;c++) v[c]=grid[static_cast<size_t>(c)*n+index];
    symMatVec(m,v,w);
#pragma unroll
    for(int c=0;c<3;c++) grid[static_cast<size_t>(c)*n+index]=w[c];
}
/* --------------------------- Slice FFT MatVec --------------------------- */
__global__ void scatterSliceKernel(const cuDoubleComplex *arg, cuDoubleComplex *slice,
                                   const unsigned char *material, const unsigned short *position,
                                   const cuDoubleComplex *cc, size_t ndip, size_t boxX, size_t boxY,
                                   int her)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if (i>=ndip) return;
    const size_t p=3*i, x=position[p], y=position[p+1], z=position[p+2];
    /* Z FFT batch layout: [z][c][y][x], with 3*boxXY interleaved transforms. */
    const size_t boxXY=boxX*boxY;
    const size_t index=(3*z)*boxXY+y*boxX+x, mat=material[i];
#pragma unroll
    for (int c=0;c<3;++c) {
        cuDoubleComplex a=arg[p+static_cast<size_t>(c)];
        if (her) a=cconj_hd(a);
        slice[index+static_cast<size_t>(c)*boxXY]=cmul(cc[3*mat+static_cast<size_t>(c)],a);
    }
}

__global__ void sliceToPlaneBatchKernel(const cuDoubleComplex *slice, cuDoubleComplex *plane,
                                        size_t kz0, size_t activeSlices,
                                        size_t boxX, size_t boxY, size_t gridX,
                                        size_t boxXY, size_t planeN)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    const size_t batchPlaneN=static_cast<size_t>(ADDA_CUDA_SLICE_BATCH)*planeN;
    if (i>=batchPlaneN) return;
    const size_t b=i/planeN;
    const size_t local=i-b*planeN;
    const size_t x=local%gridX, y=local/gridX;
    const bool valid=(b<activeSlices && x<boxX && y<boxY);
    const size_t src=valid ? (kz0+b)*3*boxXY+y*boxX+x : 0;
#pragma unroll
    for (int c=0;c<3;++c) {
        const size_t dst=(b*3+static_cast<size_t>(c))*planeN+local;
        plane[dst]=valid ? slice[src+static_cast<size_t>(c)*boxXY]
                         : make_cuDoubleComplex(0.0,0.0);
    }
}

__global__ void spectralMultiplySliceBatchKernel(cuDoubleComplex *plane, const cuDoubleComplex *D,
                                                 size_t kz0, size_t activeSlices,
                                                 size_t gridX, size_t gridY, size_t gridZ,
                                                 size_t planeN, size_t DsizeX, size_t DsizeY, size_t DsizeZ,
                                                 int reduced, int transposed, int lowMemGreen)
{
    const size_t index=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    const size_t activeN=activeSlices*planeN;
    if (index>=activeN) return;
    const size_t b=index/planeN;
    const size_t local=index-b*planeN;
    const size_t x0=local%gridX, y0=local/gridX, z0=kz0+b;
    cuDoubleComplex xv[3],yv[3],f[6];
#pragma unroll
    for (int c=0;c<3;++c)
        xv[c]=plane[(b*3+static_cast<size_t>(c))*planeN+local];
    size_t x=x0,y=y0,z=z0;
    bool rx=false,ry=false,rz=false;
    if (transposed) {
        if (x>0) x=gridX-x;
        if (y>0) y=gridY-y;
        if (z>0) z=gridZ-z;
    } else {
        if (lowMemGreen && x>=DsizeX) { x=gridX-x; rx=true; }
        if (y>=DsizeY) { y=gridY-y; ry=true; }
        if (z>=DsizeZ) { z=gridZ-z; rz=true; }
    }
    const size_t dbase=6*((x*DsizeZ+z)*DsizeY+y);
#pragma unroll
    for (int j=0;j<6;++j) f[j]=D[dbase+static_cast<size_t>(j)];
    if (reduced) {
        /* G=A I+B rr is even on diagonal and changes sign on an off-diagonal
         * component iff exactly one of its coordinate axes is reflected.
         * Component order is xx,xy,xz,yy,yz,zz. */
        if (rx != ry) f[1]=cneg_hd(f[1]);
        if (rx != rz) f[2]=cneg_hd(f[2]);
        if (ry != rz) f[4]=cneg_hd(f[4]);
    }
    symMatVec(f,xv,yv);
#pragma unroll
    for (int c=0;c<3;++c)
        plane[(b*3+static_cast<size_t>(c))*planeN+local]=yv[c];
}

__global__ void planeToSliceBatchKernel(const cuDoubleComplex *plane, cuDoubleComplex *slice,
                                        size_t kz0, size_t activeSlices,
                                        size_t boxX, size_t gridX, size_t boxXY,
                                        size_t planeN)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    const size_t activeN=activeSlices*boxXY;
    if (i>=activeN) return;
    const size_t b=i/boxXY;
    const size_t local=i-b*boxXY;
    const size_t x=local%boxX, y=local/boxX;
    const size_t src=y*gridX+x, dst=(kz0+b)*3*boxXY+local;
#pragma unroll
    for (int c=0;c<3;++c)
        slice[dst+static_cast<size_t>(c)*boxXY]=plane[(b*3+static_cast<size_t>(c))*planeN+src];
}

__global__ void gatherSliceKernel(const cuDoubleComplex *arg, cuDoubleComplex *result,
                                  const cuDoubleComplex *slice, const unsigned char *material,
                                  const unsigned short *position, const cuDoubleComplex *cc,
                                  size_t ndip, size_t boxX, size_t boxY, int her)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if (i>=ndip) return;
    const size_t p=3*i, x=position[p], y=position[p+1], z=position[p+2];
    const size_t boxXY=boxX*boxY;
    const size_t index=(3*z)*boxXY+y*boxX+x, mat=material[i];
#pragma unroll
    for (int c=0;c<3;++c) {
        cuDoubleComplex a=arg[p+static_cast<size_t>(c)];
        if (her) a=cconj_hd(a);
        cuDoubleComplex r=cadd_hd(a,cmul(cc[3*mat+static_cast<size_t>(c)],slice[index+static_cast<size_t>(c)*boxXY]));
        if (her) r=cconj_hd(r);
        result[p+static_cast<size_t>(c)]=r;
    }
}

__global__ void qmrMultKernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                              cuDoubleComplex c, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cmul(c,b[i]);
}

__global__ void qmrMultSelfKernel(cuDoubleComplex *a, cuDoubleComplex c, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cmul(c,a[i]);
}

__global__ void qmrLinComb1Kernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                  const cuDoubleComplex *c, cuDoubleComplex c1, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cadd_hd(cmul(c1,b[i]),c[i]);
}

__global__ void qmrLinCombKernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                 const cuDoubleComplex *c, cuDoubleComplex c1,
                                 cuDoubleComplex c2, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cadd_hd(cmul(c1,b[i]),cmul(c2,c[i]));
}

__global__ void qmrIncrem110Kernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                   const cuDoubleComplex *c, cuDoubleComplex c1,
                                   cuDoubleComplex c2, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cadd_hd(cadd_hd(cmul(c1,a[i]),cmul(c2,b[i])),c[i]);
}

__global__ void qmrIncrem111Kernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                   const cuDoubleComplex *c, cuDoubleComplex c1,
                                   cuDoubleComplex c2, cuDoubleComplex c3, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cadd_hd(cadd_hd(cmul(c1,a[i]),cmul(c2,b[i])),cmul(c3,c[i]));
}

__global__ void qmrIncrem01Kernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                  cuDoubleComplex c, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i] = cadd_hd(a[i],cmul(c,b[i]));
}

__global__ void qmrIncrem11DCKernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                    AddaCudaReal c1, cuDoubleComplex c2, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        const cuDoubleComplex r1 = make_cuDoubleComplex(c1*a[i].x,c1*a[i].y);
        a[i] = cadd_hd(r1,cmul(c2,b[i]));
    }
}

__global__ void iterCopyKernel(cuDoubleComplex *a, const cuDoubleComplex *b, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i]=b[i];
}

__global__ void iterIncrem10Kernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                   cuDoubleComplex c, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i]=cadd_hd(cmul(c,a[i]),b[i]);
}

__global__ void iterIncrem011Kernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                    const cuDoubleComplex *c, cuDoubleComplex c1,
                                    cuDoubleComplex c2, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i]=cadd_hd(a[i],cadd_hd(cmul(c1,b[i]),cmul(c2,c[i])));
}

__global__ void iterLinComb1ConjKernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                       const cuDoubleComplex *c, cuDoubleComplex c1, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i]=cadd_hd(cmul(c1,cconj_hd(b[i])),c[i]);
}

__global__ void iterIncrem110DCConjKernel(cuDoubleComplex *a, const cuDoubleComplex *b,
                                          const cuDoubleComplex *c, AddaCudaReal c1,
                                          cuDoubleComplex c2, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        const cuDoubleComplex ca=cconj_hd(a[i]);
        const cuDoubleComplex r1=make_cuDoubleComplex(c1*ca.x,c1*ca.y);
        a[i]=cadd_hd(cadd_hd(r1,cmul(c2,cconj_hd(b[i]))),c[i]);
    }
}

__global__ void iterMultSelfConjKernel(cuDoubleComplex *a, AddaCudaReal c, size_t n)
{
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) a[i]=make_cuDoubleComplex(c*a[i].x,-c*a[i].y);
}

int launchChecked(const char *name)
{
    return failCuda(cudaGetLastError(),name);
}

#ifdef ADDA_CUDA_SINGLE_BACKEND
static const size_t ADDA_FP64_REDUCTION_CHUNK = static_cast<size_t>(1) << 20; /* 1,048,576 */

__global__ void convertComplexF32ToF64Kernel(const cuFloatComplex *src,
                                             AddaCudaDoubleComplex *dst,
                                             size_t n)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if (i<n) {
        dst[i].x=static_cast<double>(src[i].x);
        dst[i].y=static_cast<double>(src[i].y);
    }
}

__global__ void convertComplexPairF32ToF64Kernel(const cuFloatComplex *src_a,
                                                 const cuFloatComplex *src_b,
                                                 AddaCudaDoubleComplex *dst_a,
                                                 AddaCudaDoubleComplex *dst_b,
                                                 size_t n)
{
    const size_t i=blockIdx.x*static_cast<size_t>(blockDim.x)+threadIdx.x;
    if (i<n) {
        dst_a[i].x=static_cast<double>(src_a[i].x);
        dst_a[i].y=static_cast<double>(src_a[i].y);
        dst_b[i].x=static_cast<double>(src_b[i].x);
        dst_b[i].y=static_cast<double>(src_b[i].y);
    }
}

int convertReductionChunk(const cuDoubleComplex *src,AddaCudaDoubleComplex *dst,
                          size_t count,const char *what)
{
    if (count==0) return 0;
    const unsigned int threads=256;
    const size_t b=(count+threads-1)/threads;
    if (b>static_cast<size_t>(UINT_MAX)) {
        setError("FP64 reduction conversion launch exceeds CUDA grid limit");
        return -1;
    }
    convertComplexF32ToF64Kernel<<<static_cast<unsigned int>(b),threads>>>(
        reinterpret_cast<const cuFloatComplex*>(src),dst,count);
    return launchChecked(what);
}

int convertReductionPairChunk(const cuDoubleComplex *src_a,const cuDoubleComplex *src_b,
                              AddaCudaDoubleComplex *dst_a,AddaCudaDoubleComplex *dst_b,
                              size_t count)
{
    if (count==0) return 0;
    const unsigned int threads=256;
    const size_t blocks=(count+threads-1)/threads;
    if (blocks>static_cast<size_t>(UINT_MAX)) {
        setError("FP64 pair-conversion launch exceeds CUDA grid limit");
        return -1;
    }
    convertComplexPairF32ToF64Kernel<<<static_cast<unsigned int>(blocks),threads>>>(
        reinterpret_cast<const cuFloatComplex*>(src_a),
        reinterpret_cast<const cuFloatComplex*>(src_b),
        dst_a,dst_b,count);
    return launchChecked("float32->float64 reduction pair conversion");
}

int mixedDotF32(const cuDoubleComplex *a,const cuDoubleComplex *b,size_t n,
                bool conjugate_first,double *out_re,double *out_im,const char *what)
{
    double total_re=0.0,total_im=0.0;
    for (size_t offset=0; offset<n; offset+=g.reduceCapacity) {
        const size_t count=(n-offset<g.reduceCapacity) ? n-offset : g.reduceCapacity;
        if (convertReductionPairChunk(a+offset,b+offset,g.d_reduce_a,g.d_reduce_b,count)) return -1;

        AddaCudaDoubleComplex partial{};
        const int icount=static_cast<int>(count); /* reduceCapacity <= INT_MAX */
        const cublasStatus_t st=conjugate_first
            ? addaCublasZdotc(g.cublas,icount,g.d_reduce_a,1,g.d_reduce_b,1,&partial)
            : addaCublasZdotu(g.cublas,icount,g.d_reduce_a,1,g.d_reduce_b,1,&partial);
        if (failCublas(st,what)) return -1;
        /* CUBLAS_POINTER_MODE_HOST makes partial available here.  Only one
         * complex<double> per chunk crosses to the CPU. */
        total_re+=partial.x;
        total_im+=partial.y;
    }
    *out_re=total_re;
    *out_im=total_im;
    return 0;
}

int mixedNorm2F32(const cuDoubleComplex *a,size_t n,double *norm2,const char *what)
{
    double total=0.0;
    for (size_t offset=0; offset<n; offset+=g.reduceCapacity) {
        const size_t count=(n-offset<g.reduceCapacity) ? n-offset : g.reduceCapacity;
        if (convertReductionChunk(a+offset,g.d_reduce_a,count,
                                  "float32->float64 norm conversion")) return -1;
        double partial_norm=0.0;
        if (failCublas(addaCublasDznrm2(g.cublas,static_cast<int>(count),
                                        g.d_reduce_a,1,&partial_norm),what)) return -1;
        total+=partial_norm*partial_norm;
    }
    *norm2=total;
    return 0;
}

int mixedSelfDotuNorm2F32(const cuDoubleComplex *a,size_t n,
                          double *out_re,double *out_im,double *norm2)
{
    double total_re=0.0,total_im=0.0,total_norm2=0.0;
    for (size_t offset=0; offset<n; offset+=g.reduceCapacity) {
        const size_t count=(n-offset<g.reduceCapacity) ? n-offset : g.reduceCapacity;
        if (convertReductionChunk(a+offset,g.d_reduce_a,count,
                                  "float32->float64 self reduction conversion")) return -1;

        AddaCudaDoubleComplex partial_dot{};
        double partial_norm=0.0;
        const int icount=static_cast<int>(count);
        if (failCublas(addaCublasZdotu(g.cublas,icount,g.d_reduce_a,1,
                                       g.d_reduce_a,1,&partial_dot),
                       "cublasZdotu(FP64 mixed self)") ||
            failCublas(addaCublasDznrm2(g.cublas,icount,g.d_reduce_a,1,&partial_norm),
                       "cublasDznrm2(FP64 mixed self)")) return -1;
        total_re+=partial_dot.x;
        total_im+=partial_dot.y;
        total_norm2+=partial_norm*partial_norm;
    }
    *out_re=total_re;
    *out_im=total_im;
    *norm2=total_norm2;
    return 0;
}
#endif

int backendNorm2(const cuDoubleComplex *a,size_t n,double *norm2,const char *what)
{
#ifdef ADDA_CUDA_SINGLE_BACKEND
    return mixedNorm2F32(a,n,norm2,what);
#else
    if (n>static_cast<size_t>(INT_MAX)) {
        setError("cuBLAS FP64 norm requires vector length <= INT_MAX");
        return -1;
    }
    double norm=0.0;
    if (failCublas(cublasDznrm2(g.cublas,static_cast<int>(n),a,1,&norm),what)) return -1;
    *norm2=norm*norm;
    return 0;
#endif
}

int backendDotu(const cuDoubleComplex *a,const cuDoubleComplex *b,size_t n,
                double *out_re,double *out_im,const char *what)
{
#ifdef ADDA_CUDA_SINGLE_BACKEND
    return mixedDotF32(a,b,n,false,out_re,out_im,what);
#else
    if (n>static_cast<size_t>(INT_MAX)) {
        setError("cuBLAS FP64 dotu requires vector length <= INT_MAX");
        return -1;
    }
    cuDoubleComplex out{};
    if (failCublas(cublasZdotu(g.cublas,static_cast<int>(n),a,1,b,1,&out),what)) return -1;
    *out_re=out.x;
    *out_im=out.y;
    return 0;
#endif
}

int backendDotc(const cuDoubleComplex *a,const cuDoubleComplex *b,size_t n,
                double *out_re,double *out_im,const char *what)
{
#ifdef ADDA_CUDA_SINGLE_BACKEND
    return mixedDotF32(a,b,n,true,out_re,out_im,what);
#else
    if (n>static_cast<size_t>(INT_MAX)) {
        setError("cuBLAS FP64 dotc requires vector length <= INT_MAX");
        return -1;
    }
    cuDoubleComplex out{};
    if (failCublas(cublasZdotc(g.cublas,static_cast<int>(n),a,1,b,1,&out),what)) return -1;
    *out_re=out.x;
    *out_im=out.y;
    return 0;
#endif
}

int backendSelfDotuNorm2(const cuDoubleComplex *a,size_t n,
                         double *out_re,double *out_im,double *norm2)
{
#ifdef ADDA_CUDA_SINGLE_BACKEND
    return mixedSelfDotuNorm2F32(a,n,out_re,out_im,norm2);
#else
    if (backendDotu(a,a,n,out_re,out_im,"cublasZdotu(iterative self)")) return -1;
    return backendNorm2(a,n,norm2,"cublasDznrm2(iterative self)");
#endif
}


int createPlans()
{
    const int gx=toInt(g.cfg.gridX,"gridX"); if (gx<0) return -1;
    const int gy=toInt(g.cfg.gridY,"gridY"); if (gy<0) return -1;
    const int gz=toInt(g.cfg.gridZ,"gridZ"); if (gz<0) return -1;
    if (g.slice_fft) {
        size_t zBatchSize=0;
        if (!checkedMul(static_cast<size_t>(3),g.boxXY,zBatchSize)) {
            setError("overflow while calculating 3*boxX*boxY CUDA slice Z batch");
            return -1;
        }
        const int zBatch=toInt(zBatchSize,"3*boxX*boxY"); if (zBatch<0) return -1;
        const int planeN=toInt(g.planeN,"gridX*gridY"); if (planeN<0) return -1;
        size_t workZ=0,workXY=0;
        int dimZ[1]={gz},embedZ[1]={gz};
        if (failCufft(cufftCreate(&g.planZ),"cufftCreate(slice Z)") ||
            failCufft(cufftSetAutoAllocation(g.planZ,0),"cufftSetAutoAllocation(slice Z)") ||
            /* In-place [z][c][y][x]: 3*boxXY 1-D Z transforms, one cuFFT call. */
            failCufft(cufftMakePlanMany(g.planZ,1,dimZ,embedZ,zBatch,1,embedZ,zBatch,1,
                                        CUFFT_Z2Z,zBatch,&workZ),"cufftMakePlanMany(slice Z batched components)")) return -1;
        int dims2[2]={gy,gx};
        if (failCufft(cufftCreate(&g.planXY),"cufftCreate(slice XY)") ||
            failCufft(cufftSetAutoAllocation(g.planXY,0),"cufftSetAutoAllocation(slice XY)") ||
            failCufft(cufftMakePlanMany(g.planXY,2,dims2,nullptr,1,planeN,nullptr,1,planeN,
                                        CUFFT_Z2Z,3*ADDA_CUDA_SLICE_BATCH,&workXY),
                      "cufftMakePlanMany(slice XY batch)")) return -1;
        g.fftWorkSize=(workZ>workXY)?workZ:workXY;
        return 0;
    }
    const int gridN=toInt(g.gridN,"gridX*gridY*gridZ"); if (gridN<0) return -1;
    int dims3[3]={gz,gy,gx};
    if (failCufft(cufftPlanMany(&g.plan3d,3,dims3,nullptr,1,gridN,nullptr,1,gridN,CUFFT_Z2Z,3),
                  "cufftPlanMany(3D)")) return -1;
    if (g.cfg.surface) {
        const size_t xySizeSt=g.cfg.gridX*g.cfg.gridY;
        const int xySize=toInt(xySizeSt,"gridX*gridY"); if (xySize<0) return -1;
        size_t xyBatchSt;
        if (!checkedMul(3,g.cfg.gridZ,xyBatchSt)) { setError("overflow while creating surface XY cuFFT batch"); return -1; }
        const int xyBatch=toInt(xyBatchSt,"3*gridZ"); if (xyBatch<0) return -1;
        int dims2[2]={gy,gx};
        if (failCufft(cufftPlanMany(&g.planXY,2,dims2,nullptr,1,xySize,nullptr,1,xySize,CUFFT_Z2Z,xyBatch),
                      "cufftPlanMany(surface XY)")) return -1;
        const int zBatch=toInt(xySizeSt,"gridX*gridY"); if (zBatch<0) return -1;
        int dimZ[1]={gz},embedZ[1]={gz};
        if (failCufft(cufftPlanMany(&g.planZ,1,dimZ,embedZ,xySize,1,embedZ,xySize,1,CUFFT_Z2Z,zBatch),
                      "cufftPlanMany(surface Z)")) return -1;
    }
    return 0;
}

int executeMixedSurfaceForward()
{
    const size_t bytes = g.gridComplexCount * sizeof(cuDoubleComplex);
    if (failCuda(cudaMemcpy(g.d_gridR,g.d_grid,bytes,cudaMemcpyDeviceToDevice),
                 "copy grid for surface transform")) return -1;

    if (failCufft(cufftExecZ2Z(g.planXY,
                               reinterpret_cast<cufftDoubleComplex*>(g.d_gridR),
                               reinterpret_cast<cufftDoubleComplex*>(g.d_gridR),
                               CUFFT_FORWARD),
                  "cufftExecZ2Z(surface XY forward)")) return -1;

    for (int c=0; c<3; ++c) {
        cufftDoubleComplex *ptr = reinterpret_cast<cufftDoubleComplex*>(g.d_gridR + static_cast<size_t>(c)*g.gridN);
        if (failCufft(cufftExecZ2Z(g.planZ,ptr,ptr,CUFFT_INVERSE),
                      "cufftExecZ2Z(surface Z inverse)")) return -1;
    }
    return 0;
}

/* Far-field amplitudes: each first-pass CTA reduces one dipole group for one
 * direction; the second pass reduces the groups and applies the transverse
 * projector, origin phase and optional IGT_SO correction. Both phases remain
 * entirely on the GPU. */
__device__ inline void farfieldSinCos(AddaCudaReal angle, AddaCudaReal *s, AddaCudaReal *c)
{
#ifdef ADDA_CUDA_SINGLE_BACKEND
    sincosf(angle,s,c);
#else
    sincos(angle,s,c);
#endif
}

__device__ inline void farfieldBlockReduce(cuDoubleComplex *sx,cuDoubleComplex *sy,
                                            cuDoubleComplex *sz)
{
    for (unsigned int offset=blockDim.x/2;offset>0;offset>>=1) {
        __syncthreads();
        if (threadIdx.x<offset) {
            const unsigned int peer=threadIdx.x+offset;
            sx[threadIdx.x]=cadd_hd(sx[threadIdx.x],sx[peer]);
            sy[threadIdx.x]=cadd_hd(sy[threadIdx.x],sy[peer]);
            sz[threadIdx.x]=cadd_hd(sz[threadIdx.x],sz[peer]);
        }
    }
    __syncthreads();
}

__global__ void farfieldPartialsKernel(const cuDoubleComplex *pvec,
                                       const unsigned short *position,size_t ndip,
                                       const double *directions_xyz,
                                       AddaCudaReal kdX,AddaCudaReal kdY,AddaCudaReal kdZ,
                                       cuDoubleComplex *partials)
{
    __shared__ cuDoubleComplex sx[256],sy[256],sz[256];
    const unsigned int angle=blockIdx.y, group=blockIdx.x, tid=threadIdx.x;
    const AddaCudaReal nx=static_cast<AddaCudaReal>(directions_xyz[3u*angle]);
    const AddaCudaReal ny=static_cast<AddaCudaReal>(directions_xyz[3u*angle+1u]);
    const AddaCudaReal nz=static_cast<AddaCudaReal>(directions_xyz[3u*angle+2u]);
    const AddaCudaReal kx=kdX*nx,ky=kdY*ny,kz=kdZ*nz;
    cuDoubleComplex x=make_cuDoubleComplex(0,0),y=x,z=x;
    const size_t stride=static_cast<size_t>(gridDim.x)*blockDim.x;
    for (size_t j=static_cast<size_t>(group)*blockDim.x+tid;j<ndip;j+=stride) {
        const size_t p=3*j;
        const AddaCudaReal phase=-(kx*position[p]+ky*position[p+1]+kz*position[p+2]);
        AddaCudaReal sn,cs;
        farfieldSinCos(phase,&sn,&cs);
        const cuDoubleComplex e=make_cuDoubleComplex(cs,sn);
        x=cadd_hd(x,cmul(pvec[p],e));
        y=cadd_hd(y,cmul(pvec[p+1],e));
        z=cadd_hd(z,cmul(pvec[p+2],e));
    }
    sx[tid]=x; sy[tid]=y; sz[tid]=z;
    farfieldBlockReduce(sx,sy,sz);
    if (tid==0) {
        const size_t dst=3*(static_cast<size_t>(angle)*gridDim.x+group);
        partials[dst]=sx[0]; partials[dst+1]=sy[0]; partials[dst+2]=sz[0];
    }
}

__global__ void farfieldFinishKernel(const cuDoubleComplex *partials,
                                     unsigned int groups,const double *directions_xyz,
                                     AddaCudaReal kdX,AddaCudaReal kdY,AddaCudaReal kdZ,
                                     AddaCudaReal originX,AddaCudaReal originY,
                                     AddaCudaReal originZ,AddaCudaReal wave_num,
                                     int igt_so,cuDoubleComplex *out)
{
    __shared__ cuDoubleComplex sx[256],sy[256],sz[256];
    const unsigned int angle=blockIdx.x,tid=threadIdx.x;
    cuDoubleComplex x=make_cuDoubleComplex(0,0),y=x,z=x;
    for (unsigned int group=tid;group<groups;group+=blockDim.x) {
        const size_t p=3*(static_cast<size_t>(angle)*groups+group);
        x=cadd_hd(x,partials[p]); y=cadd_hd(y,partials[p+1]); z=cadd_hd(z,partials[p+2]);
    }
    sx[tid]=x;sy[tid]=y;sz[tid]=z;
    farfieldBlockReduce(sx,sy,sz);
    if (tid==0) {
        const AddaCudaReal nx=static_cast<AddaCudaReal>(directions_xyz[3u*angle]);
        const AddaCudaReal ny=static_cast<AddaCudaReal>(directions_xyz[3u*angle+1u]);
        const AddaCudaReal nz=static_cast<AddaCudaReal>(directions_xyz[3u*angle+2u]);
        const cuDoubleComplex dot=cadd_hd(cadd_hd(cscale_hd(sx[0],nx),
                                                 cscale_hd(sy[0],ny)),cscale_hd(sz[0],nz));
        const AddaCudaReal phase=-wave_num*(originX*nx+originY*ny+originZ*nz);
        AddaCudaReal sn,cs;
        farfieldSinCos(phase,&sn,&cs);
        AddaCudaReal scale=wave_num*wave_num*wave_num;
        if (igt_so) {
            const AddaCudaReal xcorr=kdX*nx,ycorr=kdY*ny,zcorr=kdZ*nz;
            scale*=static_cast<AddaCudaReal>(1)-
                (xcorr*xcorr+ycorr*ycorr+zcorr*zcorr)/static_cast<AddaCudaReal>(24);
        }
        const cuDoubleComplex factor=make_cuDoubleComplex(scale*sn,-scale*cs);
        const size_t dst=3u*angle;
        out[dst]=cmul(factor,csub_hd(sx[0],cscale_hd(dot,nx)));
        out[dst+1]=cmul(factor,csub_hd(sy[0],cscale_hd(dot,ny)));
        out[dst+2]=cmul(factor,csub_hd(sz[0],cscale_hd(dot,nz)));
    }
}
__global__ void crossSectionPartialKernel(const cuDoubleComplex *pvec,
                                          const cuDoubleComplex *einc,
                                          const unsigned char *material,
                                          const double *coeffs,size_t ndip,
                                          int nmat,int mode,double *partials)
{
    __shared__ double s[256];
    const unsigned int tid=threadIdx.x;
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+tid;
    double value=0.0;
    if(i<ndip) {
        const size_t p=3*i;
        const int mat=(mode==0)?static_cast<int>(material[i]):0;
        if(mode!=0 || mat<nmat) {
            for(int c=0;c<3;c++) {
                const cuDoubleComplex a=pvec[p+c];
                const double ar=static_cast<double>(a.x),ai=static_cast<double>(a.y);
                if(mode==0) value+=coeffs[3*mat+c]*(ar*ar+ai*ai);
                else {
                    const cuDoubleComplex b=einc[p+c];
                    const double br=static_cast<double>(b.x),bi=static_cast<double>(b.y);
                    value+=(mode==1 ? ai*br-ar*bi : ai*br+ar*bi);
                }
            }
        }
    }
    s[tid]=value;
    __syncthreads();
    for(unsigned int offset=blockDim.x/2;offset;offset>>=1) {
        if(tid<offset)s[tid]+=s[tid+offset];
        __syncthreads();
    }
    if(tid==0)partials[blockIdx.x]=s[0];
}
__global__ void crossSectionFinishKernel(const double *partials,
                                         size_t blocks,double *result)
{
    __shared__ double s[256];
    const unsigned int tid=threadIdx.x;
    double val=0.0;
    for(size_t i=tid;i<blocks;i+=blockDim.x)val+=partials[i];
    s[tid]=val;
    __syncthreads();
    for(unsigned int offset=blockDim.x/2;offset;offset>>=1) {
        if(tid<offset)s[tid]+=s[tid+offset];
        __syncthreads();
    }
    if(tid==0)result[0]=s[0];
}

/* Exact static nonlocal Green dyadic from InterTerm_nloc_both in interaction.c.
 * The Gaussian width Rp is a physical length; all intermediate calculations
 * remain in FP64 for both single- and double-precision ADDA backends.
 * No use is made of the point-dipole approximation for this formulation. */
__device__ inline double nlocGammaScaled(const double s,const double x,
                                         const double expMx)
{
    double ap=s;
    double del=1.0/s,sum=del;
    for (int iter=0;iter<128;iter++) {
        ap+=1.0;
        del*=x/ap;
        sum+=del;
        if (fabs(del)<=fabs(sum)*2.22044604925031308085e-16)break;
    }
    return sum*expMx;
}

__device__ inline double nlocAvgGaussianCube(double x,const double d,
                                              const double rp)
{
    x=fabs(x);
    const double root2=1.41421356237309504880;
    const double y=x/(root2*rp);
    const double z=d/(2.0*root2*rp);
    return (x<1.0 ? erf(y+z)-erf(y-z) : erfc(y-z)-erfc(y+z))/d;
}

__global__ void greenNlocSpatialKernel(cuDoubleComplex *spatial,
                                       size_t nx,size_t ny,size_t nz,
                                       size_t boxX,size_t boxY,size_t boxZ,
                                       double dsX,double dsY,double dsZ,
                                       double d,double rp,int averaged)
{
    const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t n=nx*(ny/2)*(nz/2);
    if(index>=n)return;
    const size_t x=index%nx,y=(index/nx)%(ny/2),z=index/(nx*(ny/2));
    const size_t base=6*index;
    if((x>=boxX && x<=nx-boxX) || y>=boxY || z>=boxZ ||
       (x==0 && y==0 && z==0)) {
        for(int c=0;c<6;c++)spatial[base+c]=make_cuDoubleComplex(0,0);
        return;
    }
    const double i=(x<boxX)?static_cast<double>(x):
                    (static_cast<double>(x)-static_cast<double>(nx));
    const double rx=i*dsX,ry=static_cast<double>(y)*dsY,
                 rz=static_cast<double>(z)*dsZ;
    const double rr=sqrt(rx*rx+ry*ry+rz*rz);
    const double invr=1.0/rr,invr3=invr*invr*invr;
    const double ux=rx*invr,uy=ry*invr,uz=rz*invr;
    const double q[6]={ux*ux,ux*uy,ux*uz,uy*uy,uy*uz,uz*uz};
    double t1,t2;
    if(rp==0.0) {
        t1=invr3;
        t2=0.0;
        if(averaged){
            const double rn=rr/d;
            if(rn<=0.86602540378443864676) {
                double weight=1.0;
                const double u[3]={ux,uy,uz};
                for(int c=0;c<3;c++){
                    const double v=rn*fabs(u[c]);
                    if(v>0.5){weight=0;break;}
                    if(v==0.5)weight*=0.5;
                }
                t2=4.18879020478639098462*weight;
            }
        }
    }
    else {
        const double invRp3=1.0/(rp*rp*rp);
        const double sx=0.70710678118654752440*rr/rp;
        const double xx=sx*sx;
        const double expMx=exp(-xx);
        if(xx>1.0){
            const double lowerGamma=1.32934038817913702047*erf(sx)-
                                    sx*(1.5+xx)*expMx;
            t1=0.75225277806367504926*lowerGamma*invr3;
        }
        else{
            t1=0.26596152026762178529*xx*
                nlocGammaScaled(2.5,xx,expMx)*invRp3;
        }
        if(averaged){
            t2=0.52359877559829887308*
               nlocAvgGaussianCube(rx,d,rp)*
               nlocAvgGaussianCube(ry,d,rp)*
               nlocAvgGaussianCube(rz,d,rp);
        }
        else{
            t2=expMx*invRp3*0.26596152026762178529;
        }
    }
    for(int c=0;c<6;c++){
        const double v=3.0*t1*q[c]-
                       ((c==0 || c==3 || c==5)?(t1+t2):0.0);
        spatial[base+c]=make_cuDoubleComplex(static_cast<AddaCudaReal>(v),0);
    }
}

__global__ void greenPointSpatialKernel(cuDoubleComplex *spatial,
                                        size_t nx,size_t ny,size_t nz,
                                        size_t boxX,size_t boxY,size_t boxZ,
                                        double dsX,double dsY,double dsZ,
                                        double wave_num)
{
    const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t n=nx*(ny/2)*(nz/2);
    if(index>=n)return;
    const size_t x=index%nx,y=(index/nx)%(ny/2),z=index/(nx*(ny/2));
    const size_t base=6*index;
    if((x>=boxX && x<=nx-boxX) || y>=boxY || z>=boxZ ||
       (x==0 && y==0 && z==0)) {
        for(int c=0;c<6;c++)spatial[base+c]=make_cuDoubleComplex(0,0);
        return;
    }
    const double i=(x<boxX)?static_cast<double>(x):
                    (static_cast<double>(x)-static_cast<double>(nx));
    const double rx=i*dsX,ry=static_cast<double>(y)*dsY,
                 rz=static_cast<double>(z)*dsZ;
    const double rr=sqrt(rx*rx+ry*ry+rz*rz);
    const double invr=1.0/rr,invr3=invr*invr*invr;
    const double ux=rx*invr,uy=ry*invr,uz=rz*invr;
    const double q[6]={ux*ux,ux*uy,ux*uz,uy*uy,uy*uz,uz*uz};
    const double kr=wave_num*rr,kr2=kr*kr;
    const double t1=3.0-kr2,t2=-3.0*kr,t3=kr2-1.0;
    const double er=cos(kr)*invr3,ei=sin(kr)*invr3;
    for(int c=0;c<6;c++){
        const bool diag=(c==0 || c==3 || c==5);
        const double re=t1*q[c]+(diag?t3:0.0);
        const double im=t2*q[c]+(diag?kr:0.0);
        spatial[base+c]=make_cuDoubleComplex(
            static_cast<AddaCudaReal>(re*er-im*ei),
            static_cast<AddaCudaReal>(re*ei+im*er));
    }
}

__global__ void greenExpandKernel(const cuDoubleComplex *spatial,
                                  cuDoubleComplex *grid,size_t nx,size_t ny,
                                  size_t nz,int component)
{
    const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t nxy=nx*ny,n=nxy*nz;
    if(index>=n)return;
    const size_t x=index%nx,y=(index/nx)%ny,z=index/nxy;
    const bool negativeY=(y>ny/2),negativeZ=(z>nz/2);
    const size_t yy=negativeY?ny-y:y,zz=negativeZ?nz-z:z;
    if(yy>=ny/2 || zz>=nz/2) {
        grid[index]=make_cuDoubleComplex(0,0);
        return;
    }
    cuDoubleComplex value=spatial[6*((zz*(ny/2)+yy)*nx+x)+component];
    if((negativeY && (component==1 || component==4)) ^
       (negativeZ && (component==2 || component==4))) {
        value.x=-value.x;
        value.y=-value.y;
    }
    grid[index]=value;
}
__global__ void greenExtractKernel(const cuDoubleComplex *grid,
                                   cuDoubleComplex *spectral,
                                   size_t nx,size_t ny,size_t nz,int component)
{
    const size_t index=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t nyout=ny/2+1,nzout=nz/2+1,outputCount=nx*nyout*nzout;
    if(index>=outputCount)return;
    const size_t y=index%nyout,z=(index/nyout)%nzout,x=index/(nyout*nzout);
    const cuDoubleComplex value=grid[(z*ny+y)*nx+x];
    const AddaCudaReal factor=static_cast<AddaCudaReal>(-1.0/
                                                        static_cast<double>(nx*ny*nz));
    spectral[6*index+component]=make_cuDoubleComplex(factor*value.x,factor*value.y);
}
__global__ void incidentPlaneKernel(const double *xyz,size_t ndip,
                                    double cx,double cy,double cz,
                                    double px,double py,double pz,
                                    double ex,double ey,double ez,
                                    double wave_num,cuDoubleComplex *out)
{
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=ndip)return;
    const size_t v=3*i;
    const double phase=wave_num*((xyz[v]-cx)*px+(xyz[v+1]-cy)*py+
                                 (xyz[v+2]-cz)*pz);
    const double cs=cos(phase),sn=sin(phase);
    const double pol[3]={ex,ey,ez};
    for(int c=0;c<3;c++)
        out[v+c]=make_cuDoubleComplex(static_cast<AddaCudaReal>(cs*pol[c]),
                                      static_cast<AddaCudaReal>(sn*pol[c]));
}
/* Exact GenerateB.c:514-578 Gaussian beams, in double precision even for
 * the ADDA_CUDA_SINGLE_BACKEND output. The C99 implementation uses a double
 * complex Q, psi0, t1, t2, t3 and ctemp; this private GPU type deliberately
 * implements those same elementary operations without float intermediates. */
struct GaussianComplex64 {
    double re,im;
    __device__ GaussianComplex64(double r=0.0,double i=0.0):re(r),im(i){}
};
__device__ inline GaussianComplex64 operator+(GaussianComplex64 a,GaussianComplex64 b)
{ return GaussianComplex64(a.re+b.re,a.im+b.im); }
__device__ inline GaussianComplex64 operator-(GaussianComplex64 a,GaussianComplex64 b)
{ return GaussianComplex64(a.re-b.re,a.im-b.im); }
__device__ inline GaussianComplex64 operator-(GaussianComplex64 a)
{ return GaussianComplex64(-a.re,-a.im); }
__device__ inline GaussianComplex64 operator*(GaussianComplex64 a,GaussianComplex64 b)
{ return GaussianComplex64(a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re); }
__device__ inline GaussianComplex64 operator/(GaussianComplex64 a,GaussianComplex64 b)
{
    const double d=b.re*b.re+b.im*b.im;
    return GaussianComplex64((a.re*b.re+a.im*b.im)/d,(a.im*b.re-a.re*b.im)/d);
}
__device__ inline GaussianComplex64 gaussianComplexExp(GaussianComplex64 a)
{
    const double amplitude=exp(a.re);
    return GaussianComplex64(amplitude*cos(a.im),amplitude*sin(a.im));
}

__global__ void incidentGaussianKernel(const double *coords_xyz,size_t ndip,
                                       const double *p,int model,cuDoubleComplex *out)
{
    const size_t i=static_cast<size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=ndip)return;
    const size_t j=3*i;
    const double r0=coords_xyz[j]-p[0];
    const double r1=coords_xyz[j+1]-p[1];
    const double r2=coords_xyz[j+2]-p[2];
    const double x=(r0*p[6]+r1*p[7]+r2*p[8])*p[13];
    const double y=(r0*p[9]+r1*p[10]+r2*p[11])*p[13];
    const double z=(r0*p[3]+r1*p[4]+r2*p[5])*p[14];
    const double ro2=x*x+y*y;
    const GaussianComplex64 I(0.0,1.0);
    const GaussianComplex64 Q=GaussianComplex64(1.0)/(2*z-I);
    const GaussianComplex64 psi0=(-I)*Q*gaussianComplexExp(I*Q*ro2);
    const GaussianComplex64 ctemp=gaussianComplexExp(I*(p[12]*z/p[14]))*psi0;

    GaussianComplex64 t1(1.0),t2(0.0),t3(0.0);
    if(model!=1) {
        const double s=p[15],s2=s*s;
        const double x2_s=(ro2==0.0)?0.0:(x*x/ro2);
        const GaussianComplex64 Q2=Q*Q;
        const double ro4=ro2*ro2;
        const GaussianComplex64 t4=s2*ro2*Q2;
        const GaussianComplex64 t5=I*ro2*Q;
        const GaussianComplex64 t6=ro4*Q2;
        const GaussianComplex64 t7=x*s*Q;
        if(model==3) {
            t1=1-t4*(4*x2_s+t5);
            t2=0;
            t3=2*t7*(-1+I*Q*s2*(-4*t5+t6-2));
        }
        else { /* model==5, checked by the host ABI */
            const double xy_s=(ro2==0.0)?0.0:(x*y/ro2);
            const GaussianComplex64 t8=8+2*t5;
            t1=1+t4*(-1-2*x2_s-t5+t4*(2+3*t5-0.5*t6+x2_s*t8));
            t2=xy_s*t4*(-2+t4*t8);
            t3=t7*(-2+t4*(6+2*t5+t4*(-20-10*t5+t6)));
        }
    }
#pragma unroll
    for(int c=0;c<3;c++){
        const GaussianComplex64 e=ctemp*(p[6+c]*t1+p[9+c]*t2+p[3+c]*t3);
        out[j+c]=make_cuDoubleComplex(static_cast<AddaCudaReal>(e.re),
                                      static_cast<AddaCudaReal>(e.im));
    }
}

/* Frp_mat pairwise formula (crosssec.c), accumulated in FP64 in both ADDA
 * numerical modes. 'double2' deliberately avoids the cuDoubleComplex -> float
 * macro used by the float32 build. No pairwise term is omitted or approximated. */
__device__ __forceinline__ double2 radAddD(double2 a,double2 b)
{
    return make_double2(a.x+b.x,a.y+b.y);
}
__device__ __forceinline__ double2 radMulD(double2 a,double2 b)
{
    return make_double2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);
}
__device__ __forceinline__ double2 radScaleD(double2 a,double b)
{
    return make_double2(a.x*b,a.y*b);
}
__device__ __forceinline__ double2 radLoadD(const cuDoubleComplex *p,size_t index)
{
    return make_double2(static_cast<double>(p[index].x),
                        static_cast<double>(p[index].y));
}

__global__ void radiationForcePairsKernel(const cuDoubleComplex *pvec,
                                          const cuDoubleComplex *einc,
                                          const double *xyz,size_t ndip,
                                          double wave_num,double prop_x,
                                          double prop_y,double prop_z,
                                          double *per_j_six,double *frp_xyz)
{
    __shared__ double sx[256],sy[256],sz[256];
    const size_t j=static_cast<size_t>(blockIdx.x);
    const unsigned int tid=threadIdx.x;
    const size_t jj=3*j;
    const double xj=xyz[jj],yj=xyz[jj+1],zj=xyz[jj+2];
    const double2 pj[3]={radLoadD(pvec,jj),radLoadD(pvec,jj+1),radLoadD(pvec,jj+2)};
    const double2 pc[3]={make_double2(pj[0].x,-pj[0].y),
                         make_double2(pj[1].x,-pj[1].y),
                         make_double2(pj[2].x,-pj[2].y)};
    double sc[3]={0.0,0.0,0.0};
    const double k2=wave_num*wave_num,k3=k2*wave_num;
    for(size_t k=tid;k<ndip;k+=blockDim.x) {
        if(k==j)continue;
        const size_t kk=3*k;
        double n[3]={xj-xyz[kk],yj-xyz[kk+1],zj-xyz[kk+2]};
        const double r2=n[0]*n[0]+n[1]*n[1]+n[2]*n[2];
        const double r=sqrt(r2);
        const double inv_r=1.0/r;
        n[0]*=inv_r; n[1]*=inv_r; n[2]*=inv_r;
        const double kr=wave_num*r;
        const double2 a=make_double2(cos(kr),sin(kr));
        const double2 ab1=radMulD(make_double2(3.0/(r2*r2)-k2/r2,
                                               -3.0*wave_num/(r*r2)),a);
        const double2 ab2=radMulD(make_double2(-k2/r2,k3/r),a);
        const double2 pk[3]={radLoadD(pvec,kk),radLoadD(pvec,kk+1),radLoadD(pvec,kk+2)};
        double2 pn_j=make_double2(0.0,0.0),pn_k=pn_j,inp=pn_j;
#pragma unroll
        for(int c=0;c<3;c++){
            pn_j=radAddD(pn_j,radScaleD(pc[c],n[c]));
            pn_k=radAddD(pn_k,radScaleD(pk[c],n[c]));
            inp=radAddD(inp,radMulD(pk[c],pc[c]));
        }
        const double2 temp=radScaleD(radMulD(pn_j,pn_k),-1.0);
        const double2 c1n=radAddD(radScaleD(temp,5.0),inp);
        const double2 c2n=radAddD(temp,inp);
#pragma unroll
        for(int c=0;c<3;c++){
            const double2 c1=radAddD(radAddD(radScaleD(c1n,n[c]),
                                              radMulD(pn_j,pk[c])),
                                      radMulD(pn_k,pc[c]));
            const double2 c2=radScaleD(c2n,n[c]);
            sc[c]+=0.5*(radMulD(c1,ab1).x+radMulD(c2,ab2).x);
        }
    }
    sx[tid]=sc[0];sy[tid]=sc[1];sz[tid]=sc[2];
    for(unsigned int step=blockDim.x/2;step>0;step>>=1){
        __syncthreads();
        if(tid<step){
            sx[tid]+=sx[tid+step];
            sy[tid]+=sy[tid+step];
            sz[tid]+=sz[tid+step];
        }
    }
    __syncthreads();
    if(tid==0){
        /* cDotProd_Im(Pj,Einc_j) == Im(Pj . conj(Einc_j)). */
        double imag_dot=0.0;
#pragma unroll
        for(int c=0;c<3;c++){
            const double2 ei=radLoadD(einc,jj+c);
            imag_dot+=pj[c].y*ei.x-pj[c].x*ei.y;
        }
        const double force=0.5*wave_num*imag_dot;
        const double fi[3]={force*prop_x,force*prop_y,force*prop_z};
        const double fs[3]={sx[0],sy[0],sz[0]};
#pragma unroll
        for(int c=0;c<3;c++){
            per_j_six[6*j+c]=fi[c];
            per_j_six[6*j+3+c]=fs[c];
            if(frp_xyz!=nullptr)frp_xyz[jj+c]=fi[c]+fs[c];
        }
    }
}

/* One final block sums all j, no atomic additions and fixed FP64 reduction
 * order. Layout matches per_j_six=[Finc xyz,Fsca xyz] per dipole. */
__global__ void radiationForceFinishKernel(const double *per_j_six,size_t ndip,
                                           double *totals_six)
{
    __shared__ double sums[6][256];
    const unsigned int tid=threadIdx.x;
    double local[6]={0.0,0.0,0.0,0.0,0.0,0.0};
    for(size_t j=tid;j<ndip;j+=blockDim.x){
#pragma unroll
        for(int c=0;c<6;c++)local[c]+=per_j_six[6*j+c];
    }
#pragma unroll
    for(int c=0;c<6;c++)sums[c][tid]=local[c];
    for(unsigned int step=blockDim.x/2;step>0;step>>=1){
        __syncthreads();
        if(tid<step){
#pragma unroll
            for(int c=0;c<6;c++)sums[c][tid]+=sums[c][tid+step];
        }
    }
    __syncthreads();
    if(tid==0){
#pragma unroll
        for(int c=0;c<6;c++)totals_six[c]=sums[c][0];
    }
}
} // namespace

static int matvecInitCommon(const AddaCudaMatVecConfig *cfg,
                            const size_t boxX,const size_t boxY,const size_t boxZ,
                            const bool slice_fft,const bool low_mem_green,
                            const void *Dmatrix,
                            const void *Rmatrix,
                            const unsigned char *material,
                            const unsigned short *position)
{
    g_error[0] = '\0';
    if (cfg == nullptr || Dmatrix == nullptr || material == nullptr || position == nullptr) {
        setError("invalid null pointer passed to CUDA MatVec initialization");
        return -1;
    }
    if (cfg->surface && Rmatrix == nullptr) {
        setError("surface CUDA MatVec requires Rmatrix");
        return -1;
    }
    if (cfg->gridX == 0 || cfg->gridY == 0 || cfg->gridZ == 0 || cfg->ndip == 0) {
        setError("CUDA MatVec received a zero grid dimension or zero dipole count");
        return -1;
    }
    if (slice_fft) {
        if (boxX == 0 || boxY == 0 || boxZ == 0 ||
            boxX > cfg->gridX || boxY > cfg->gridY || boxZ > cfg->gridZ) {
            setError("invalid physical box dimensions for CUDA slice MatVec");
            return -1;
        }
        if (cfg->surface) {
            setError("CUDA slice MatVec v1 does not support surface mode; use adda_cuda.exe");
            return -1;
        }
    }
    if (low_mem_green) {
        if (!slice_fft) {
            setError("low-memory Green symmetry requires CUDA slice MatVec");
            return -1;
        }
        if (!cfg->reduced_fft) {
            setError("adda_low_mem requires reduced FFT symmetry; remove -no_reduced_fft");
            return -1;
        }
        if (cfg->DsizeY != cfg->gridY/2 + 1 || cfg->DsizeZ != cfg->gridZ/2 + 1) {
            setError("adda_low_mem received inconsistent reduced Dmatrix dimensions");
            return -1;
        }
        if (cfg->surface) {
            setError("adda_low_mem does not support surface mode; use adda_cuda.exe");
            return -1;
        }
    }
    size_t expectedRows;
    if (!checkedMul(static_cast<size_t>(3),cfg->ndip,expectedRows) || cfg->nrows != expectedRows) {
        setError("CUDA MatVec requires nrows == 3*ndip in sequential mode");
        return -1;
    }

    freeContext();
    g.cfg = *cfg;
    g.slice_fft = slice_fft;
    g.low_mem_green = low_mem_green;
    g.boxX = boxX; g.boxY = boxY; g.boxZ = boxZ;
    g.DsizeX = low_mem_green ? (cfg->gridX/2 + 1) : cfg->gridX;
    if (!checkedMul(cfg->gridY,cfg->gridZ,g.gridYZ) ||
        !checkedMul(cfg->gridX,g.gridYZ,g.gridN) ||
        !checkedMul(static_cast<size_t>(3),g.gridN,g.gridComplexCount)) {
        setError("overflow while calculating CUDA FFT grid size");
        freeContext();
        return -1;
    }
    if (slice_fft) {
        if (!checkedMul(boxX,boxY,g.boxXY) ||
            !checkedMul(g.boxXY,cfg->gridZ,g.sliceN) ||
            !checkedMul(static_cast<size_t>(3),g.sliceN,g.sliceComplexCount) ||
            !checkedMul(cfg->gridX,cfg->gridY,g.planeN) ||
            !checkedMul(static_cast<size_t>(3*ADDA_CUDA_SLICE_BATCH),g.planeN,g.planeComplexCount)) {
            setError("overflow while calculating CUDA slice FFT workspace");
            freeContext();
            return -1;
        }
    }
    size_t dBlocks;
    if (!checkedMul(g.DsizeX,cfg->DsizeZ,dBlocks) ||
        !checkedMul(dBlocks,cfg->DsizeY,dBlocks) ||
        !checkedMul(dBlocks,static_cast<size_t>(6),g.dComplexCount)) {
        setError("overflow while calculating Dmatrix device size");
        freeContext();
        return -1;
    }
    if (cfg->surface) {
        size_t rBlocks;
        if (!checkedMul(cfg->gridX,cfg->gridZ,rBlocks) ||
            !checkedMul(rBlocks,cfg->RsizeY,rBlocks) ||
            !checkedMul(rBlocks,static_cast<size_t>(6),g.rComplexCount)) {
            setError("overflow while calculating Rmatrix device size");
            freeContext();
            return -1;
        }
    }

    const int device = requestedDevice(cfg->device);
    if (device < 0) { freeContext(); return -1; }
    int count = 0;
    if (failCuda(cudaGetDeviceCount(&count),"cudaGetDeviceCount")) { freeContext(); return -1; }
    if (device >= count) {
        setError("requested CUDA device does not exist");
        freeContext();
        return -1;
    }
    if (failCuda(cudaSetDevice(device),"cudaSetDevice")) { freeContext(); return -1; }

    /* CUDA 11.8: cudaSetDevice() selects the device but does not necessarily
     * create the primary context immediately.  Force runtime/context creation
     * before any sizeable ADDA allocation. */
    if (failCuda(cudaFree(nullptr),"CUDA 11.8 context initialization (cudaFree(0))")) {
        freeContext();
        return -1;
    }
    if (failCuda(cudaMemGetInfo(&g.freeAfterContextBytes,&g.deviceTotalBytes),
                 "cudaMemGetInfo(after CUDA context)")) {
        freeContext();
        return -1;
    }

    cudaDeviceProp prop{};
    if (failCuda(cudaGetDeviceProperties(&prop,device),"cudaGetDeviceProperties")) { freeContext(); return -1; }
#ifndef ADDA_CUDA_SINGLE_BACKEND
    if (prop.major == 1 && prop.minor < 3) {
        setError("CUDA device does not support double precision");
        freeContext();
        return -1;
    }
#endif

    if (failCuda(cudaEventCreate(&g.matvec_start),"cudaEventCreate(matvec start)") ||
        failCuda(cudaEventCreate(&g.matvec_stop),"cudaEventCreate(matvec stop)")) {
        freeContext();
        return -1;
    }

    /* Create library contexts/workspaces before the large ADDA allocations so
     * CUDA/cuBLAS/cuFFT reserve what they need first. */
    if (failCublas(cublasCreate(&g.cublas),"cublasCreate")) { freeContext(); return -1; }
    if (failCublas(cublasSetPointerMode(g.cublas,CUBLAS_POINTER_MODE_HOST),
                   "cublasSetPointerMode(HOST)")) { freeContext(); return -1; }
    if (createPlans()) { freeContext(); return -1; }
    {
        size_t total_now=0;
        if (failCuda(cudaMemGetInfo(&g.freeAfterLibrariesBytes,&total_now),
                     "cudaMemGetInfo(after cuBLAS/cuFFT initialization)")) { freeContext(); return -1; }
        if (g.deviceTotalBytes == 0) g.deviceTotalBytes=total_now;
    }

#define CUDA_ALLOC(ptr,count,type,label) \
    do { if (failCuda(cudaMalloc(reinterpret_cast<void**>(&(ptr)),(count)*sizeof(type)),label)) { freeContext(); return -1; } } while (0)

    /* Reserve the single shared cuFFT work area before the large ADDA arrays. */
    if (slice_fft && g.fftWorkSize != 0) {
        if (failCuda(cudaMalloc(&g.d_fftWork,g.fftWorkSize),"cudaMalloc(shared slice cuFFT workspace)")) { freeContext(); return -1; }
        if (failCufft(cufftSetWorkArea(g.planZ,g.d_fftWork),"cufftSetWorkArea(slice Z)") ||
            failCufft(cufftSetWorkArea(g.planXY,g.d_fftWork),"cufftSetWorkArea(slice XY)")) { freeContext(); return -1; }
    }

    CUDA_ALLOC(g.d_D,g.dComplexCount,cuDoubleComplex,"cudaMalloc(Dmatrix)");
    if (cfg->surface) CUDA_ALLOC(g.d_R,g.rComplexCount,cuDoubleComplex,"cudaMalloc(Rmatrix)");
    CUDA_ALLOC(g.d_material,cfg->ndip,unsigned char,"cudaMalloc(material)");
    CUDA_ALLOC(g.d_position,cfg->nrows,unsigned short,"cudaMalloc(position)");
    CUDA_ALLOC(g.d_arg,cfg->nrows,cuDoubleComplex,"cudaMalloc(argvec/iterative xvec)");
    CUDA_ALLOC(g.d_result,cfg->nrows,cuDoubleComplex,"cudaMalloc(resultvec/iterative rvec)");
#ifdef ADDA_CUDA_SINGLE_BACKEND
    g.reduceCapacity=(cfg->nrows<ADDA_FP64_REDUCTION_CHUNK) ? cfg->nrows : ADDA_FP64_REDUCTION_CHUNK;
    if (g.reduceCapacity==0) {
        setError("invalid zero-sized FP64 reduction scratch");
        freeContext();
        return -1;
    }
    CUDA_ALLOC(g.d_reduce_a,g.reduceCapacity,AddaCudaDoubleComplex,
               "cudaMalloc(FP64 reduction scratch A)");
    CUDA_ALLOC(g.d_reduce_b,g.reduceCapacity,AddaCudaDoubleComplex,
               "cudaMalloc(FP64 reduction scratch B)");
#endif
    if (slice_fft) {
        CUDA_ALLOC(g.d_slice,g.sliceComplexCount,cuDoubleComplex,"cudaMalloc(slice Z workspace)");
        CUDA_ALLOC(g.d_plane,g.planeComplexCount,cuDoubleComplex,"cudaMalloc(slice XY plane workspace)");
    } else {
        CUDA_ALLOC(g.d_grid,g.gridComplexCount,cuDoubleComplex,"cudaMalloc(full FFT grid)");
        if (cfg->surface) CUDA_ALLOC(g.d_gridR,g.gridComplexCount,cuDoubleComplex,"cudaMalloc(surface FFT grid)");
    }
#undef CUDA_ALLOC
    updateExplicitPeak();

    if (failCuda(cudaMemcpy(g.d_D,Dmatrix,g.dComplexCount*sizeof(cuDoubleComplex),cudaMemcpyHostToDevice),
                 "upload Dmatrix") ||
        failCuda(cudaMemcpy(g.d_material,material,cfg->ndip*sizeof(unsigned char),cudaMemcpyHostToDevice),
                 "upload material") ||
        failCuda(cudaMemcpy(g.d_position,position,cfg->nrows*sizeof(unsigned short),cudaMemcpyHostToDevice),
                 "upload position")) {
        freeContext(); return -1;
    }
    if (cfg->surface && failCuda(cudaMemcpy(g.d_R,Rmatrix,g.rComplexCount*sizeof(cuDoubleComplex),cudaMemcpyHostToDevice),
                                 "upload Rmatrix")) {
        freeContext(); return -1;
    }

    g.initialized = true;
    return 0;
}

extern "C" int adda_cuda_backend_real_bytes(void)
{
    return static_cast<int>(sizeof(AddaCudaReal));
}

extern "C" int adda_cuda_matvec_init(const AddaCudaMatVecConfig *cfg,
                                      const void *Dmatrix,
                                      const void *Rmatrix,
                                      const unsigned char *material,
                                      const unsigned short *position)
{
    return matvecInitCommon(cfg,0,0,0,false,false,Dmatrix,Rmatrix,material,position);
}

extern "C" int adda_cuda_matvec_init_slice(const AddaCudaMatVecConfig *cfg,
                                            size_t boxX,size_t boxY,size_t boxZ,
                                            const void *Dmatrix,
                                            const void *Rmatrix,
                                            const unsigned char *material,
                                            const unsigned short *position)
{
    return matvecInitCommon(cfg,boxX,boxY,boxZ,true,false,Dmatrix,Rmatrix,material,position);
}

extern "C" int adda_cuda_matvec_init_low_mem(const AddaCudaMatVecConfig *cfg,
                                              size_t boxX,size_t boxY,size_t boxZ,
                                              const void *Dmatrix,
                                              const void *Rmatrix,
                                              const unsigned char *material,
                                              const unsigned short *position)
{
    /* Dmatrix host layout is [x][z][y][6]. The first gridX/2+1 x-planes
     * are contiguous, therefore matvecInitCommon can upload the compact first
     * octant directly without a host repack buffer. */
    return matvecInitCommon(cfg,boxX,boxY,boxZ,true,true,Dmatrix,Rmatrix,material,position);
}

extern "C" int adda_cuda_memory_info(AddaCudaMemoryInfo *info)
{
    g_error[0]='\0';
    if (info == nullptr) { setError("null CUDA memory info pointer"); return -1; }
    if (!g.initialized) { setError("CUDA backend is not initialized"); return -1; }
    size_t free_now=0,total_now=0;
    if (failCuda(cudaMemGetInfo(&free_now,&total_now),"cudaMemGetInfo(current)")) return -1;
    const size_t current=explicitAllocationBytes();
    if (current == SIZE_MAX) { setError("overflow while calculating CUDA allocation size"); return -1; }
    if (current > g.explicitPeakBytes) g.explicitPeakBytes=current;
    info->device_total_bytes = g.deviceTotalBytes ? g.deviceTotalBytes : total_now;
    info->free_after_context_bytes = g.freeAfterContextBytes;
    info->free_after_libraries_bytes = g.freeAfterLibrariesBytes;
    info->current_free_bytes = free_now;

    /* Per-category exact accounting.  These values describe only live
     * allocations explicitly owned by ADDA; internal cuFFT/cuBLAS/runtime
     * allocations are reflected by cudaMemGetInfo deltas below the C ABI. */
    info->green_tensor_bytes = g.d_D ? g.dComplexCount*sizeof(cuDoubleComplex) : 0;
    info->surface_tensor_bytes = g.d_R ? g.rComplexCount*sizeof(cuDoubleComplex) : 0;
    info->fft_grid_bytes = g.d_grid ? g.gridComplexCount*sizeof(cuDoubleComplex) : 0;
    info->surface_fft_grid_bytes = g.d_gridR ? g.gridComplexCount*sizeof(cuDoubleComplex) : 0;
    info->slice_z_bytes = g.d_slice ? g.sliceComplexCount*sizeof(cuDoubleComplex) : 0;
    info->slice_xy_bytes = g.d_plane ? g.planeComplexCount*sizeof(cuDoubleComplex) : 0;
    info->fft_workspace_bytes = g.d_fftWork ? g.fftWorkSize : 0;
    info->reduction_scratch_bytes = 0;
#ifdef ADDA_CUDA_SINGLE_BACKEND
    if (g.d_reduce_a) info->reduction_scratch_bytes += g.reduceCapacity*sizeof(AddaCudaDoubleComplex);
    if (g.d_reduce_b) info->reduction_scratch_bytes += g.reduceCapacity*sizeof(AddaCudaDoubleComplex);
#endif
    info->matvec_vector_bytes = 0;
    if (g.d_arg) info->matvec_vector_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    if (g.d_result) info->matvec_vector_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    info->iterative_vector_bytes = 0;
    if (g.d_iter_extra) {
        size_t vectors=0;
        if (!checkedMul(g.iter_extra_capacity,g.cfg.nrows,vectors) ||
            !checkedMul(vectors,sizeof(cuDoubleComplex),info->iterative_vector_bytes)) {
            setError("overflow while calculating iterative CUDA vector memory");
            return -1;
        }
    }
    info->lanier_workspace_bytes = 0;
    if (g.d_lanier_tmp) info->lanier_workspace_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    if (g.d_lanier_grid) info->lanier_workspace_bytes += g.lanierGridComplexCount*sizeof(cuDoubleComplex);
    if (g.d_lanier_coeff) info->lanier_workspace_bytes += g.lanierCoeffComplexCount*sizeof(cuDoubleComplex);
    if (g.d_nested_tmp1) info->lanier_workspace_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    if (g.d_nested_tmp2) info->lanier_workspace_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    if (g.d_schur_corr) info->lanier_workspace_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    if (g.d_schur_input) info->lanier_workspace_bytes += g.cfg.nrows*sizeof(cuDoubleComplex);
    if (g.d_nested_grid_shared) info->lanier_workspace_bytes += g.nestedGridCapacity*sizeof(cuDoubleComplex);
    if (g.d_nested_fft_work) info->lanier_workspace_bytes += g.nestedFftWorkCapacity;
    for(int ns=0;ns<LANIER_NESTED_MAX_SLOTS;ns++) {
        if(g.nested[ns].coeff) info->lanier_workspace_bytes += g.nested[ns].coeffComplexCount*sizeof(cuDoubleComplex);
    }
    info->cc_bytes = g.d_cc ? g.ccCapacity*sizeof(cuDoubleComplex) : 0;
    info->material_bytes = g.d_material ? g.cfg.ndip*sizeof(unsigned char) : 0;
    info->position_bytes = g.d_position ? g.cfg.nrows*sizeof(unsigned short) : 0;

    info->explicit_current_bytes = current;
    info->explicit_peak_bytes = g.explicitPeakBytes;
    return 0;
}

extern "C" int adda_cuda_matvec_update_cc(const void *cc_sqrt, size_t complex_count)
{
    g_error[0] = '\0';
    if (!g.initialized) {
        setError("CUDA MatVec is not initialized before cc_sqrt update");
        return -1;
    }
    if (cc_sqrt == nullptr || complex_count == 0) {
        setError("invalid cc_sqrt passed to CUDA MatVec");
        return -1;
    }
    if (complex_count > g.ccCapacity) {
        if (g.d_cc) cudaFree(g.d_cc);
        g.d_cc = nullptr;
        if (failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_cc),complex_count*sizeof(cuDoubleComplex)),
                     "cudaMalloc(cc_sqrt)")) return -1;
        g.ccCapacity = complex_count;
        updateExplicitPeak();
    }
    return failCuda(cudaMemcpy(g.d_cc,cc_sqrt,complex_count*sizeof(cuDoubleComplex),cudaMemcpyHostToDevice),
                    "upload cc_sqrt");
}


int matvecGpuCoreSlice(const cuDoubleComplex *d_arg, cuDoubleComplex *d_result, int her,
                       double *inprod, double *elapsed_ms)
{
    if (failCuda(cudaEventRecord(g.matvec_start,0),"cudaEventRecord(slice matvec start)") ||
        failCuda(cudaMemset(g.d_slice,0,g.sliceComplexCount*sizeof(cuDoubleComplex)),
                 "clear CUDA slice Z workspace")) return -1;
    const int threads=256;
    const unsigned int dipBlocks=static_cast<unsigned int>((g.cfg.ndip+threads-1)/threads);
    scatterSliceKernel<<<dipBlocks,threads>>>(d_arg,g.d_slice,g.d_material,g.d_position,g.d_cc,
                                              g.cfg.ndip,g.boxX,g.boxY,her!=0);
    if (failCuda(cudaGetLastError(),"scatterSliceKernel launch")) return -1;
    if (failCufft(cufftExecZ2Z(g.planZ,reinterpret_cast<cufftDoubleComplex*>(g.d_slice),
                              reinterpret_cast<cufftDoubleComplex*>(g.d_slice),CUFFT_FORWARD),
                  "cufftExecZ2Z(slice Z batched forward)")) return -1;
    const size_t batchPlaneN=static_cast<size_t>(ADDA_CUDA_SLICE_BATCH)*g.planeN;
    const unsigned int planeBatchBlocks=static_cast<unsigned int>((batchPlaneN+threads-1)/threads);
    const int transposed=(!g.cfg.reduced_fft && her)?1:0;
    for (size_t kz0=0;kz0<g.cfg.gridZ;kz0+=ADDA_CUDA_SLICE_BATCH) {
        const size_t remaining=g.cfg.gridZ-kz0;
        const size_t active=(remaining<static_cast<size_t>(ADDA_CUDA_SLICE_BATCH))
                          ? remaining : static_cast<size_t>(ADDA_CUDA_SLICE_BATCH);
        sliceToPlaneBatchKernel<<<planeBatchBlocks,threads>>>(g.d_slice,g.d_plane,kz0,active,
            g.boxX,g.boxY,g.cfg.gridX,g.boxXY,g.planeN);
        if (failCuda(cudaGetLastError(),"sliceToPlaneBatchKernel launch")) return -1;
        if (failCufft(cufftExecZ2Z(g.planXY,reinterpret_cast<cufftDoubleComplex*>(g.d_plane),
                                   reinterpret_cast<cufftDoubleComplex*>(g.d_plane),CUFFT_FORWARD),
                      "cufftExecZ2Z(slice XY batch forward)")) return -1;
        const size_t activePlaneN=active*g.planeN;
        const unsigned int activePlaneBlocks=static_cast<unsigned int>((activePlaneN+threads-1)/threads);
        spectralMultiplySliceBatchKernel<<<activePlaneBlocks,threads>>>(g.d_plane,g.d_D,kz0,active,
            g.cfg.gridX,g.cfg.gridY,g.cfg.gridZ,g.planeN,g.DsizeX,g.cfg.DsizeY,g.cfg.DsizeZ,
            g.cfg.reduced_fft,transposed,g.low_mem_green ? 1 : 0);
        if (failCuda(cudaGetLastError(),"spectralMultiplySliceBatchKernel launch")) return -1;
        if (failCufft(cufftExecZ2Z(g.planXY,reinterpret_cast<cufftDoubleComplex*>(g.d_plane),
                                   reinterpret_cast<cufftDoubleComplex*>(g.d_plane),CUFFT_INVERSE),
                      "cufftExecZ2Z(slice XY batch inverse)")) return -1;
        const size_t activeBoxN=active*g.boxXY;
        const unsigned int activeBoxBlocks=static_cast<unsigned int>((activeBoxN+threads-1)/threads);
        planeToSliceBatchKernel<<<activeBoxBlocks,threads>>>(g.d_plane,g.d_slice,kz0,active,
            g.boxX,g.cfg.gridX,g.boxXY,g.planeN);
        if (failCuda(cudaGetLastError(),"planeToSliceBatchKernel launch")) return -1;
    }
    if (failCufft(cufftExecZ2Z(g.planZ,reinterpret_cast<cufftDoubleComplex*>(g.d_slice),
                              reinterpret_cast<cufftDoubleComplex*>(g.d_slice),CUFFT_INVERSE),
                  "cufftExecZ2Z(slice Z batched inverse)")) return -1;
    gatherSliceKernel<<<dipBlocks,threads>>>(d_arg,d_result,g.d_slice,g.d_material,g.d_position,g.d_cc,
                                             g.cfg.ndip,g.boxX,g.boxY,her!=0);
    if (failCuda(cudaGetLastError(),"gatherSliceKernel launch")) return -1;
    if (g.project_material>=0) {
        materialProjectionKernel<<<dipBlocks,threads>>>(d_result,g.d_material,g.cfg.ndip,g.project_material);
        if (failCuda(cudaGetLastError(),"materialProjectionKernel(slice) launch")) return -1;
    }
    if (inprod != nullptr) {
        if (backendNorm2(d_result,g.cfg.nrows,inprod,
                         "cuBLAS FP64 norm(slice MatVec result)")) return -1;
    }
    if (failCuda(cudaEventRecord(g.matvec_stop,0),"cudaEventRecord(slice matvec stop)") ||
        failCuda(cudaEventSynchronize(g.matvec_stop),"cudaEventSynchronize(slice matvec stop)")) return -1;
    if (elapsed_ms != nullptr) {
        float ms=0.0f;
        if (failCuda(cudaEventElapsedTime(&ms,g.matvec_start,g.matvec_stop),"cudaEventElapsedTime(slice matvec)")) return -1;
        *elapsed_ms=static_cast<double>(ms);
    }
    return 0;
}

int matvecGpuCore(const cuDoubleComplex *d_arg, cuDoubleComplex *d_result, int her,
                  double *inprod, double *elapsed_ms)
{
    if (g.slice_fft) return matvecGpuCoreSlice(d_arg,d_result,her,inprod,elapsed_ms);
    const size_t gridBytes = g.gridComplexCount*sizeof(cuDoubleComplex);
    if (failCuda(cudaEventRecord(g.matvec_start,0),"cudaEventRecord(matvec start)") ||
        failCuda(cudaMemset(g.d_grid,0,gridBytes),"clear CUDA FFT grid")) return -1;

    const int threads = 256;
    const unsigned int dipBlocks = static_cast<unsigned int>((g.cfg.ndip + threads - 1)/threads);
    scatterKernel<<<dipBlocks,threads>>>(d_arg,g.d_grid,g.d_material,g.d_position,g.d_cc,
                                        g.cfg.ndip,g.cfg.gridX,g.cfg.gridY,g.gridN,her != 0);
    if (failCuda(cudaGetLastError(),"scatterKernel launch")) return -1;

    if (g.cfg.surface && executeMixedSurfaceForward()) return -1;

    if (failCufft(cufftExecZ2Z(g.plan3d,
                               reinterpret_cast<cufftDoubleComplex*>(g.d_grid),
                               reinterpret_cast<cufftDoubleComplex*>(g.d_grid),
                               CUFFT_FORWARD),
                  "cufftExecZ2Z(3D forward)")) return -1;

    const unsigned int gridBlocks = static_cast<unsigned int>((g.gridN + threads - 1)/threads);
    const int transposed = (!g.cfg.reduced_fft && her) ? 1 : 0;
    spectralMultiplyKernel<<<gridBlocks,threads>>>(g.d_grid,g.d_gridR,g.d_D,g.d_R,
                                                   g.cfg.gridX,g.cfg.gridY,g.cfg.gridZ,g.gridN,
                                                   g.cfg.DsizeY,g.cfg.DsizeZ,g.cfg.RsizeY,
                                                   g.cfg.reduced_fft,transposed,g.cfg.surface,
                                                   static_cast<AddaCudaReal>(1));
    if (failCuda(cudaGetLastError(),"spectralMultiplyKernel launch")) return -1;

    if (failCufft(cufftExecZ2Z(g.plan3d,
                               reinterpret_cast<cufftDoubleComplex*>(g.d_grid),
                               reinterpret_cast<cufftDoubleComplex*>(g.d_grid),
                               CUFFT_INVERSE),
                  "cufftExecZ2Z(3D inverse)")) return -1;

    gatherKernel<<<dipBlocks,threads>>>(d_arg,d_result,g.d_grid,g.d_material,g.d_position,g.d_cc,
                                       g.cfg.ndip,g.cfg.gridX,g.cfg.gridY,g.gridN,her != 0);
    if (failCuda(cudaGetLastError(),"gatherKernel launch")) return -1;
    if (g.project_material>=0) {
        materialProjectionKernel<<<dipBlocks,threads>>>(d_result,g.d_material,g.cfg.ndip,g.project_material);
        if (failCuda(cudaGetLastError(),"materialProjectionKernel(full) launch")) return -1;
    }

    if (inprod != nullptr) {
        if (backendNorm2(d_result,g.cfg.nrows,inprod,
                         "cuBLAS FP64 norm(MatVec result)")) return -1;
    }

    if (failCuda(cudaEventRecord(g.matvec_stop,0),"cudaEventRecord(matvec stop)") ||
        failCuda(cudaEventSynchronize(g.matvec_stop),"cudaEventSynchronize(matvec stop)")) return -1;
    if (elapsed_ms != nullptr) {
        float elapsed_gpu_ms = 0.0f;
        if (failCuda(cudaEventElapsedTime(&elapsed_gpu_ms,g.matvec_start,g.matvec_stop),
                     "cudaEventElapsedTime(matvec)")) return -1;
        *elapsed_ms = static_cast<double>(elapsed_gpu_ms);
    }
    return 0;
}

static void lanierReleaseNoFail()
{
    if(g.planLanier3d){cufftDestroy(g.planLanier3d);g.planLanier3d=0;}
    if(g.d_lanier_coeff){cudaFree(g.d_lanier_coeff);g.d_lanier_coeff=nullptr;}
    if(g.d_lanier_grid){cudaFree(g.d_lanier_grid);g.d_lanier_grid=nullptr;}
    if(g.d_lanier_tmp){cudaFree(g.d_lanier_tmp);g.d_lanier_tmp=nullptr;}
    g.lanier_nx=g.lanier_ny=g.lanier_nz=g.lanierN=0;
    g.lanier_rx=g.lanier_ry=g.lanier_rz=g.lanierNred=0;
    g.lanierGridComplexCount=g.lanierCoeffComplexCount=0;
    g.lanier_initialized=false;
    g.lanier_active_material=-1;
    g.lanier_origin_x=g.lanier_origin_y=g.lanier_origin_z=0;
}

static void nestedReleaseNoFail()
{
    for(int ns=0;ns<LANIER_NESTED_MAX_SLOTS;ns++) {
        NestedLanierState &st=g.nested[ns];
        if(st.plan){cufftDestroy(st.plan);st.plan=0;}
        if(st.coeff){cudaFree(st.coeff);st.coeff=nullptr;}
        st=NestedLanierState{};
    }
    if(g.d_nested_fft_work){cudaFree(g.d_nested_fft_work);g.d_nested_fft_work=nullptr;}
    if(g.d_nested_grid_shared){cudaFree(g.d_nested_grid_shared);g.d_nested_grid_shared=nullptr;}
    g.nestedFftWorkCapacity=0;
    g.nestedGridCapacity=0;
    if(g.d_schur_input){cudaFree(g.d_schur_input);g.d_schur_input=nullptr;}
    if(g.d_schur_corr){cudaFree(g.d_schur_corr);g.d_schur_corr=nullptr;}
    if(g.d_nested_tmp2){cudaFree(g.d_nested_tmp2);g.d_nested_tmp2=nullptr;}
    if(g.d_nested_tmp1){cudaFree(g.d_nested_tmp1);g.d_nested_tmp1=nullptr;}
    /* d_lanier_tmp is shared as the compact P*v scratch in nested mode. */
    if(g.d_lanier_tmp){cudaFree(g.d_lanier_tmp);g.d_lanier_tmp=nullptr;}
    g.nested_count=0;g.nested_initialized=false;
}

static int lanierApplyDeviceMode(const cuDoubleComplex *src,cuDoubleComplex *dst,const bool full_mode)
{
    if(!g.lanier_initialized || g.d_lanier_tmp==nullptr || g.d_lanier_grid==nullptr ||
       g.d_lanier_coeff==nullptr || g.planLanier3d==0){
        setError(full_mode ? "Lanier full preconditioner is not initialized" : "Lanier reference preconditioner is not initialized"); return -1;
    }
    if(full_mode && (g.d_cc==nullptr || g.d_material==nullptr)){
        setError("Lanier full requires cc_sqrt and material on the GPU"); return -1;
    }
    if(failCuda(cudaMemset(g.d_lanier_grid,0,g.lanierGridComplexCount*sizeof(cuDoubleComplex)),
                full_mode ? "clear Lanier full grid" : "clear Lanier reference grid")) return -1;
    const int threads=256;
    const unsigned int db=static_cast<unsigned int>((g.cfg.ndip+threads-1)/threads);
    if(full_mode)
        lanierFullBoxScatterKernel<<<db,threads>>>(src,g.d_lanier_grid,g.d_position,g.d_material,g.d_cc,g.cfg.ndip,
                                                   g.lanier_nx,g.lanier_ny,g.lanierN,g.lanier_full_sqrt_dipvol,
                                                   g.lanier_active_material,g.lanier_origin_x,g.lanier_origin_y,g.lanier_origin_z);
    else
        lanierBoxScatterKernel<<<db,threads>>>(src,g.d_lanier_grid,g.d_position,g.cfg.ndip,
                                               g.lanier_nx,g.lanier_ny,g.lanierN);
    if(launchChecked(full_mode ? "lanierFullBoxScatterKernel" : "lanierBoxScatterKernel")) return -1;
    if(failCufft(cufftExecZ2Z(g.planLanier3d,
                              reinterpret_cast<cufftDoubleComplex*>(g.d_lanier_grid),
                              reinterpret_cast<cufftDoubleComplex*>(g.d_lanier_grid),CUFFT_FORWARD),
                 full_mode ? "cufftExecZ2Z(Lanier full forward)" : "cufftExecZ2Z(Lanier reference forward)")) return -1;
    const unsigned int gb=static_cast<unsigned int>((g.lanierN+threads-1)/threads);
    lanierReducedMultiplyKernel<<<gb,threads>>>(g.d_lanier_grid,g.d_lanier_coeff,
        g.lanier_nx,g.lanier_ny,g.lanier_nz,g.lanierN,
        g.lanier_rx,g.lanier_ry,g.lanier_rz,g.lanierNred);
    if(launchChecked("lanierReducedMultiplyKernel")) return -1;
    if(failCufft(cufftExecZ2Z(g.planLanier3d,
                              reinterpret_cast<cufftDoubleComplex*>(g.d_lanier_grid),
                              reinterpret_cast<cufftDoubleComplex*>(g.d_lanier_grid),CUFFT_INVERSE),
                 full_mode ? "cufftExecZ2Z(Lanier full inverse)" : "cufftExecZ2Z(Lanier reference inverse)")) return -1;
    if(full_mode)
        lanierFullBoxGatherKernel<<<db,threads>>>(g.d_lanier_grid,dst,g.d_position,g.d_material,g.d_cc,g.cfg.ndip,
                                                  g.lanier_nx,g.lanier_ny,g.lanierN,g.lanier_full_sqrt_dipvol,
                                                  g.lanier_active_material,g.lanier_origin_x,g.lanier_origin_y,g.lanier_origin_z);
    else
        lanierBoxGatherKernel<<<db,threads>>>(g.d_lanier_grid,dst,g.d_position,g.cfg.ndip,
                                              g.lanier_nx,g.lanier_ny,g.lanierN);
    return launchChecked(full_mode ? "lanierFullBoxGatherKernel" : "lanierBoxGatherKernel");
}

static int lanierApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    return lanierApplyDeviceMode(src,dst,false);
}

static int lanierFullApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    return lanierApplyDeviceMode(src,dst,true);
}

static int lanierConjugateSelf(cuDoubleComplex *v,const char *label);

/* Apply one cached material block. Scatter and gather both enforce the same
 * material mask, i.e. M_i P_i^-1 M_i. This avoids the output leakage present
 * in some earlier multi-region implementations. */
static int nestedEnsureSharedGrid(size_t complex_count)
{
    if(complex_count<=g.nestedGridCapacity && g.d_nested_grid_shared!=nullptr)return 0;
    cuDoubleComplex *replacement=nullptr;
    /* Release the smaller buffer first. During initialization no zone FFT is
     * executing, and avoiding old+new coexistence preserves the low-memory
     * purpose of this implementation. */
    if(g.d_nested_grid_shared){cudaFree(g.d_nested_grid_shared);g.d_nested_grid_shared=nullptr;g.nestedGridCapacity=0;}
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&replacement),complex_count*sizeof(cuDoubleComplex)),
                "cudaMalloc(Lanier multizone shared FFT grid)"))return -1;
    g.d_nested_grid_shared=replacement;
    g.nestedGridCapacity=complex_count;
    return 0;
}

static int nestedEnsureSharedFftWork(size_t bytes)
{
    if(bytes>g.nestedFftWorkCapacity || (bytes>0 && g.d_nested_fft_work==nullptr)) {
        void *replacement=nullptr;
        if(g.d_nested_fft_work){cudaFree(g.d_nested_fft_work);g.d_nested_fft_work=nullptr;g.nestedFftWorkCapacity=0;}
        if(bytes>0 && failCuda(cudaMalloc(&replacement,bytes),
                               "cudaMalloc(Lanier multizone shared cuFFT workspace)"))return -1;
        g.d_nested_fft_work=replacement;
        g.nestedFftWorkCapacity=bytes;
    }
    /* A newly allocated shared work area must be rebound to every already
     * created no-auto-allocation plan. If cuFFT reports zero required bytes,
     * no work-area binding is needed. */
    if(g.d_nested_fft_work!=nullptr) {
        for(int ns=0;ns<g.nested_count;ns++) {
            if(g.nested[ns].plan && failCufft(cufftSetWorkArea(g.nested[ns].plan,g.d_nested_fft_work),
                                              "cufftSetWorkArea(Lanier multizone shared)"))return -1;
        }
    }
    return 0;
}

static int nestedSlotApplyDevice(NestedLanierState &st,const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(!st.initialized || g.d_nested_grid_shared==nullptr || st.coeff==nullptr || st.plan==0 ||
       st.gridComplexCount>g.nestedGridCapacity){
        setError("Lanier nested/multizone slot or shared FFT grid is not initialized");return -1;
    }
    cuDoubleComplex *grid=g.d_nested_grid_shared;
    if(failCuda(cudaMemset(grid,0,st.gridComplexCount*sizeof(cuDoubleComplex)),
                "clear Lanier multizone shared FFT grid"))return -1;
    const int threads=256;
    const unsigned int db=static_cast<unsigned int>((g.cfg.ndip+threads-1)/threads);
    lanierFullBoxScatterKernel<<<db,threads>>>(src,grid,g.d_position,g.d_material,g.d_cc,g.cfg.ndip,
        st.nx,st.ny,st.n,g.lanier_full_sqrt_dipvol,st.active_material,st.origin_x,st.origin_y,st.origin_z);
    if(launchChecked("lanierNestedBoxScatterKernel"))return -1;
    if(failCufft(cufftExecZ2Z(st.plan,reinterpret_cast<cufftDoubleComplex*>(grid),
                              reinterpret_cast<cufftDoubleComplex*>(grid),CUFFT_FORWARD),
                 "cufftExecZ2Z(Lanier nested forward)"))return -1;
    const unsigned int gb=static_cast<unsigned int>((st.n+threads-1)/threads);
    lanierReducedMultiplyKernel<<<gb,threads>>>(grid,st.coeff,st.nx,st.ny,st.nz,st.n,
                                                st.rx,st.ry,st.rz,st.nred);
    if(launchChecked("lanierNestedReducedMultiplyKernel"))return -1;
    if(failCufft(cufftExecZ2Z(st.plan,reinterpret_cast<cufftDoubleComplex*>(grid),
                              reinterpret_cast<cufftDoubleComplex*>(grid),CUFFT_INVERSE),
                 "cufftExecZ2Z(Lanier nested inverse)"))return -1;
    lanierFullBoxGatherKernel<<<db,threads>>>(grid,dst,g.d_position,g.d_material,g.d_cc,g.cfg.ndip,
        st.nx,st.ny,st.n,g.lanier_full_sqrt_dipvol,st.active_material,st.origin_x,st.origin_y,st.origin_z);
    return launchChecked("lanierNestedBoxGatherKernel");
}

static int nestedApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier nested preconditioner is not initialized");return -1;
    }
    const cuDoubleComplex *input=src;
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(src==dst){
        if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                    "preserve Lanier nested in-place input"))return -1;
        input=g.d_nested_tmp1;
    }
    if(nestedSlotApplyDevice(g.nested[0],input,dst))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex one=make_cuDoubleComplex(static_cast<AddaCudaReal>(1),static_cast<AddaCudaReal>(0));
    for(int ns=1;ns<g.nested_count;ns++) {
        if(nestedSlotApplyDevice(g.nested[ns],input,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,one,g.cfg.nrows);
        if(launchChecked("Lanier nested block accumulation"))return -1;
    }
    return 0;
}

/* Fixed-order multiplicative Schwarz / forward block Gauss--Seidel.
 * For residual r and correction z:
 *   r_0 = r, z_0 = 0
 *   delta_i = P_i^{-1} M_i r_{i-1}
 *   z_i     = z_{i-1} + delta_i
 *   r_i     = r_{i-1} - A delta_i
 * Each P_i is the same strict-mask FULL6 regional inverse used by the
 * block-Jacobi multizone mode. A is always the exact global ADDA MatVec, so
 * cross-zone coupling enters after every regional correction. The fixed
 * material/domain order makes this a linear but generally nonsymmetric
 * preconditioner. */
static int schwarzApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone Schwarz preconditioner is not initialized");return -1;
    }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    /* tmp1 is the evolving residual. Copy before clearing dst so in-place
     * application (src==dst) remains valid. */
    if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                "initialize Lanier Schwarz residual"))return -1;
    if(failCuda(cudaMemset(dst,0,bytes),"clear Lanier Schwarz accumulated correction"))return -1;

    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex one=make_cuDoubleComplex(static_cast<AddaCudaReal>(1),static_cast<AddaCudaReal>(0));
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));

    for(int ns=0;ns<g.nested_count;ns++) {
        /* tmp2 = M_i P_i^{-1} M_i r_{i-1}. */
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,one,g.cfg.nrows);
        if(launchChecked("Lanier Schwarz correction accumulation"))return -1;

        /* No residual update is needed after the last block. */
        if(ns+1<g.nested_count) {
            if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
            qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
            if(launchChecked("Lanier Schwarz residual update"))return -1;
        }
    }
    return 0;
}

static int schwarzMatvecRightDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,double *inprod)
{
    /* Use dst itself as the temporary preconditioned direction.  After the
     * Schwarz sweep tmp1 is no longer needed as a residual, so it can hold
     * A*(P_MS*src), which is finally copied back to dst. */
    if(schwarzApplyDevice(src,dst))return -1;
    if(matvecGpuCore(dst,g.d_nested_tmp1,0,inprod,nullptr))return -1;
    return failCuda(cudaMemcpy(dst,g.d_nested_tmp1,g.cfg.nrows*sizeof(cuDoubleComplex),cudaMemcpyDeviceToDevice),
                    "copy Lanier Schwarz right-preconditioned MatVec result");
}

static int schwarzAxpyDevice(cuDoubleComplex *dst,const cuDoubleComplex *src,cuDoubleComplex alpha)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone Schwarz preconditioner is not initialized");return -1;
    }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                "initialize Lanier Schwarz axpy residual"))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));
    for(int ns=0;ns<g.nested_count;ns++) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,alpha,g.cfg.nrows);
        if(launchChecked("Lanier Schwarz physical-solution update"))return -1;
        if(ns+1<g.nested_count) {
            if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
            qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
            if(launchChecked("Lanier Schwarz axpy residual update"))return -1;
        }
    }
    return 0;
}


/* Reverse-order multiplicative Schwarz / reverse block Gauss--Seidel.
 * For N regional FULL6 blocks the sequence is N-1,N-2,...,0. The
 * mathematical recurrence is otherwise identical to the forward Schwarz
 * mode and uses the exact global ADDA operator A after every correction
 * except the final one. This is a fixed linear, generally nonsymmetric,
 * right preconditioner. */
static int schwarzReverseApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone reverse Schwarz preconditioner is not initialized");return -1;
    }
    const double beta=schwarzReverseGlobalBeta();
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                "initialize Lanier reverse Schwarz residual"))return -1;
    if(failCuda(cudaMemset(dst,0,bytes),"clear Lanier reverse Schwarz accumulated correction"))return -1;

    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex one=make_cuDoubleComplex(static_cast<AddaCudaReal>(1),static_cast<AddaCudaReal>(0));
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));

    for(int ns=g.nested_count-1;ns>=0;ns--) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,one,g.cfg.nrows);
        if(launchChecked("Lanier reverse Schwarz correction accumulation"))return -1;
        /* beta!=0 needs the exact post-sweep residual, including the last zone. */
        if(ns>0 || beta!=0.0) {
            if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
            qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
            if(launchChecked("Lanier reverse Schwarz residual update"))return -1;
        }
    }

    if(beta!=0.0) {
        /* tmp1 = r - A*P_reverse*r. Reuse the additive multizone operator as
         * a global residual post-correction; no extra persistent vector. */
        if(nestedApplyDevice(g.d_nested_tmp1,g.d_lanier_tmp))return -1;
        const cuDoubleComplex b=make_cuDoubleComplex(static_cast<AddaCudaReal>(beta),static_cast<AddaCudaReal>(0));
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_lanier_tmp,b,g.cfg.nrows);
        if(launchChecked("Lanier reverse Schwarz global residual post-correction"))return -1;
    }
    return 0;
}

static int schwarzReverseMatvecRightDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,double *inprod)
{
    if(schwarzReverseApplyDevice(src,dst))return -1;
    if(matvecGpuCore(dst,g.d_nested_tmp1,0,inprod,nullptr))return -1;
    return failCuda(cudaMemcpy(dst,g.d_nested_tmp1,g.cfg.nrows*sizeof(cuDoubleComplex),cudaMemcpyDeviceToDevice),
                    "copy Lanier reverse Schwarz right-preconditioned MatVec result");
}

static int schwarzReverseAxpyDevice(cuDoubleComplex *dst,const cuDoubleComplex *src,cuDoubleComplex alpha)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone reverse Schwarz preconditioner is not initialized");return -1;
    }
    const double beta=schwarzReverseGlobalBeta();
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                "initialize Lanier reverse Schwarz axpy residual"))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));
    for(int ns=g.nested_count-1;ns>=0;ns--) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,alpha,g.cfg.nrows);
        if(launchChecked("Lanier reverse Schwarz physical-solution update"))return -1;
        if(ns>0 || beta!=0.0) {
            if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
            qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
            if(launchChecked("Lanier reverse Schwarz axpy residual update"))return -1;
        }
    }
    if(beta!=0.0) {
        if(nestedApplyDevice(g.d_nested_tmp1,g.d_lanier_tmp))return -1;
        const cuDoubleComplex alpha_beta=make_cuDoubleComplex(
            static_cast<AddaCudaReal>(alpha.x*beta),static_cast<AddaCudaReal>(alpha.y*beta));
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_lanier_tmp,alpha_beta,g.cfg.nrows);
        if(launchChecked("Lanier reverse Schwarz global physical-solution update"))return -1;
    }
    return 0;
}


/* LANIER_MULTIZONE_SCHUR V2.1 (signed damped) --------------------------------
 *
 * Ordered nearest-neighbor approximate Schur-LDU preconditioner.  Let
 *   A_ij = M_i A M_j
 * and let B_i be the strict-mask FULL6 regional inverse already cached for
 * zone i.  The first-order inverse of the local Schur complement generated
 * by eliminating the immediately preceding (outer) zone is approximated by
 *
 *   Shat_i^{-1} q = B_i q
 *                   + omega B_i A_{i,i-1} B_{i-1} A_{i-1,i} B_i q, i > 0,
 *   Shat_0^{-1} q = B_0 q.
 *
 * omega in [-1,1] scales the feedback term. omega=1 reproduces V1 exactly;
 * omega=0 removes the feedback term while retaining the nearest-neighbor LDU
 * forward/backward coupling. This diagnostic endpoint is useful to separate
 * instability of the Schur feedback from instability of the LDU chain itself.
 * For omega=1 this is the first two terms of the Neumann expansion of
 * (A_ii - A_{i,i-1} B_{i-1} A_{i-1,i})^{-1}.  Every A_ij action below is
 * formed with the exact global ADDA MatVec followed by a strict row mask;
 * no Green interaction is approximated or dropped inside an interface
 * action.  Only non-neighbor block couplings are omitted from the Schur
 * factorization itself.
 *
 * The corrected diagonal blocks are then used in a block-LDU chain:
 *
 *   p_0 = Shat_0^{-1} r_0
 *   p_i = Shat_i^{-1}(r_i - A_{i,i-1} p_{i-1})
 *   x_{N-1} = p_{N-1}
 *   x_i = p_i - Shat_i^{-1} A_{i,i+1} x_{i+1}.
 *
 * Domain IDs therefore define the chain ordering.  The intended V1 use is
 * an ordered layered particle (especially concentric onion/core-shell
 * domains).  For arbitrary disconnected domains, adjacency by domain ID is
 * only an algebraic approximation and should not be interpreted as a
 * geometric-neighbor detector.
 */
static int schurEnsureScratch()
{
    if(g.d_schur_corr!=nullptr && g.d_schur_input!=nullptr)return 0;
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(g.d_schur_corr==nullptr &&
       failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_schur_corr),bytes),
                "cudaMalloc(Lanier multizone Schur correction scratch)"))return -1;
    if(g.d_schur_input==nullptr &&
       failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_schur_input),bytes),
                "cudaMalloc(Lanier multizone Schur input scratch)"))return -1;
    updateExplicitPeak();
    return 0;
}

static int schurProjectInPlace(cuDoubleComplex *v,int active_material,const char *label)
{
    const int threads=256;
    const unsigned int dipBlocks=static_cast<unsigned int>((g.cfg.ndip+threads-1)/threads);
    materialProjectionKernel<<<dipBlocks,threads>>>(v,g.d_material,g.cfg.ndip,active_material);
    return launchChecked(label);
}

static int schurCopyProjected(const cuDoubleComplex *src,cuDoubleComplex *dst,
                              int active_material,const char *label)
{
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(failCuda(cudaMemcpy(dst,src,bytes,cudaMemcpyDeviceToDevice),label))return -1;
    return schurProjectInPlace(dst,active_material,"Lanier Schur material projection");
}

static int schurEffectiveInverseDevice(int ns,const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(ns<0 || ns>=g.nested_count){setError("invalid Lanier Schur zone index");return -1;}
    if(nestedSlotApplyDevice(g.nested[ns],src,dst))return -1;
    if(ns==0 || g.schur_omega==0.0)return 0;

    /* t1 = A_{ns-1,ns} B_ns src. */
    if(matvecGpuCore(dst,g.d_nested_tmp1,0,nullptr,nullptr))return -1;
    if(schurProjectInPlace(g.d_nested_tmp1,g.nested[ns-1].active_material,
                           "Lanier Schur outer-neighbor projection"))return -1;

    /* t2 = B_{ns-1} A_{ns-1,ns} B_ns src. */
    if(nestedSlotApplyDevice(g.nested[ns-1],g.d_nested_tmp1,g.d_nested_tmp2))return -1;

    /* t3 = A_{ns,ns-1} t2. */
    if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
    if(schurProjectInPlace(g.d_lanier_tmp,g.nested[ns].active_material,
                           "Lanier Schur inner-zone feedback projection"))return -1;

    /* t1 = B_ns A_{ns,ns-1} B_{ns-1} A_{ns-1,ns} B_ns src. */
    if(nestedSlotApplyDevice(g.nested[ns],g.d_lanier_tmp,g.d_nested_tmp1))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex omega=make_cuDoubleComplex(static_cast<AddaCudaReal>(g.schur_omega),
                                                       static_cast<AddaCudaReal>(0));
    qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp1,omega,g.cfg.nrows);
    return launchChecked("Lanier Schur damped effective-diagonal correction");
}

static int schurApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone Schur preconditioner is not initialized");return -1;
    }
    if(schurEnsureScratch())return -1;
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    const cuDoubleComplex *input=src;
    if(src==dst){
        if(failCuda(cudaMemcpy(g.d_schur_input,src,bytes,cudaMemcpyDeviceToDevice),
                    "preserve Lanier Schur in-place input"))return -1;
        input=g.d_schur_input;
    }
    if(failCuda(cudaMemset(dst,0,bytes),"clear Lanier Schur LDU accumulator"))return -1;

    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex one=make_cuDoubleComplex(static_cast<AddaCudaReal>(1),static_cast<AddaCudaReal>(0));
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));

    /* Forward elimination / diagonal solve. p_0 is written directly into dst. */
    if(schurEffectiveInverseDevice(0,input,dst))return -1;
    for(int ns=1;ns<g.nested_count;ns++) {
        /* tmp1 = p_{ns-1}, tmp2 = A p_{ns-1}. Only the previous-zone rows
         * survive in tmp1, therefore the subsequent Shat_ns mask sees exactly
         * A_{ns,ns-1} p_{ns-1}. */
        if(schurCopyProjected(dst,g.d_nested_tmp1,g.nested[ns-1].active_material,
                              "copy Lanier Schur previous forward zone"))return -1;
        if(matvecGpuCore(g.d_nested_tmp1,g.d_nested_tmp2,0,nullptr,nullptr))return -1;
        if(failCuda(cudaMemcpy(g.d_nested_tmp1,input,bytes,cudaMemcpyDeviceToDevice),
                    "restore Lanier Schur forward rhs"))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_nested_tmp2,minus_one,g.cfg.nrows);
        if(launchChecked("Lanier Schur forward reduced rhs"))return -1;
        if(schurEffectiveInverseDevice(ns,g.d_nested_tmp1,g.d_schur_corr))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_schur_corr,one,g.cfg.nrows);
        if(launchChecked("Lanier Schur forward block accumulation"))return -1;
    }

    /* Back substitution.  At step ns, zone ns+1 in dst has already been
     * converted from p to final x, while zone ns still contains p_ns. */
    for(int ns=g.nested_count-2;ns>=0;ns--) {
        if(schurCopyProjected(dst,g.d_nested_tmp1,g.nested[ns+1].active_material,
                              "copy Lanier Schur next backward zone"))return -1;
        if(matvecGpuCore(g.d_nested_tmp1,g.d_nested_tmp2,0,nullptr,nullptr))return -1;
        if(schurEffectiveInverseDevice(ns,g.d_nested_tmp2,g.d_schur_corr))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_schur_corr,minus_one,g.cfg.nrows);
        if(launchChecked("Lanier Schur backward substitution"))return -1;
    }
    return 0;
}

static int schurMatvecRightDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,double *inprod)
{
    if(schurApplyDevice(src,dst))return -1;
    if(matvecGpuCore(dst,g.d_nested_tmp1,0,inprod,nullptr))return -1;
    return failCuda(cudaMemcpy(dst,g.d_nested_tmp1,g.cfg.nrows*sizeof(cuDoubleComplex),cudaMemcpyDeviceToDevice),
                    "copy Lanier Schur right-preconditioned MatVec result");
}

static int schurAxpyDevice(cuDoubleComplex *dst,const cuDoubleComplex *src,cuDoubleComplex alpha)
{
    if(schurEnsureScratch())return -1;
    /* Use the dedicated input scratch as the complete P_Schur*src output.
     * src is a registered Krylov vector and therefore distinct from this
     * backend-owned buffer. */
    if(schurApplyDevice(src,g.d_schur_input))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_schur_input,alpha,g.cfg.nrows);
    return launchChecked("Lanier Schur physical-solution update");
}


/* Symmetric multiplicative Schwarz / symmetric block Gauss--Seidel.
 * Sequence for N zones:
 *   0,1,...,N-1,N-2,...,1,0
 * Each correction uses the current exact physical residual. Thus for N
 * zones the preconditioner contains (2*N-1) regional solves and (2*N-2)
 * exact global A*delta residual updates. This is a fixed linear operator.
 *
 * V1 is exposed as a right preconditioner only. Although the forward/backward
 * construction removes the one-way ordering bias, numerical complex symmetry
 * of the complete approximate inverse is not assumed here. */
static int schwarzSymApplyDevice(const cuDoubleComplex *src,cuDoubleComplex *dst)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone symmetric Schwarz preconditioner is not initialized");return -1;
    }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                "initialize Lanier symmetric Schwarz residual"))return -1;
    if(failCuda(cudaMemset(dst,0,bytes),"clear Lanier symmetric Schwarz accumulated correction"))return -1;

    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex one=make_cuDoubleComplex(static_cast<AddaCudaReal>(1),static_cast<AddaCudaReal>(0));
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));

    for(int ns=0;ns<g.nested_count;ns++) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,one,g.cfg.nrows);
        if(launchChecked("Lanier symmetric Schwarz forward correction accumulation"))return -1;
        if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
        if(launchChecked("Lanier symmetric Schwarz forward residual update"))return -1;
    }

    for(int ns=g.nested_count-2;ns>=0;ns--) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,one,g.cfg.nrows);
        if(launchChecked("Lanier symmetric Schwarz backward correction accumulation"))return -1;
        if(ns>0) {
            if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
            qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
            if(launchChecked("Lanier symmetric Schwarz backward residual update"))return -1;
        }
    }
    return 0;
}

static int schwarzSymMatvecRightDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,double *inprod)
{
    if(schwarzSymApplyDevice(src,dst))return -1;
    if(matvecGpuCore(dst,g.d_nested_tmp1,0,inprod,nullptr))return -1;
    return failCuda(cudaMemcpy(dst,g.d_nested_tmp1,g.cfg.nrows*sizeof(cuDoubleComplex),cudaMemcpyDeviceToDevice),
                    "copy Lanier symmetric Schwarz right-preconditioned MatVec result");
}

static int schwarzSymAxpyDevice(cuDoubleComplex *dst,const cuDoubleComplex *src,cuDoubleComplex alpha)
{
    if(!g.nested_initialized || g.nested_count<2 || g.d_nested_tmp1==nullptr ||
       g.d_nested_tmp2==nullptr || g.d_lanier_tmp==nullptr){
        setError("Lanier multizone symmetric Schwarz preconditioner is not initialized");return -1;
    }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    if(failCuda(cudaMemcpy(g.d_nested_tmp1,src,bytes,cudaMemcpyDeviceToDevice),
                "initialize Lanier symmetric Schwarz axpy residual"))return -1;

    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex minus_one=make_cuDoubleComplex(static_cast<AddaCudaReal>(-1),static_cast<AddaCudaReal>(0));

    for(int ns=0;ns<g.nested_count;ns++) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,alpha,g.cfg.nrows);
        if(launchChecked("Lanier symmetric Schwarz forward physical-solution update"))return -1;
        if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
        if(launchChecked("Lanier symmetric Schwarz forward axpy residual update"))return -1;
    }
    for(int ns=g.nested_count-2;ns>=0;ns--) {
        if(nestedSlotApplyDevice(g.nested[ns],g.d_nested_tmp1,g.d_nested_tmp2))return -1;
        qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_nested_tmp2,alpha,g.cfg.nrows);
        if(launchChecked("Lanier symmetric Schwarz backward physical-solution update"))return -1;
        if(ns>0) {
            if(matvecGpuCore(g.d_nested_tmp2,g.d_lanier_tmp,0,nullptr,nullptr))return -1;
            qmrIncrem01Kernel<<<blocks,threads>>>(g.d_nested_tmp1,g.d_lanier_tmp,minus_one,g.cfg.nrows);
            if(launchChecked("Lanier symmetric Schwarz backward axpy residual update"))return -1;
        }
    }
    return 0;
}

static int nestedMatvecRightDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,int her,double *inprod)
{
    if(!her){
        if(nestedApplyDevice(src,g.d_lanier_tmp))return -1;
        return matvecGpuCore(g.d_lanier_tmp,dst,0,inprod,nullptr);
    }
    if(matvecGpuCore(src,g.d_lanier_tmp,1,nullptr,nullptr))return -1;
    if(lanierConjugateSelf(g.d_lanier_tmp,"Lanier nested adjoint input conjugation"))return -1;
    if(nestedApplyDevice(g.d_lanier_tmp,dst))return -1;
    if(lanierConjugateSelf(dst,"Lanier nested adjoint output conjugation"))return -1;
    if(inprod!=nullptr && backendNorm2(dst,g.cfg.nrows,inprod,
        "cuBLAS FP64 norm(Lanier nested adjoint result)"))return -1;
    return 0;
}

static int nestedMatvecCongruenceDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,double *inprod)
{
    if(nestedApplyDevice(src,g.d_lanier_tmp))return -1;
    if(matvecGpuCore(g.d_lanier_tmp,dst,0,nullptr,nullptr))return -1;
    if(nestedApplyDevice(dst,dst))return -1;
    if(inprod!=nullptr && backendNorm2(dst,g.cfg.nrows,inprod,
        "cuBLAS FP64 norm(Lanier nested congruence result)"))return -1;
    return 0;
}

static int lanierConjugateSelf(cuDoubleComplex *v,const char *label)
{
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    iterMultSelfConjKernel<<<blocks,threads>>>(v,static_cast<AddaCudaReal>(1),g.cfg.nrows);
    return launchChecked(label);
}

/* Apply the right-preconditioned operator B=A*P or its Hermitian adjoint.
 * P is complex symmetric (P^T=P), hence P^H*v = conj(P*conj(v)).
 * This gives B^H=P^H*A^H without storing a second coefficient set. */
static int lanierMatvecRightDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,
                                   const bool full_mode,const bool her,double *inprod)
{
    if(!her){
        if(lanierApplyDeviceMode(src,g.d_lanier_tmp,full_mode))return -1;
        return matvecGpuCore(g.d_lanier_tmp,dst,0,inprod,nullptr);
    }
    if(matvecGpuCore(src,g.d_lanier_tmp,1,nullptr,nullptr))return -1;
    if(lanierConjugateSelf(g.d_lanier_tmp,"Lanier adjoint input conjugation"))return -1;
    if(lanierApplyDeviceMode(g.d_lanier_tmp,dst,full_mode))return -1;
    if(lanierConjugateSelf(dst,"Lanier adjoint output conjugation"))return -1;
    if(inprod!=nullptr && backendNorm2(dst,g.cfg.nrows,inprod,
        "cuBLAS FP64 norm(Lanier adjoint result)"))return -1;
    return 0;
}

/* Congruence operator P*A*P used by the complex-symmetric Krylov methods.
 * Since A^T=A and P^T=P, (P*A*P)^T=P*A*P, so BiCG_CS/CSYM/QMR_CS
 * retain the symmetry property their recurrences require. */
static int lanierMatvecCongruenceDevice(const cuDoubleComplex *src,cuDoubleComplex *dst,
                                        const bool full_mode,double *inprod)
{
    if(lanierApplyDeviceMode(src,g.d_lanier_tmp,full_mode))return -1;
    if(matvecGpuCore(g.d_lanier_tmp,dst,0,nullptr,nullptr))return -1;
    /* In-place application is safe: scatter completes before gather writes dst. */
    if(lanierApplyDeviceMode(dst,dst,full_mode))return -1;
    if(inprod!=nullptr && backendNorm2(dst,g.cfg.nrows,inprod,
        "cuBLAS FP64 norm(Lanier congruence result)"))return -1;
    return 0;
}

extern "C" int adda_cuda_lanier_init(size_t nx,size_t ny,size_t nz,
                                      size_t rx,size_t ry,size_t rz,
                                      const void *inverse6_reduced,size_t complex_count)
{
    g_error[0]='\0';
    if(!g.initialized){setError("CUDA MatVec must be initialized before Lanier reference");return -1;}
    if(g.cfg.surface){setError("Lanier reference does not yet support surface mode");return -1;}
    if(g.lanier_initialized){setError("Lanier reference is already initialized");return -1;}
    if(nx==0||ny==0||nz==0||rx!=nx/2+1||ry!=ny/2+1||rz!=nz/2+1||inverse6_reduced==nullptr){
        setError("invalid Lanier reference dimensions or coefficient pointer");return -1;
    }
    size_t nxy=0,n=0,rxy=0,nred=0,threeN=0,sixNred=0;
    if(!checkedMul(nx,ny,nxy)||!checkedMul(nxy,nz,n)||
       !checkedMul(rx,ry,rxy)||!checkedMul(rxy,rz,nred)||
       !checkedMul(static_cast<size_t>(3),n,threeN)||
       !checkedMul(static_cast<size_t>(6),nred,sixNred)||complex_count!=sixNred){
        setError("Lanier reference size overflow or coefficient-count mismatch");return -1;
    }
    g.lanier_nx=nx;g.lanier_ny=ny;g.lanier_nz=nz;g.lanierN=n;
    g.lanier_rx=rx;g.lanier_ry=ry;g.lanier_rz=rz;g.lanierNred=nred;
    g.lanierGridComplexCount=threeN;g.lanierCoeffComplexCount=sixNred;

    int dims[3],dist;
    dims[0]=toInt(nz,"Lanier nz");dims[1]=toInt(ny,"Lanier ny");dims[2]=toInt(nx,"Lanier nx");
    dist=toInt(n,"Lanier volume");
    if(dims[0]<0||dims[1]<0||dims[2]<0||dist<0){lanierReleaseNoFail();return -1;}
    if(failCufft(cufftPlanMany(&g.planLanier3d,3,dims,nullptr,1,dist,nullptr,1,dist,CUFFT_Z2Z,3),
                 "cufftPlanMany(Lanier reference batch=3)")){lanierReleaseNoFail();return -1;}
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_lanier_tmp),g.cfg.nrows*sizeof(cuDoubleComplex)),
                "cudaMalloc(Lanier compact workspace)")){lanierReleaseNoFail();return -1;}
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_lanier_grid),threeN*sizeof(cuDoubleComplex)),
                "cudaMalloc(Lanier box FFT grid)")){lanierReleaseNoFail();return -1;}
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_lanier_coeff),sixNred*sizeof(cuDoubleComplex)),
                "cudaMalloc(Lanier reduced inverse coefficients)")){lanierReleaseNoFail();return -1;}
    if(failCuda(cudaMemcpy(g.d_lanier_coeff,inverse6_reduced,sixNred*sizeof(cuDoubleComplex),cudaMemcpyHostToDevice),
                "upload Lanier reduced inverse coefficients")){lanierReleaseNoFail();return -1;}
    g.lanier_initialized=true;updateExplicitPeak();return 0;
}

extern "C" int adda_cuda_lanier_release(void)
{
    g_error[0]='\0';
    if(g.planLanier3d){if(failCufft(cufftDestroy(g.planLanier3d),"cufftDestroy(Lanier reference)"))return -1;g.planLanier3d=0;}
    if(g.d_lanier_coeff){if(failCuda(cudaFree(g.d_lanier_coeff),"cudaFree(Lanier coefficients)"))return -1;g.d_lanier_coeff=nullptr;}
    if(g.d_lanier_grid){if(failCuda(cudaFree(g.d_lanier_grid),"cudaFree(Lanier FFT grid)"))return -1;g.d_lanier_grid=nullptr;}
    if(g.d_lanier_tmp){if(failCuda(cudaFree(g.d_lanier_tmp),"cudaFree(Lanier compact workspace)"))return -1;g.d_lanier_tmp=nullptr;}
    g.lanier_nx=g.lanier_ny=g.lanier_nz=g.lanierN=0;
    g.lanier_rx=g.lanier_ry=g.lanier_rz=g.lanierNred=0;
    g.lanierGridComplexCount=g.lanierCoeffComplexCount=0;g.lanier_initialized=false;
    g.lanier_active_material=-1;g.lanier_origin_x=g.lanier_origin_y=g.lanier_origin_z=0;return 0;
}

extern "C" int adda_cuda_lanier_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return lanierApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_matvec_right(const void *src_id,const void *dst_id,int her,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return lanierMatvecRightDevice(src,dst,false,her!=0,inprod);
}

extern "C" int adda_cuda_lanier_matvec_congruence(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return lanierMatvecCongruenceDevice(src,dst,false,inprod);
}

extern "C" int adda_cuda_lanier_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    if(lanierApplyDevice(src,g.d_lanier_tmp))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_lanier_tmp,alpha,g.cfg.nrows);
    return launchChecked("Lanier reference solution axpy");
}

extern "C" int adda_cuda_lanier_set_region(int active_material,size_t x0,size_t y0,size_t z0)
{
    g_error[0]='\0';
    if(!g.initialized){setError("CUDA MatVec must be initialized before Lanier partition region setup");return -1;}
    if(g.lanier_initialized){setError("Lanier region must be selected before Lanier coefficient initialization");return -1;}
    if(active_material < -1 || active_material >= 255){setError("invalid Lanier partition material index");return -1;}
    g.lanier_active_material=active_material;
    g.lanier_origin_x=x0;g.lanier_origin_y=y0;g.lanier_origin_z=z0;
    return 0;
}

extern "C" int adda_cuda_set_material_projection(int active_material)
{
    g_error[0]='\0';
    if(!g.initialized){setError("CUDA MatVec must be initialized before material projection setup");return -1;}
    if(active_material < -1 || active_material >= 255){setError("invalid material projection index");return -1;}
    g.project_material=active_material;
    return 0;
}

extern "C" int adda_cuda_lanier_full_predict(const void *cc_sqrt,size_t complex_count,
                                                const unsigned char *material,
                                                const unsigned short *position,size_t ndip,
                                                int boxX,int boxY,int boxZ,double kd,double dipvol,
                                                const char *actor_path,
                                                AddaCudaLanierFullPrediction *out)
{
    g_error[0]='\0';
    if(adda_cuda_backend_real_bytes()!=(int)sizeof(AddaCudaReal)){setError("LANIER_FULL backend precision mismatch");return -1;}
    const int rc=lanier_full_ai::predict(reinterpret_cast<const cuDoubleComplex*>(cc_sqrt),complex_count,
                                         material,position,ndip,boxX,boxY,boxZ,kd,dipvol,actor_path,out);
    if(rc!=0){setError(lanier_full_ai::last_error());return -1;}
    g.lanier_full_sqrt_dipvol=static_cast<AddaCudaReal>(std::sqrt(dipvol));
    return 0;
}

extern "C" int adda_cuda_lanier_full_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return lanierFullApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_full_matvec_right(const void *src_id,const void *dst_id,int her,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return lanierMatvecRightDevice(src,dst,true,her!=0,inprod);
}

extern "C" int adda_cuda_lanier_full_matvec_congruence(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return lanierMatvecCongruenceDevice(src,dst,true,inprod);
}

extern "C" int adda_cuda_lanier_full_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    if(lanierFullApplyDevice(src,g.d_lanier_tmp))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_lanier_tmp,alpha,g.cfg.nrows);
    return launchChecked("Lanier full solution axpy");
}
extern "C" int adda_cuda_lanier_nested_init_slot(int slot,int active_material,
                                                       size_t x0,size_t y0,size_t z0,
                                                       size_t nx,size_t ny,size_t nz,
                                                       size_t rx,size_t ry,size_t rz,
                                                       const void *inverse6_reduced,size_t complex_count)
{
    g_error[0]='\0';
    (void)LANIER_MULTIZONE_BACKEND_VERSION;
    if(!g.initialized){setError("CUDA MatVec must be initialized before Lanier nested");return -1;}
    if(g.cfg.surface){setError("Lanier nested does not yet support surface mode");return -1;}
    if(slot<0 || slot>=LANIER_NESTED_MAX_SLOTS){setError("invalid Lanier nested slot");return -1;}
    if(active_material<0 || active_material>=255){setError("invalid Lanier nested material index");return -1;}
    NestedLanierState &st=g.nested[slot];
    if(st.initialized){setError("Lanier nested slot already initialized");return -1;}
    if(nx==0||ny==0||nz==0||rx!=nx/2+1||ry!=ny/2+1||rz!=nz/2+1||inverse6_reduced==nullptr){
        setError("invalid Lanier nested dimensions or coefficient pointer");return -1;
    }
    size_t nxy=0,n=0,rxy=0,nred=0,threeN=0,sixNred=0;
    if(!checkedMul(nx,ny,nxy)||!checkedMul(nxy,nz,n)||
       !checkedMul(rx,ry,rxy)||!checkedMul(rxy,rz,nred)||
       !checkedMul(static_cast<size_t>(3),n,threeN)||
       !checkedMul(static_cast<size_t>(6),nred,sixNred)||complex_count!=sixNred){
        setError("Lanier nested size overflow or coefficient-count mismatch");return -1;
    }
    st.active_material=active_material;st.origin_x=x0;st.origin_y=y0;st.origin_z=z0;
    st.nx=nx;st.ny=ny;st.nz=nz;st.n=n;st.rx=rx;st.ry=ry;st.rz=rz;st.nred=nred;
    st.gridComplexCount=threeN;st.coeffComplexCount=sixNred;
    int dims[3],dist;
    dims[0]=toInt(nz,"Lanier nested nz");dims[1]=toInt(ny,"Lanier nested ny");dims[2]=toInt(nx,"Lanier nested nx");
    dist=toInt(n,"Lanier nested volume");
    if(dims[0]<0||dims[1]<0||dims[2]<0||dist<0){nestedReleaseNoFail();return -1;}
    size_t workSize=0;
    if(failCufft(cufftCreate(&st.plan),"cufftCreate(Lanier multizone zone plan)") ||
       failCufft(cufftSetAutoAllocation(st.plan,0),"cufftSetAutoAllocation(Lanier multizone zone plan)") ||
       failCufft(cufftMakePlanMany(st.plan,3,dims,nullptr,1,dist,nullptr,1,dist,CUFFT_Z2Z,3,&workSize),
                 "cufftMakePlanMany(Lanier multizone batch=3)")){nestedReleaseNoFail();return -1;}
    st.fftWorkSize=workSize;
    if(nestedEnsureSharedGrid(threeN)){nestedReleaseNoFail();return -1;}
    /* Include this newly created plan when rebinding the shared work area. */
    if(slot+1>g.nested_count)g.nested_count=slot+1;
    if(nestedEnsureSharedFftWork(workSize)){nestedReleaseNoFail();return -1;}
    if(g.d_nested_fft_work!=nullptr &&
       failCufft(cufftSetWorkArea(st.plan,g.d_nested_fft_work),
                 "cufftSetWorkArea(Lanier multizone zone plan)")){nestedReleaseNoFail();return -1;}
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&st.coeff),sixNred*sizeof(cuDoubleComplex)),
                "cudaMalloc(Lanier nested coefficients)")){nestedReleaseNoFail();return -1;}
    if(failCuda(cudaMemcpy(st.coeff,inverse6_reduced,sixNred*sizeof(cuDoubleComplex),cudaMemcpyHostToDevice),
                "upload Lanier nested coefficients")){nestedReleaseNoFail();return -1;}
    if(g.d_lanier_tmp==nullptr && failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_lanier_tmp),g.cfg.nrows*sizeof(cuDoubleComplex)),
                                           "cudaMalloc(Lanier nested compact scratch)")){nestedReleaseNoFail();return -1;}
    if(g.d_nested_tmp1==nullptr && failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_nested_tmp1),g.cfg.nrows*sizeof(cuDoubleComplex)),
                                            "cudaMalloc(Lanier nested input scratch)")){nestedReleaseNoFail();return -1;}
    if(g.d_nested_tmp2==nullptr && failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_nested_tmp2),g.cfg.nrows*sizeof(cuDoubleComplex)),
                                            "cudaMalloc(Lanier nested accumulation scratch)")){nestedReleaseNoFail();return -1;}
    st.initialized=true;
    g.nested_initialized=(g.nested_count>=2);
    updateExplicitPeak();return 0;
}

extern "C" int adda_cuda_lanier_nested_release(void)
{
    g_error[0]='\0';nestedReleaseNoFail();return 0;
}

extern "C" int adda_cuda_lanier_nested_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return nestedApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_nested_matvec_right(const void *src_id,const void *dst_id,int her,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return nestedMatvecRightDevice(src,dst,her,inprod);
}

extern "C" int adda_cuda_lanier_nested_matvec_congruence(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return nestedMatvecCongruenceDevice(src,dst,inprod);
}

extern "C" int adda_cuda_lanier_nested_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    if(nestedApplyDevice(src,g.d_lanier_tmp))return -1;
    const int threads=256;
    const unsigned int blocks=static_cast<unsigned int>((g.cfg.nrows+threads-1)/threads);
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    qmrIncrem01Kernel<<<blocks,threads>>>(dst,g.d_lanier_tmp,alpha,g.cfg.nrows);
    return launchChecked("Lanier nested solution axpy");
}
extern "C" int adda_cuda_lanier_schwarz_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schwarzApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_schwarz_matvec_right(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schwarzMatvecRightDevice(src,dst,inprod);
}

extern "C" int adda_cuda_lanier_schwarz_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    return schwarzAxpyDevice(dst,src,alpha);
}


extern "C" int adda_cuda_lanier_schwarz_reverse_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schwarzReverseApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_schwarz_reverse_matvec_right(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schwarzReverseMatvecRightDevice(src,dst,inprod);
}

extern "C" int adda_cuda_lanier_schwarz_reverse_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    return schwarzReverseAxpyDevice(dst,src,alpha);
}

extern "C" int adda_cuda_lanier_schur_set_omega(double omega)
{
    if(!(omega>=-1.0 && omega<=1.0)){
        setError("LANIER_MULTIZONE_SCHUR V2.1 omega must satisfy -1 <= omega <= 1");
        return -1;
    }
    g.schur_omega=omega;
    return 0;
}

extern "C" int adda_cuda_lanier_schur_prepare(void)
{
    g_error[0]='\0';
    return schurEnsureScratch();
}

extern "C" int adda_cuda_lanier_schur_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schurApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_schur_matvec_right(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schurMatvecRightDevice(src,dst,inprod);
}

extern "C" int adda_cuda_lanier_schur_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    return schurAxpyDevice(dst,src,alpha);
}

extern "C" int adda_cuda_lanier_schwarz_sym_apply(const void *src_id,const void *dst_id)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schwarzSymApplyDevice(src,dst);
}

extern "C" int adda_cuda_lanier_schwarz_sym_matvec_right(const void *src_id,const void *dst_id,double *inprod)
{
    g_error[0]='\0';
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    return schwarzSymMatvecRightDevice(src,dst,inprod);
}

extern "C" int adda_cuda_lanier_schwarz_sym_axpy(const void *dst_id,const void *src_id,double ar,double ai)
{
    g_error[0]='\0';
    cuDoubleComplex *dst=iterDeviceVector(dst_id);if(dst==nullptr)return -1;
    cuDoubleComplex *src=iterDeviceVector(src_id);if(src==nullptr)return -1;
    const cuDoubleComplex alpha=make_cuDoubleComplex(static_cast<AddaCudaReal>(ar),static_cast<AddaCudaReal>(ai));
    return schwarzSymAxpyDevice(dst,src,alpha);
}

extern "C" int adda_cuda_matvec_execute(const void *argvec, void *resultvec, int her,
                                         double *inprod, double *elapsed_ms)
{
    g_error[0] = '\0';
    if (!g.initialized || g.d_cc == nullptr) {
        setError("CUDA MatVec or cc_sqrt is not initialized");
        return -1;
    }
    if (argvec == nullptr || resultvec == nullptr) {
        setError("null argument/result vector passed to CUDA MatVec");
        return -1;
    }

    const size_t vectorBytes = g.cfg.nrows*sizeof(cuDoubleComplex);
    if (failCuda(cudaMemcpy(g.d_arg,argvec,vectorBytes,cudaMemcpyHostToDevice),
                 "upload MatVec argument")) return -1;
    if (matvecGpuCore(g.d_arg,g.d_result,her,inprod,elapsed_ms)) return -1;
    return failCuda(cudaMemcpy(resultvec,g.d_result,vectorBytes,cudaMemcpyDeviceToHost),
                    "download MatVec result");
}

extern "C" int adda_cuda_matvec_execute_gpu(const void *argvec_id, const void *resultvec_id, int her,
                                             double *inprod, double *elapsed_ms)
{
    g_error[0] = '\0';
    if (!g.initialized || g.d_cc == nullptr) {
        setError("CUDA MatVec or cc_sqrt is not initialized");
        return -1;
    }
    cuDoubleComplex *d_arg = iterDeviceVector(argvec_id);
    if (d_arg == nullptr) return -1;
    cuDoubleComplex *d_result = iterDeviceVector(resultvec_id);
    if (d_result == nullptr) return -1;
    if (d_arg == d_result) {
        setError("MatVec_GPU input and output vectors must not alias");
        return -1;
    }
    return matvecGpuCore(d_arg,d_result,her,inprod,elapsed_ms);
}

static int iterInitListCommon(const void * const *host_ids,size_t count)
{
    g_error[0] = '\0';
    if (!g.initialized || g.cublas == nullptr) {
        setError("CUDA backend is not initialized before iterative-solver initialization");
        return -1;
    }
    if (g.cfg.nrows > static_cast<size_t>(INT_MAX)) {
        setError("CUDA iterative solvers require nrows <= INT_MAX for cuBLAS");
        return -1;
    }
    if (host_ids == nullptr || count < 2 || count > static_cast<size_t>(Context::ITER_VECTOR_MAX)) {
        setError("invalid CUDA iterative vector list");
        return -1;
    }
    if (host_ids[0] == nullptr || host_ids[1] == nullptr) {
        setError("the first two CUDA iterative identities must be xvec and rvec");
        return -1;
    }
    for (size_t i=0;i<count;++i) {
        if (host_ids[i] == nullptr) { setError("null identity in CUDA iterative vector list"); return -1; }
        for (size_t j=0;j<i;++j) {
            if (host_ids[i] == host_ids[j]) { setError("CUDA iterative vector identities must be distinct"); return -1; }
        }
    }
    const size_t extra_count=count-2; /* x/r reuse d_arg/d_result */
    if (extra_count != g.iter_extra_capacity) {
        if (g.d_iter_extra) {
            if (failCuda(cudaFree(g.d_iter_extra),"cudaFree(previous iterative extra vectors)")) return -1;
        }
        g.d_iter_extra=nullptr;
        g.iter_extra_capacity=0;
        size_t total=0;
        if (!checkedMul(extra_count,g.cfg.nrows,total)) {
            setError("overflow while allocating CUDA iterative vectors");
            return -1;
        }
        if (total != 0 && failCuda(cudaMalloc(reinterpret_cast<void**>(&g.d_iter_extra),
                                               total*sizeof(cuDoubleComplex)),
                                   "cudaMalloc(exact iterative extra vectors)")) return -1;
        g.iter_extra_capacity=extra_count;
        updateExplicitPeak();
    }
    for (int i=0;i<Context::ITER_VECTOR_MAX;++i) { g.iter_host[i]=nullptr; g.iter_device[i]=nullptr; }
    g.iter_count=count;
    g.iter_host[0]=host_ids[0]; g.iter_device[0]=g.d_arg;
    g.iter_host[1]=host_ids[1]; g.iter_device[1]=g.d_result;
    for (size_t i=2;i<count;++i) {
        g.iter_host[i]=host_ids[i];
        g.iter_device[i]=g.d_iter_extra+(i-2)*g.cfg.nrows;
    }
    g.iter_initialized=true;
    return adda_cuda_iter_upload_all();
}

extern "C" int adda_cuda_iter_init_list(const void * const *host_ids,size_t count)
{
    return iterInitListCommon(host_ids,count);
}

extern "C" int adda_cuda_iter_init(const void *xvec, const void *rvec, const void *pvec,
                                    const void *vec1, const void *vec2, const void *vec3,
                                    const void *vec4, const void *vec5, const void *vec6,
                                    const void *vec7, const void *Avecbuffer)
{
    const void *raw[11]={xvec,rvec,pvec,vec1,vec2,vec3,vec4,vec5,vec6,vec7,Avecbuffer};
    if (xvec == nullptr || rvec == nullptr || pvec == nullptr || Avecbuffer == nullptr) {
        setError("xvec, rvec, pvec and Avecbuffer must be registered for CUDA iterative solvers");
        return -1;
    }
    const void *compact[11]; size_t count=0;
    compact[count++]=xvec; compact[count++]=rvec;
    for (size_t i=2;i<11;++i) if (raw[i]!=nullptr) compact[count++]=raw[i];
    return iterInitListCommon(compact,count);
}

extern "C" int adda_cuda_iter_upload_all(void)
{
    g_error[0] = '\0';
    if (!g.iter_initialized) { setError("CUDA iterative vectors are not initialized"); return -1; }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    for (size_t i=0; i<g.iter_count; ++i) {
        if (g.iter_host[i] == nullptr) continue;
        if (failCuda(cudaMemcpy(g.iter_device[i],g.iter_host[i],bytes,cudaMemcpyHostToDevice),
                     "upload iterative vector")) return -1;
    }
    return 0;
}

extern "C" int adda_cuda_iter_download_all(void)
{
    g_error[0] = '\0';
    if (!g.iter_initialized) { setError("CUDA iterative vectors are not initialized"); return -1; }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    for (size_t i=0; i<g.iter_count; ++i) {
        if (g.iter_host[i] == nullptr) continue;
        if (failCuda(cudaMemcpy(const_cast<void*>(g.iter_host[i]),g.iter_device[i],bytes,
                                cudaMemcpyDeviceToHost),"download iterative vector")) return -1;
    }
    return 0;
}

extern "C" int adda_cuda_iter_upload_one(const void *id)
{
    g_error[0] = '\0';
    if (!g.iter_initialized || id == nullptr) {
        setError("CUDA iterative vector is not initialized");
        return -1;
    }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    for (size_t i=0; i<g.iter_count; ++i) {
        if (g.iter_host[i] == id) {
            return failCuda(cudaMemcpy(g.iter_device[i],id,bytes,cudaMemcpyHostToDevice),
                            "upload one iterative vector");
        }
    }
    setError("unknown host vector passed to CUDA iterative upload");
    return -1;
}

extern "C" int adda_cuda_iter_download_one(const void *id)
{
    g_error[0] = '\0';
    if (!g.iter_initialized || id == nullptr) {
        setError("CUDA iterative vector is not initialized");
        return -1;
    }
    const size_t bytes=g.cfg.nrows*sizeof(cuDoubleComplex);
    for (size_t i=0; i<g.iter_count; ++i) {
        if (g.iter_host[i] == id) {
            return failCuda(cudaMemcpy(const_cast<void*>(id),g.iter_device[i],bytes,cudaMemcpyDeviceToHost),
                            "download one iterative vector");
        }
    }
    setError("unknown host vector passed to CUDA iterative download");
    return -1;
}

static int iterBlocks(unsigned int *blocks)
{
    const int threads=256;
    const size_t b=(g.cfg.nrows + static_cast<size_t>(threads)-1)/static_cast<size_t>(threads);
    if (b > static_cast<size_t>(UINT_MAX)) {
        setError("iterative vector is too large for CUDA launch grid");
        return -1;
    }
    *blocks=static_cast<unsigned int>(b);
    return 0;
}

static int iterNorm2(cuDoubleComplex *a,double *norm2,const char *what)
{
    if (norm2 == nullptr) return 0;
    return backendNorm2(a,g.cfg.nrows,norm2,what);
}

extern "C" int adda_cuda_iter_norm2(const void *a_id,double *norm2)
{
    g_error[0]='\0';
    if (norm2 == nullptr) { setError("null iterative norm result pointer"); return -1; }
    cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterative vector)");
}

extern "C" int adda_cuda_iter_release(void)
{
    g_error[0] = '\0';
    if (!g.initialized) {
        setError("CUDA backend is not initialized");
        return -1;
    }

    if (g.d_iter_extra) {
        if (failCuda(cudaFree(g.d_iter_extra),"cudaFree(iterative extra vectors)")) return -1;
        g.d_iter_extra=nullptr;
    }
    g.iter_extra_capacity=0;
    for (int i=0; i<Context::ITER_VECTOR_MAX; ++i) {
        g.iter_host[i]=nullptr;
        g.iter_device[i]=nullptr;
    }
    g.iter_count=0;
    g.iter_initialized=false;
    return 0;
}

extern "C" int adda_cuda_iter_dotu(const void *a_id,const void *b_id,double *out_re,double *out_im)
{
    g_error[0]='\0';
    if (out_re == nullptr || out_im == nullptr) { setError("null iterative dotu result pointer"); return -1; }
    cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    return backendDotu(a,b,g.cfg.nrows,out_re,out_im,
                       "cublasZdotu(FP64 mixed iterative)");
}

extern "C" int adda_cuda_iter_dotc(const void *a_id,const void *b_id,double *out_re,double *out_im)
{
    g_error[0]='\0';
    if (out_re == nullptr || out_im == nullptr) { setError("null iterative dotc result pointer"); return -1; }
    cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    /* ADDA nDotProd(a,b) = sum a*conj(b). cuBLAS dotc conjugates its first
     * operand, hence dotc(b,a) gives exactly conj(b)*a. */
    return backendDotc(b,a,g.cfg.nrows,out_re,out_im,
                       "cublasZdotc(FP64 mixed iterative)");
}

extern "C" int adda_cuda_iter_dotu_self_norm2(const void *a_id,double *out_re,double *out_im,double *norm2)
{
    g_error[0]='\0';
    if (out_re == nullptr || out_im == nullptr || norm2 == nullptr) {
        setError("null iterative dotu/norm result pointer"); return -1;
    }
    cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    return backendSelfDotuNorm2(a,g.cfg.nrows,out_re,out_im,norm2);
}

extern "C" int adda_cuda_iter_copy(const void *a_id,const void *b_id)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    iterCopyKernel<<<blocks,256>>>(a,b,g.cfg.nrows);
    return launchChecked("iterCopyKernel launch");
}

extern "C" int adda_cuda_iter_mult(const void *a_id,const void *b_id,double cr,double ci)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrMultKernel<<<blocks,256>>>(a,b,make_cuDoubleComplex(cr,ci),g.cfg.nrows);
    return launchChecked("iterMultKernel launch");
}

extern "C" int adda_cuda_iter_mult_self(const void *a_id,double cr,double ci)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrMultSelfKernel<<<blocks,256>>>(a,make_cuDoubleComplex(cr,ci),g.cfg.nrows);
    return launchChecked("iterMultSelfKernel launch");
}

extern "C" int adda_cuda_iter_mult_self_conj(const void *a_id,double c)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    iterMultSelfConjKernel<<<blocks,256>>>(a,c,g.cfg.nrows);
    return launchChecked("iterMultSelfConjKernel launch");
}

extern "C" int adda_cuda_iter_lincomb1(const void *a_id,const void *b_id,const void *c_id,
                                        double c1r,double c1i,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrLinComb1Kernel<<<blocks,256>>>(a,b,c,make_cuDoubleComplex(c1r,c1i),g.cfg.nrows);
    if (launchChecked("iterLinComb1Kernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterLinComb1)");
}

extern "C" int adda_cuda_iter_lincomb(const void *a_id,const void *b_id,const void *c_id,
                                       double c1r,double c1i,double c2r,double c2i,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrLinCombKernel<<<blocks,256>>>(a,b,c,make_cuDoubleComplex(c1r,c1i),make_cuDoubleComplex(c2r,c2i),g.cfg.nrows);
    if (launchChecked("iterLinCombKernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterLinComb)");
}

extern "C" int adda_cuda_iter_lincomb1_conj(const void *a_id,const void *b_id,const void *c_id,
                                             double c1r,double c1i,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    iterLinComb1ConjKernel<<<blocks,256>>>(a,b,c,make_cuDoubleComplex(c1r,c1i),g.cfg.nrows);
    if (launchChecked("iterLinComb1ConjKernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterLinComb1Conj)");
}

extern "C" int adda_cuda_iter_increm01(const void *a_id,const void *b_id,double cr,double ci,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrIncrem01Kernel<<<blocks,256>>>(a,b,make_cuDoubleComplex(cr,ci),g.cfg.nrows);
    if (launchChecked("iterIncrem01Kernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterIncrem01)");
}

extern "C" int adda_cuda_iter_increm10(const void *a_id,const void *b_id,double cr,double ci,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    iterIncrem10Kernel<<<blocks,256>>>(a,b,make_cuDoubleComplex(cr,ci),g.cfg.nrows);
    if (launchChecked("iterIncrem10Kernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterIncrem10)");
}

extern "C" int adda_cuda_iter_increm011(const void *a_id,const void *b_id,const void *c_id,
                                         double c1r,double c1i,double c2r,double c2i,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    iterIncrem011Kernel<<<blocks,256>>>(a,b,c,make_cuDoubleComplex(c1r,c1i),make_cuDoubleComplex(c2r,c2i),g.cfg.nrows);
    if (launchChecked("iterIncrem011Kernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterIncrem011)");
}

extern "C" int adda_cuda_iter_increm110(const void *a_id,const void *b_id,const void *c_id,
                                         double c1r,double c1i,double c2r,double c2i)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrIncrem110Kernel<<<blocks,256>>>(a,b,c,make_cuDoubleComplex(c1r,c1i),make_cuDoubleComplex(c2r,c2i),g.cfg.nrows);
    return launchChecked("iterIncrem110Kernel launch");
}

extern "C" int adda_cuda_iter_increm111(const void *a_id,const void *b_id,const void *c_id,
                                         double c1r,double c1i,double c2r,double c2i,double c3r,double c3i)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrIncrem111Kernel<<<blocks,256>>>(a,b,c,make_cuDoubleComplex(c1r,c1i),make_cuDoubleComplex(c2r,c2i),
                                      make_cuDoubleComplex(c3r,c3i),g.cfg.nrows);
    return launchChecked("iterIncrem111Kernel launch");
}

extern "C" int adda_cuda_iter_increm11_d_c(const void *a_id,const void *b_id,double c1,
                                             double c2r,double c2i,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    qmrIncrem11DCKernel<<<blocks,256>>>(a,b,c1,make_cuDoubleComplex(c2r,c2i),g.cfg.nrows);
    if (launchChecked("iterIncrem11DCKernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterIncrem11D_C)");
}

extern "C" int adda_cuda_iter_increm110_d_c_conj(const void *a_id,const void *b_id,const void *c_id,
                                                   double c1,double c2r,double c2i,double *norm2)
{
    g_error[0]='\0'; cuDoubleComplex *a=iterDeviceVector(a_id); if(!a)return -1;
    cuDoubleComplex *b=iterDeviceVector(b_id); if(!b)return -1;
    cuDoubleComplex *c=iterDeviceVector(c_id); if(!c)return -1;
    unsigned int blocks; if(iterBlocks(&blocks))return -1;
    iterIncrem110DCConjKernel<<<blocks,256>>>(a,b,c,c1,make_cuDoubleComplex(c2r,c2i),g.cfg.nrows);
    if (launchChecked("iterIncrem110DCConjKernel launch")) return -1;
    return iterNorm2(a,norm2,"cublasDznrm2(iterIncrem110D_C_Conj)");
}

/* Two-stage FP64 cross-section reduction, with C99 packed complex inputs. */
extern "C" int adda_cuda_cross_sections_reduce(const void *pvec,const void *einc,
                              const unsigned char *material,size_t ndip,
                              const double *coeffs,size_t nmat,
                              int mode,double *sum_out)
{
    g_error[0]='\0';
    if(!pvec || !sum_out || ndip==0 || (mode!=0 && mode!=1 && mode!=2) ||
       (mode==0 && (!coeffs || !material || nmat==0 || nmat>INT_MAX)) ||
       (mode!=0 && !einc) ||
       ndip>SIZE_MAX/(3*sizeof(cuDoubleComplex)) ||
       ndip>(static_cast<size_t>(UINT_MAX)*256u)) {
        setError("CUDA cross-section invalid mode, buffers, or vector length");return -1;
    }
    if(mode==0) {
        if(nmat>SIZE_MAX/(3*sizeof(double))){
            setError("CUDA cross-section material coefficients overflow");return -1;
        }
        for(size_t i=0;i<ndip;i++) {
            if(material[i]>=nmat){
                setError("CUDA cross-section contains invalid material index");return -1;
            }
        }
    }
    const size_t nblocks=(ndip+255)/256;
    const size_t bytes=3*ndip*sizeof(cuDoubleComplex);
    cuDoubleComplex *dp=nullptr,*de=nullptr;
    unsigned char *dm=nullptr;
    double *dc=nullptr,*dpartial=nullptr,*dresult=nullptr;
    int status=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&dp),bytes),
                "cross-section cudaMalloc(pvec)"))status=-1;
    if(!status && mode!=0 &&
       failCuda(cudaMalloc(reinterpret_cast<void**>(&de),bytes),
                "cross-section cudaMalloc(Einc)"))status=-1;
    if(!status && mode==0 &&
       (failCuda(cudaMalloc(reinterpret_cast<void**>(&dm),ndip),
                 "cross-section cudaMalloc(material)") ||
        failCuda(cudaMalloc(reinterpret_cast<void**>(&dc),3*nmat*sizeof(double)),
                 "cross-section cudaMalloc(coefficients)")))status=-1;
    if(!status &&
       (failCuda(cudaMalloc(reinterpret_cast<void**>(&dpartial),nblocks*sizeof(double)),
                 "cross-section cudaMalloc(partials)") ||
        failCuda(cudaMalloc(reinterpret_cast<void**>(&dresult),sizeof(double)),
                 "cross-section cudaMalloc(result)")))status=-1;
    if(!status && failCuda(cudaMemcpy(dp,pvec,bytes,cudaMemcpyHostToDevice),
                           "cross-section upload pvec"))status=-1;
    if(!status && mode!=0 &&
       failCuda(cudaMemcpy(de,einc,bytes,cudaMemcpyHostToDevice),
                "cross-section upload Einc"))status=-1;
    if(!status && mode==0 &&
       (failCuda(cudaMemcpy(dm,material,ndip,cudaMemcpyHostToDevice),
                 "cross-section upload material") ||
        failCuda(cudaMemcpy(dc,coeffs,3*nmat*sizeof(double),cudaMemcpyHostToDevice),
                 "cross-section upload coefficients")))status=-1;
    if(!status){
        crossSectionPartialKernel<<<static_cast<unsigned int>(nblocks),256>>>(
            dp,de,dm,dc,ndip,static_cast<int>(nmat),mode,dpartial);
        if(launchChecked("cross-section partial reduction"))status=-1;
    }
    if(!status){
        crossSectionFinishKernel<<<1,256>>>(dpartial,nblocks,dresult);
        if(launchChecked("cross-section final reduction") ||
           failCuda(cudaDeviceSynchronize(),"cross-section reduction synchronization"))
            status=-1;
    }
    if(!status && failCuda(cudaMemcpy(sum_out,dresult,sizeof(double),
                                    cudaMemcpyDeviceToHost),
                           "cross-section download result"))status=-1;
    if(dresult)cudaFree(dresult);
    if(dpartial)cudaFree(dpartial);
    if(dc)cudaFree(dc);
    if(dm)cudaFree(dm);
    if(de)cudaFree(de);
    if(dp)cudaFree(dp);
    return status;
}

/* C99-compatible GPU generation of nonlocal Gaussian interactions. */
extern "C" int adda_cuda_green_nloc_spatial(size_t nx,size_t ny,size_t nz,
                                   size_t bx,size_t by,size_t bz,
                                   double dsX,double dsY,double dsZ,
                                   double gridspace,double rp,int averaged,
                                   void *spatial_green_out)
{
    g_error[0]='\0';
    const double tol=1e-12*gridspace;
    if(!spatial_green_out || nx<2 || ny<2 || nz<2 ||
       (ny&1u) || (nz&1u) || bx==0 || by==0 || bz==0 ||
       bx>nx/2 || by>ny/2 || bz>nz/2 ||
       !std::isfinite(dsX) || !std::isfinite(dsY) ||
       !std::isfinite(dsZ) || !std::isfinite(gridspace) ||
       !std::isfinite(rp) || gridspace<=0 || rp<0 ||
       dsX<=0 || dsY<=0 || dsZ<=0 ||
       std::fabs(dsX-gridspace)>tol ||
       std::fabs(dsY-gridspace)>tol ||
       std::fabs(dsZ-gridspace)>tol ||
       (averaged!=0 && averaged!=1)) {
        setError("Nonlocal Green CUDA requires cubic voxels, even y/z grid, valid Rp and flags");
        return -1;
    }
    size_t n=0,bytes=0;
    if(!checkedMul(nx,ny/2,n) || !checkedMul(n,nz/2,n) ||
       n>(static_cast<size_t>(UINT_MAX)*256u) ||
       !checkedMul(n,6,n) ||
       !checkedMul(n,sizeof(cuDoubleComplex),bytes)) {
        setError("Nonlocal Green CUDA spatial buffer overflow");return -1;
    }
    cuDoubleComplex *d_spatial=nullptr;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spatial),bytes),
                "nonlocal Green cudaMalloc"))return -1;
    int rc=0;
    const size_t sites=n/6;
    const unsigned int blocks=static_cast<unsigned int>((sites+255)/256);
    greenNlocSpatialKernel<<<blocks,256>>>(d_spatial,nx,ny,nz,bx,by,bz,
                                           dsX,dsY,dsZ,gridspace,rp,averaged);
    if(launchChecked("nonlocal Green spatial kernel") ||
       failCuda(cudaDeviceSynchronize(),"nonlocal Green spatial sync"))
        rc=-1;
    if(!rc && failCuda(cudaMemcpy(spatial_green_out,d_spatial,bytes,
                                  cudaMemcpyDeviceToHost),
                       "nonlocal Green spatial download"))
        rc=-1;
    cudaFree(d_spatial);
    return rc;
}

/* Free-space point-dipole spatial interaction tensor, generated on GPU. */
extern "C" int adda_cuda_green_point_spatial(size_t nx,size_t ny,size_t nz,
                                    size_t bx,size_t by,size_t bz,
                                    double dsX,double dsY,double dsZ,
                                    double wave_num,void *spatial_green_out)
{
    g_error[0]='\0';
    if(!spatial_green_out || nx<2 || ny<2 || nz<2 ||
       (ny&1u) || (nz&1u) ||
       bx==0 || by==0 || bz==0 ||
       bx>nx/2 || by>ny/2 || bz>nz/2 ||
       !std::isfinite(dsX) || !std::isfinite(dsY) ||
       !std::isfinite(dsZ) || !std::isfinite(wave_num) ||
       dsX<=0 || dsY<=0 || dsZ<=0 || wave_num<=0) {
        setError("Green spatial point-dipole invalid dimensions or physical parameters");
        return -1;
    }
    size_t n=0,bytes=0;
    if(!checkedMul(nx,ny/2,n) || !checkedMul(n,nz/2,n) ||
       n>(static_cast<size_t>(UINT_MAX)*256u) ||
       !checkedMul(n,6,n) ||
       !checkedMul(n,sizeof(cuDoubleComplex),bytes)) {
        setError("Green spatial point-dipole count/bytes overflow");return -1;
    }
    cuDoubleComplex *d_spatial=nullptr;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spatial),bytes),
                "Green spatial cudaMalloc")) return -1;
    int rc=0;
    const size_t sites=n/6;
    const unsigned int blocks=static_cast<unsigned int>((sites+255)/256);
    greenPointSpatialKernel<<<blocks,256>>>(d_spatial,nx,ny,nz,bx,by,bz,
                                            dsX,dsY,dsZ,wave_num);
    if(launchChecked("Green spatial point-dipole kernel") ||
       failCuda(cudaDeviceSynchronize(),"Green spatial point-dipole sync"))
        rc=-1;
    if(!rc && failCuda(cudaMemcpy(spatial_green_out,d_spatial,bytes,
                                  cudaMemcpyDeviceToHost),"Green spatial download"))
        rc=-1;
    cudaFree(d_spatial);
    return rc;
}

/* One-device-workspace Green FFT with full y/z parity restoration.
 * The interaction tensor values themselves are computed by InterTerm_int()
 * in C99 and uploaded without changing any physical prescription. */
extern "C" int adda_cuda_green_fft_reduced(const void *spatial_green,
                          size_t nx,size_t ny,size_t nz,void *spectral_green)
{
    g_error[0]='\0';
    if(!spatial_green || !spectral_green || nx<2 || ny<2 || nz<2 ||
       (ny&1u) || (nz&1u) ||
       nx>static_cast<size_t>(INT_MAX) ||
       ny>static_cast<size_t>(INT_MAX) ||
       nz>static_cast<size_t>(INT_MAX)) {
        setError("Green CUDA FFT needs even y/z dimensions and valid buffers");return -1;
    }
    size_t n=0,inputCount=0,outputCount=0,bytes=0;
    if(!checkedMul(nx,ny,n) || !checkedMul(n,nz,n) ||
       !checkedMul(nx,ny/2,inputCount) ||
       !checkedMul(inputCount,nz/2,inputCount) ||
       !checkedMul(6,inputCount,inputCount) ||
       !checkedMul(nx,ny/2+1,outputCount) ||
       !checkedMul(outputCount,nz/2+1,outputCount) ||
       !checkedMul(6,outputCount,outputCount) ||
       !checkedMul(inputCount,sizeof(cuDoubleComplex),bytes) ||
       n>(static_cast<size_t>(UINT_MAX)*256u) ||
       outputCount/6>(static_cast<size_t>(UINT_MAX)*256u)) {
        setError("Green CUDA FFT buffer length or launch-grid overflow");return -1;
    }
    cuDoubleComplex *d_spatial=nullptr,*d_grid=nullptr,*d_spectral=nullptr;
    cufftHandle plan=0;
    int rc=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spatial),bytes),
                "Green cudaMalloc(spatial)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_grid),n*sizeof(cuDoubleComplex)),
                "Green cudaMalloc(full grid)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spectral),
                           outputCount*sizeof(cuDoubleComplex)),
                "Green cudaMalloc(spectral)"))rc=-1;
    if(!rc && failCuda(cudaMemcpy(d_spatial,spatial_green,bytes,cudaMemcpyHostToDevice),
                            "Green upload spatial tensor"))rc=-1;
    if(!rc && failCufft(cufftPlan3d(&plan,static_cast<int>(nz),
                                    static_cast<int>(ny),static_cast<int>(nx),
                                    CUFFT_Z2Z),"Green cufftPlan3d"))rc=-1;
    if(!rc){
        const unsigned int blocks=static_cast<unsigned int>((n+255)/256);
        const size_t outN=outputCount/6;
        const unsigned int outBlocks=static_cast<unsigned int>((outN+255)/256);
        for(int c=0;c<6;c++){
            greenExpandKernel<<<blocks,256>>>(d_spatial,d_grid,nx,ny,nz,c);
            if(launchChecked("Green spatial reflection kernel")){rc=-1;break;}
            if(failCufft(cufftExecZ2Z(plan,reinterpret_cast<cufftDoubleComplex*>(d_grid),
                                           reinterpret_cast<cufftDoubleComplex*>(d_grid),
                                           CUFFT_FORWARD),"Green cuFFT forward")){rc=-1;break;}
            greenExtractKernel<<<outBlocks,256>>>(d_grid,d_spectral,nx,ny,nz,c);
            if(launchChecked("Green spectral extract kernel")){rc=-1;break;}
        }
    }
    if(!rc && failCuda(cudaDeviceSynchronize(),"Green FFT synchronize"))rc=-1;
    if(!rc && failCuda(cudaMemcpy(spectral_green,d_spectral,
                                  outputCount*sizeof(cuDoubleComplex),
                                  cudaMemcpyDeviceToHost),"Green spectral download"))rc=-1;
    if(plan)cufftDestroy(plan);
    if(d_spectral)cudaFree(d_spectral);
    if(d_grid)cudaFree(d_grid);
    if(d_spatial)cudaFree(d_spatial);
    return rc;
}

/* Fused point-dipole interaction + six Green cuFFTs on resident GPU buffers.
 * The generated spatial tensor never traverses PCIe; the returned spectrum
 * retains exactly the reduced layout used by the original C99/FFTW code. */
extern "C" int adda_cuda_green_point_fft_reduced(size_t nx,size_t ny,size_t nz,
                          size_t bx,size_t by,size_t bz,
                          double dsX,double dsY,double dsZ,
                          double wave_num,void *spectral_green_out)
{
    g_error[0]='\0';
    if(!spectral_green_out || nx<2 || ny<2 || nz<2 ||
       (ny&1u) || (nz&1u) ||
       nx>static_cast<size_t>(INT_MAX) ||
       ny>static_cast<size_t>(INT_MAX) ||
       nz>static_cast<size_t>(INT_MAX) ||
       bx==0 || by==0 || bz==0 ||
       bx>nx/2 || by>ny/2 || bz>nz/2 ||
       !std::isfinite(dsX) || !std::isfinite(dsY) ||
       !std::isfinite(dsZ) || !std::isfinite(wave_num) ||
       dsX<=0 || dsY<=0 || dsZ<=0 || wave_num<=0) {
        setError("Fused Green CUDA invalid dimensions or physical parameters");
        return -1;
    }
    size_t fullSites=0,spatialSites=0,spectralSites=0;
    size_t spatialCount=0,spectralCount=0;
    size_t fullBytes=0,spatialBytes=0,spectralBytes=0;
    if(!checkedMul(nx,ny,fullSites) ||
       !checkedMul(fullSites,nz,fullSites) ||
       !checkedMul(nx,ny/2,spatialSites) ||
       !checkedMul(spatialSites,nz/2,spatialSites) ||
       !checkedMul(nx,ny/2+1,spectralSites) ||
       !checkedMul(spectralSites,nz/2+1,spectralSites) ||
       !checkedMul(spatialSites,6,spatialCount) ||
       !checkedMul(spectralSites,6,spectralCount) ||
       !checkedMul(fullSites,sizeof(cuDoubleComplex),fullBytes) ||
       !checkedMul(spatialCount,sizeof(cuDoubleComplex),spatialBytes) ||
       !checkedMul(spectralCount,sizeof(cuDoubleComplex),spectralBytes) ||
       fullSites>static_cast<size_t>(UINT_MAX)*256u ||
       spatialSites>static_cast<size_t>(UINT_MAX)*256u ||
       spectralSites>static_cast<size_t>(UINT_MAX)*256u) {
        setError("Fused Green CUDA workspace or launch-grid overflow");
        return -1;
    }
    cuDoubleComplex *d_spatial=nullptr,*d_grid=nullptr,*d_spectral=nullptr;
    cufftHandle plan=0;
    int rc=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spatial),spatialBytes),
                "fused Green cudaMalloc(spatial)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_grid),fullBytes),
                "fused Green cudaMalloc(FFT grid)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spectral),spectralBytes),
                "fused Green cudaMalloc(spectrum)"))rc=-1;
    if(!rc && failCufft(cufftPlan3d(&plan,static_cast<int>(nz),
                                    static_cast<int>(ny),static_cast<int>(nx),
                                    CUFFT_Z2Z),"fused Green cufftPlan3d"))rc=-1;
    if(!rc){
        const unsigned int spatialBlocks=
            static_cast<unsigned int>((spatialSites+255u)/256u);
        const unsigned int gridBlocks=
            static_cast<unsigned int>((fullSites+255u)/256u);
        const unsigned int extractBlocks=
            static_cast<unsigned int>((spectralSites+255u)/256u);
        greenPointSpatialKernel<<<spatialBlocks,256>>>(d_spatial,nx,ny,nz,
                                                       bx,by,bz,dsX,dsY,dsZ,
                                                       wave_num);
        if(launchChecked("fused Green spatial point-dipole"))rc=-1;
        for(int c=0;!rc && c<6;c++){
            greenExpandKernel<<<gridBlocks,256>>>(d_spatial,d_grid,nx,ny,nz,c);
            if(launchChecked("fused Green spatial reflection")){rc=-1;break;}
            if(failCufft(cufftExecZ2Z(plan,
                                      reinterpret_cast<cufftDoubleComplex*>(d_grid),
                                      reinterpret_cast<cufftDoubleComplex*>(d_grid),
                                      CUFFT_FORWARD),
                         "fused Green cuFFT forward")){rc=-1;break;}
            greenExtractKernel<<<extractBlocks,256>>>(d_grid,d_spectral,
                                                      nx,ny,nz,c);
            if(launchChecked("fused Green spectral extraction")){rc=-1;break;}
        }
    }
    if(!rc && failCuda(cudaDeviceSynchronize(),
                       "fused Green FFT synchronization"))rc=-1;
    if(!rc && failCuda(cudaMemcpy(spectral_green_out,d_spectral,spectralBytes,
                                  cudaMemcpyDeviceToHost),
                       "fused Green spectral download"))rc=-1;
    if(plan)cufftDestroy(plan);
    if(d_spectral)cudaFree(d_spectral);
    if(d_grid)cudaFree(d_grid);
    if(d_spatial)cudaFree(d_spatial);
    return rc;
}

/* NLOC/NLOC_AV all-device initialization; shares the tested FFT layout and
 * math with the corresponding two-step nonlocal CUDA route. */
extern "C" int adda_cuda_green_nloc_fft_reduced(size_t nx,size_t ny,size_t nz,
                          size_t bx,size_t by,size_t bz,
                          double dsX,double dsY,double dsZ,
                          double gridspace,double rp,int averaged,void *spectral_green_out)
{
    g_error[0]='\0';
    if(!spectral_green_out || nx<2 || ny<2 || nz<2 ||
       (ny&1u) || (nz&1u) ||
       nx>static_cast<size_t>(INT_MAX) ||
       ny>static_cast<size_t>(INT_MAX) ||
       nz>static_cast<size_t>(INT_MAX) ||
       bx==0 || by==0 || bz==0 ||
       bx>nx/2 || by>ny/2 || bz>nz/2 ||
       !std::isfinite(dsX) || !std::isfinite(dsY) ||
       !std::isfinite(dsZ) || !std::isfinite(gridspace) ||
       dsX<=0 || dsY<=0 || dsZ<=0 || gridspace<=0 ||
       !std::isfinite(rp) || rp<0 || (averaged!=0 && averaged!=1) ||
       std::fabs(dsX-gridspace)>1e-12*gridspace ||
       std::fabs(dsY-gridspace)>1e-12*gridspace ||
       std::fabs(dsZ-gridspace)>1e-12*gridspace) {
        setError("Fused nonlocal Green CUDA invalid dimensions or physical parameters");
        return -1;
    }
    size_t fullSites=0,spatialSites=0,spectralSites=0;
    size_t spatialCount=0,spectralCount=0;
    size_t fullBytes=0,spatialBytes=0,spectralBytes=0;
    if(!checkedMul(nx,ny,fullSites) ||
       !checkedMul(fullSites,nz,fullSites) ||
       !checkedMul(nx,ny/2,spatialSites) ||
       !checkedMul(spatialSites,nz/2,spatialSites) ||
       !checkedMul(nx,ny/2+1,spectralSites) ||
       !checkedMul(spectralSites,nz/2+1,spectralSites) ||
       !checkedMul(spatialSites,6,spatialCount) ||
       !checkedMul(spectralSites,6,spectralCount) ||
       !checkedMul(fullSites,sizeof(cuDoubleComplex),fullBytes) ||
       !checkedMul(spatialCount,sizeof(cuDoubleComplex),spatialBytes) ||
       !checkedMul(spectralCount,sizeof(cuDoubleComplex),spectralBytes) ||
       fullSites>static_cast<size_t>(UINT_MAX)*256u ||
       spatialSites>static_cast<size_t>(UINT_MAX)*256u ||
       spectralSites>static_cast<size_t>(UINT_MAX)*256u) {
        setError("Fused nonlocal Green CUDA workspace or launch-grid overflow");
        return -1;
    }
    cuDoubleComplex *d_spatial=nullptr,*d_grid=nullptr,*d_spectral=nullptr;
    cufftHandle plan=0;
    int rc=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spatial),spatialBytes),
                "fused nonlocal Green cudaMalloc(spatial)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_grid),fullBytes),
                "fused nonlocal Green cudaMalloc(FFT grid)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_spectral),spectralBytes),
                "fused nonlocal Green cudaMalloc(spectrum)"))rc=-1;
    if(!rc && failCufft(cufftPlan3d(&plan,static_cast<int>(nz),
                                    static_cast<int>(ny),static_cast<int>(nx),
                                    CUFFT_Z2Z),"fused nonlocal Green cufftPlan3d"))rc=-1;
    if(!rc){
        const unsigned int spatialBlocks=
            static_cast<unsigned int>((spatialSites+255u)/256u);
        const unsigned int gridBlocks=
            static_cast<unsigned int>((fullSites+255u)/256u);
        const unsigned int extractBlocks=
            static_cast<unsigned int>((spectralSites+255u)/256u);
        greenNlocSpatialKernel<<<spatialBlocks,256>>>(d_spatial,nx,ny,nz,
                                                       bx,by,bz,dsX,dsY,dsZ,
                                                       gridspace,rp,averaged);
        if(launchChecked("fused nonlocal Green spatial"))rc=-1;
        for(int c=0;!rc && c<6;c++){
            greenExpandKernel<<<gridBlocks,256>>>(d_spatial,d_grid,nx,ny,nz,c);
            if(launchChecked("fused nonlocal Green spatial reflection")){rc=-1;break;}
            if(failCufft(cufftExecZ2Z(plan,
                                      reinterpret_cast<cufftDoubleComplex*>(d_grid),
                                      reinterpret_cast<cufftDoubleComplex*>(d_grid),
                                      CUFFT_FORWARD),
                         "fused nonlocal Green cuFFT forward")){rc=-1;break;}
            greenExtractKernel<<<extractBlocks,256>>>(d_grid,d_spectral,
                                                      nx,ny,nz,c);
            if(launchChecked("fused nonlocal Green spectral extraction")){rc=-1;break;}
        }
    }
    if(!rc && failCuda(cudaDeviceSynchronize(),
                       "fused nonlocal Green FFT synchronization"))rc=-1;
    if(!rc && failCuda(cudaMemcpy(spectral_green_out,d_spectral,spectralBytes,
                                  cudaMemcpyDeviceToHost),
                       "fused nonlocal Green spectral download"))rc=-1;
    if(plan)cufftDestroy(plan);
    if(d_spectral)cudaFree(d_spectral);
    if(d_grid)cudaFree(d_grid);
    if(d_spatial)cudaFree(d_spatial);
    return rc;
}

/* Standard non-surface plane-wave illumination via a CUDA kernel.
 * The caller's C99 complex storage is passed as packed opaque bytes. */
extern "C" int adda_cuda_incident_plane_wave(const double *coords_xyz,size_t ndip,
                               const double *center,const double *prop,
                               const double *pol,double wave_num,void *out_xyz_complex)
{
    g_error[0]='\0';
    if(!g.initialized){setError("CUDA illumination requires initialized MatVec");return -1;}
    if(!coords_xyz || !center || !prop || !pol || !out_xyz_complex || !ndip ||
       ndip>SIZE_MAX/(3*sizeof(double)) ||
       ndip>SIZE_MAX/(3*sizeof(cuDoubleComplex)) ||
       ndip>(static_cast<size_t>(UINT_MAX)*256u)){
        setError("CUDA illumination invalid input or vector size");return -1;
    }
    if(!std::isfinite(wave_num)){setError("CUDA illumination wave number is non-finite");return -1;}
    for(int c=0;c<3;c++){
        if(!std::isfinite(center[c]) || !std::isfinite(prop[c]) ||
           !std::isfinite(pol[c])){
            setError("CUDA illumination expects finite center/direction/polarization");return -1;
        }
    }
    double *d_coords=nullptr;
    cuDoubleComplex *d_out=nullptr;
    int status=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_coords),3*ndip*sizeof(double)),
                "cudaMalloc(illumination coordinates)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_out),3*ndip*sizeof(cuDoubleComplex)),
                "cudaMalloc(illumination output)"))status=-1;
    if(!status && failCuda(cudaMemcpy(d_coords,coords_xyz,3*ndip*sizeof(double),
                                     cudaMemcpyHostToDevice),
                           "cudaMemcpy(illumination coordinates)"))status=-1;
    if(!status){
        const unsigned int blocks=static_cast<unsigned int>((ndip+255)/256);
        incidentPlaneKernel<<<blocks,256>>>(d_coords,ndip,
                                            center[0],center[1],center[2],
                                            prop[0],prop[1],prop[2],
                                            pol[0],pol[1],pol[2],wave_num,d_out);
        if(launchChecked("incident plane-wave kernel") ||
           failCuda(cudaDeviceSynchronize(),"incident plane-wave sync"))status=-1;
    }
    if(!status && failCuda(cudaMemcpy(out_xyz_complex,d_out,
                                     3*ndip*sizeof(cuDoubleComplex),cudaMemcpyDeviceToHost),
                           "cudaMemcpy(illumination output)"))status=-1;
    if(d_out) cudaFree(d_out);
    if(d_coords) cudaFree(d_coords);
    return status;
}

/* Two-stage CUDA far-field summation. Persistent pvec/position are snapshots:
 * they remain valid even after the caller changes its host arrays. */
extern "C" int adda_cuda_farfield_begin(const void *pvec,const unsigned short *position,size_t ndip)
{
    g_error[0]='\0';
    if (!g.initialized) { setError("farfield begin requires an initialized CUDA MatVec backend"); return -1; }
    if (pvec==nullptr || position==nullptr || ndip==0) {
        setError("farfield begin requires non-null pvec/position and ndip>0"); return -1;
    }
    if (ndip>SIZE_MAX/(3*sizeof(cuDoubleComplex))) {
        setError("farfield begin dipole buffer byte count overflows size_t"); return -1;
    }
    farfieldReleaseNoFail();
    ff.ndip=ndip;
    size_t groupCount=1+(ndip-1)/FARFIELD_THREADS;
    if (groupCount>FARFIELD_MAX_GROUPS) groupCount=FARFIELD_MAX_GROUPS;
    ff.groups=static_cast<unsigned int>(groupCount);
#define FF_ALLOC(ptr,count,type,label) \
    do { if (failCuda(cudaMalloc(reinterpret_cast<void**>(&(ptr)),(count)*sizeof(type)),label)) { farfieldReleaseNoFail(); return -1; } } while(0)
    FF_ALLOC(ff.d_pvec,3*ndip,cuDoubleComplex,"farfield cudaMalloc(pvec)");
    FF_ALLOC(ff.d_position,3*ndip,unsigned short,"farfield cudaMalloc(position)");
    FF_ALLOC(ff.d_directions,3*FARFIELD_ANGLES_PER_TILE,double,"farfield cudaMalloc(directions)");
    FF_ALLOC(ff.d_partials,3*FARFIELD_ANGLES_PER_TILE*FARFIELD_MAX_GROUPS,
             cuDoubleComplex,"farfield cudaMalloc(partial sums)");
    FF_ALLOC(ff.d_output,3*FARFIELD_ANGLES_PER_TILE,cuDoubleComplex,
             "farfield cudaMalloc(output tile)");
#undef FF_ALLOC
    if (failCuda(cudaMemcpy(ff.d_pvec,pvec,3*ndip*sizeof(cuDoubleComplex),
                            cudaMemcpyHostToDevice),"farfield upload(pvec)") ||
        failCuda(cudaMemcpy(ff.d_position,position,3*ndip*sizeof(unsigned short),
                            cudaMemcpyHostToDevice),"farfield upload(position)")) {
        farfieldReleaseNoFail(); return -1;
    }
    ff.initialized=true;
    updateExplicitPeak();
    return 0;
}

extern "C" int adda_cuda_farfield_eval(const double *directions_xyz,size_t count,
                            const double *kd_xyz,const double *origin_xyz,
                            double wave_num,int igt_so,void *out_xyz_complex)
{
    g_error[0]='\0';
    if (!ff.initialized) { setError("farfield eval called before successful begin"); return -1; }
    if (kd_xyz==nullptr || origin_xyz==nullptr ||
        (count && (directions_xyz==nullptr || out_xyz_complex==nullptr))) {
        setError("farfield eval received null parameters"); return -1;
    }
    if (!std::isfinite(wave_num) || !std::isfinite(kd_xyz[0]) ||
        !std::isfinite(kd_xyz[1]) || !std::isfinite(kd_xyz[2]) ||
        !std::isfinite(origin_xyz[0]) || !std::isfinite(origin_xyz[1]) ||
        !std::isfinite(origin_xyz[2])) {
        setError("farfield eval requires finite wave number, kd and origin"); return -1;
    }
    if (count>SIZE_MAX/(3*sizeof(cuDoubleComplex))) {
        setError("farfield eval output buffer byte count overflows size_t"); return -1;
    }
    /* The temporary GPU allocation is independent of count, with 32 angles
     * and at most 256 dipole groups at any instant. */
    for (size_t offset=0;offset<count;) {
        const size_t available=count-offset;
        const size_t batch=available<FARFIELD_ANGLES_PER_TILE ?
                           available : FARFIELD_ANGLES_PER_TILE;
        for (size_t j=0;j<3*batch;j++) {
            if (!std::isfinite(directions_xyz[3*offset+j])) {
                setError("farfield eval requires finite direction components"); return -1;
            }
        }
        if (failCuda(cudaMemcpy(ff.d_directions,directions_xyz+3*offset,
                                3*batch*sizeof(double),cudaMemcpyHostToDevice),
                     "farfield upload(directions tile)")) return -1;
        farfieldPartialsKernel<<<dim3(ff.groups,static_cast<unsigned int>(batch)),
                                 FARFIELD_THREADS>>>(ff.d_pvec,ff.d_position,ff.ndip,
                                    ff.d_directions,
                                    static_cast<AddaCudaReal>(kd_xyz[0]),
                                    static_cast<AddaCudaReal>(kd_xyz[1]),
                                    static_cast<AddaCudaReal>(kd_xyz[2]),ff.d_partials);
        if (launchChecked("farfield phase-1 launch")) return -1;
        farfieldFinishKernel<<<static_cast<unsigned int>(batch),FARFIELD_THREADS>>>(
                                    ff.d_partials,ff.groups,ff.d_directions,
                                    static_cast<AddaCudaReal>(kd_xyz[0]),
                                    static_cast<AddaCudaReal>(kd_xyz[1]),
                                    static_cast<AddaCudaReal>(kd_xyz[2]),
                                    static_cast<AddaCudaReal>(origin_xyz[0]),
                                    static_cast<AddaCudaReal>(origin_xyz[1]),
                                    static_cast<AddaCudaReal>(origin_xyz[2]),
                                    static_cast<AddaCudaReal>(wave_num),igt_so,ff.d_output);
        if (launchChecked("farfield phase-2 launch")) return -1;

        if (failCuda(cudaDeviceSynchronize(),"farfield CUDA reduction synchronization")) return -1;
        unsigned char *dst=static_cast<unsigned char*>(out_xyz_complex)+
                           (3*offset)*sizeof(cuDoubleComplex);
        if (failCuda(cudaMemcpy(dst,ff.d_output,3*batch*sizeof(cuDoubleComplex),
                                cudaMemcpyDeviceToHost),"farfield download(output tile)")) return -1;
        offset+=batch;
    }
    return 0;
}

extern "C" void adda_cuda_farfield_end(void)
{
    g_error[0]='\0';
    farfieldReleaseNoFail();
}


/* Exact O(N^2) Frp_mat GPU backend. This C ABI is shared unchanged by the
 * split kernels DLL and the monolithic NVCC backend, including ADDA_SINGLE.
 * Only the numerical input vectors use the selected float/double precision;
 * physical coordinates, per-voxel forces and both reductions are FP64. */
extern "C" int adda_cuda_radiation_force(const void *pvec,const void *einc,
                                         const double *coords_xyz,size_t ndip,
                                         double wave_num,const double *prop_xyz,
                                         double *frp_xyz,double finc_tot_xyz[3],
                                         double fsca_tot_xyz[3])
{
    g_error[0]='\0';
    if(!finc_tot_xyz || !fsca_tot_xyz || !prop_xyz ||
       (ndip && (!pvec || !einc || !coords_xyz))){
        setError("CUDA radiation force received null required input/output");return -1;
    }
    if(!std::isfinite(wave_num) || !std::isfinite(prop_xyz[0]) ||
       !std::isfinite(prop_xyz[1]) || !std::isfinite(prop_xyz[2])){
        setError("CUDA radiation force wave number/direction must be finite");return -1;
    }
    if(ndip>static_cast<size_t>(INT_MAX) ||
       ndip>SIZE_MAX/(6*sizeof(double)) ||
       ndip>SIZE_MAX/(3*sizeof(cuDoubleComplex))){
        setError("CUDA radiation force size overflow or too many dipole blocks");return -1;
    }
    if(ndip==0){
        for(int c=0;c<3;c++)finc_tot_xyz[c]=fsca_tot_xyz[c]=0.0;
        return 0;
    }
    const size_t complex_bytes=3*ndip*sizeof(cuDoubleComplex);
    const size_t coord_bytes=3*ndip*sizeof(double);
    const size_t partial_bytes=6*ndip*sizeof(double);
    cuDoubleComplex *dp=nullptr,*de=nullptr;
    double *dc=nullptr,*dper=nullptr,*dfrp=nullptr,*dtot=nullptr;
    int status=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&dp),complex_bytes),
                "radiation force cudaMalloc(pvec)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&de),complex_bytes),
                "radiation force cudaMalloc(Einc)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&dc),coord_bytes),
                "radiation force cudaMalloc(coordinates)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&dper),partial_bytes),
                "radiation force cudaMalloc(Finc/Fsca per dipole)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&dtot),6*sizeof(double)),
                "radiation force cudaMalloc(total force)"))status=-1;
    if(!status && frp_xyz &&
       failCuda(cudaMalloc(reinterpret_cast<void**>(&dfrp),coord_bytes),
                "radiation force cudaMalloc(force per dipole)"))status=-1;
    if(!status &&
       (failCuda(cudaMemcpy(dp,pvec,complex_bytes,cudaMemcpyHostToDevice),
                 "radiation force upload(pvec)") ||
        failCuda(cudaMemcpy(de,einc,complex_bytes,cudaMemcpyHostToDevice),
                 "radiation force upload(Einc)") ||
        failCuda(cudaMemcpy(dc,coords_xyz,coord_bytes,cudaMemcpyHostToDevice),
                 "radiation force upload(coordinates)")))status=-1;
    if(!status){
        radiationForcePairsKernel<<<static_cast<unsigned int>(ndip),256>>>(
            dp,de,dc,ndip,wave_num,prop_xyz[0],prop_xyz[1],prop_xyz[2],dper,dfrp);
        if(launchChecked("radiation force pairwise GPU kernel"))status=-1;
    }
    if(!status){
        radiationForceFinishKernel<<<1,256>>>(dper,ndip,dtot);
        if(launchChecked("radiation force final GPU reduction") ||
           failCuda(cudaDeviceSynchronize(),"radiation force CUDA synchronization"))status=-1;
    }
    double totals[6]={0.0,0.0,0.0,0.0,0.0,0.0};
    if(!status &&
       failCuda(cudaMemcpy(totals,dtot,6*sizeof(double),cudaMemcpyDeviceToHost),
                "radiation force download(Finc/Fsca totals)"))status=-1;
    if(!status && frp_xyz &&
       failCuda(cudaMemcpy(frp_xyz,dfrp,coord_bytes,cudaMemcpyDeviceToHost),
                "radiation force download(Frp)"))status=-1;
    if(!status){
        for(int c=0;c<3;c++){
            finc_tot_xyz[c]=totals[c];
            fsca_tot_xyz[c]=totals[3+c];
        }
    }
    if(dtot)cudaFree(dtot);
    if(dfrp)cudaFree(dfrp);
    if(dper)cudaFree(dper);
    if(dc)cudaFree(dc);
    if(de)cudaFree(de);
    if(dp)cudaFree(dp);
    return status;
}

/* Optional Gaussian beam illumination (L-minus, Davis-3, Barton-5).
 * Matches GenerateB.c:514-578, computing every complex intermediate in FP64.
 * No requirement to initialize MatVec: all allocations are call-local. */
extern "C" int adda_cuda_incident_gaussian_beam(
    const double *coords_xyz,size_t ndip,const double *beam_center_xyz,
    const double *prop_xyz,const double *ex_xyz,const double *ey_xyz,
    double wave_num,double scale_x,double scale_z,double s,int model,
    void *out_xyz_complex)
{
    g_error[0]='\0';
    if(model!=1 && model!=3 && model!=5){
        setError("CUDA Gaussian beam requires model=1 (L-), 3 (Davis3), or 5 (Barton5)");
        return -1;
    }
    if(!beam_center_xyz || !prop_xyz || !ex_xyz || !ey_xyz ||
       (ndip && (!coords_xyz || !out_xyz_complex))){
        setError("CUDA Gaussian beam received null required input/output");
        return -1;
    }
    if(!std::isfinite(wave_num) || !std::isfinite(scale_x) ||
       !std::isfinite(scale_z) || !std::isfinite(s) || scale_z==0.0){
        setError("CUDA Gaussian beam requires finite parameters and nonzero scale_z");
        return -1;
    }
    for(int c=0;c<3;c++){
        if(!std::isfinite(beam_center_xyz[c]) || !std::isfinite(prop_xyz[c]) ||
           !std::isfinite(ex_xyz[c]) || !std::isfinite(ey_xyz[c])){
            setError("CUDA Gaussian beam requires finite beam vectors");
            return -1;
        }
    }
    if(ndip>SIZE_MAX/(3*sizeof(double)) ||
       ndip>SIZE_MAX/(3*sizeof(cuDoubleComplex)) ||
       ndip>static_cast<size_t>(INT_MAX)*256u){
        setError("CUDA Gaussian beam coordinate/output size or launch grid overflow");
        return -1;
    }
    if(ndip==0)return 0;
    const size_t coord_bytes=3*ndip*sizeof(double);
    const size_t output_bytes=3*ndip*sizeof(cuDoubleComplex);
    /* Parameter packing is internal to this CUDA entry point; the frontend
     * sees only the exact C99 ABI with individual double-array arguments. */
    double params[16]={
        beam_center_xyz[0],beam_center_xyz[1],beam_center_xyz[2],
        prop_xyz[0],prop_xyz[1],prop_xyz[2],
        ex_xyz[0],ex_xyz[1],ex_xyz[2],
        ey_xyz[0],ey_xyz[1],ey_xyz[2],
        wave_num,scale_x,scale_z,s
    };
    double *d_coords=nullptr,*d_params=nullptr;
    cuDoubleComplex *d_out=nullptr;
    int status=0;
    if(failCuda(cudaMalloc(reinterpret_cast<void**>(&d_coords),coord_bytes),
                "cudaMalloc(Gaussian illumination coordinates)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_params),sizeof(params)),
                "cudaMalloc(Gaussian illumination parameters)") ||
       failCuda(cudaMalloc(reinterpret_cast<void**>(&d_out),output_bytes),
                "cudaMalloc(Gaussian illumination output)"))status=-1;
    if(!status &&
       (failCuda(cudaMemcpy(d_coords,coords_xyz,coord_bytes,cudaMemcpyHostToDevice),
                 "cudaMemcpy(Gaussian illumination coordinates H2D)") ||
        failCuda(cudaMemcpy(d_params,params,sizeof(params),cudaMemcpyHostToDevice),
                 "cudaMemcpy(Gaussian illumination parameters H2D)")))status=-1;
    if(!status){
        const unsigned int blocks=static_cast<unsigned int>(1+(ndip-1)/256);
        incidentGaussianKernel<<<blocks,256>>>(d_coords,ndip,d_params,model,d_out);
        if(launchChecked("Gaussian illumination kernel launch") ||
           failCuda(cudaDeviceSynchronize(),"Gaussian illumination kernel synchronize"))
            status=-1;
    }
    if(!status && failCuda(cudaMemcpy(out_xyz_complex,d_out,output_bytes,
                                      cudaMemcpyDeviceToHost),
                           "cudaMemcpy(Gaussian illumination output D2H)"))status=-1;
    if(d_out)cudaFree(d_out);
    if(d_params)cudaFree(d_params);
    if(d_coords)cudaFree(d_coords);
    return status;
}

extern "C" void adda_cuda_matvec_free(void)
{
    freeContext();
    g_error[0] = '\0';
}

extern "C" const char *adda_cuda_matvec_last_error(void)
{
    return g_error;
}
