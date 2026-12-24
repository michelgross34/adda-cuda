/* CUDA-only kernels for the split ADDA CUDA backend.
 * Host state, CUDA allocations, cuFFT/cuBLAS orchestration and the public ABI
 * live in wrappermatvec_backend.cpp.  This file is compiled only by nvcc.
 */
#include "cudamatvec_backend.h"
#include "kernel.h"
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <climits>
#include <stdint.h>

#ifdef ADDA_CUDA_SINGLE_BACKEND
#  define cuDoubleComplex cuFloatComplex
#  define make_cuDoubleComplex make_cuFloatComplex
typedef float AddaCudaReal;
#else
typedef double AddaCudaReal;
typedef cuDoubleComplex AddaCudaDoubleComplex;
#endif

/* Keep the wrapper ABI independent from CUDA's triple-chevron launch syntax.
 * The argument array is also the ABI used by the OpenCL launch backend. */
template <typename... Args>
static cudaError_t adda_gpu_launch(dim3 grid, dim3 block,
                                   const void *kernel, Args&&... args)
{
    void *parameters[] = {
        const_cast<void *>(static_cast<const void *>(&args))...
    };
    return cudaLaunchKernel(kernel, grid, block, parameters, 0, 0);
}

#define ADDA_GPU_LAUNCH_1D(kernel, grid, block, ...) \
    adda_gpu_launch(dim3((grid), 1, 1), dim3((block), 1, 1), \
                    reinterpret_cast<const void *>(kernel), __VA_ARGS__)

#define ADDA_GPU_LAUNCH_2D(kernel, grid_x, grid_y, block_x, block_y, ...) \
    adda_gpu_launch(dim3((grid_x), (grid_y), 1), dim3((block_x), (block_y), 1), \
                    reinterpret_cast<const void *>(kernel), __VA_ARGS__)

namespace {
#include "gpu_device_core.h"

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
}

/* Build one component of the full periodic Green tensor, including the exact
 * mirrored y/z symmetries used by fft.c's reduced initial Dmatrix transform.
 * Only one complex 3-D FFT workspace is required for all six components. */
/* Cross-section reductions stay GPU-resident until the final double scalar.
 * For the single backend, complex input is float but the sums use FP64 to
 * avoid overflow / cancellation loss from long float reductions. */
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

/* Point-dipole free-space Green dyadic. This is the device equivalent of
 * InterParams + InterTerm_core in interaction.c, not the FCD/IGT formula.
 * One thread fills all six symmetric components for a reduced-grid site. */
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

/* The standard non-surface plane wave is generated per dipole, independently
 * of Green/FFT, directly into C99-compatible packed complex triplets. */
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

extern "C" {
void adda_kernel_radiationForcePairs(unsigned int dipoles,unsigned int threads,
                                     const AddaCudaKernelComplex *pvec,
                                     const AddaCudaKernelComplex *einc,
                                     const double *coords_xyz,size_t ndip,
                                     double wave_num,
                                     double prop_x,double prop_y,double prop_z,
                                     double *per_j_six,double *frp_xyz)
{
    ADDA_GPU_LAUNCH_1D(radiationForcePairsKernel, dipoles, threads, pvec,einc,coords_xyz,ndip, wave_num,prop_x,prop_y,prop_z, per_j_six,frp_xyz);
}
void adda_kernel_radiationForceFinish(unsigned int threads,
                                      const double *per_j_six,size_t ndip,
                                      double *totals_six)
{
    ADDA_GPU_LAUNCH_1D(radiationForceFinishKernel, 1, threads, per_j_six,ndip,totals_six);
}
void adda_kernel_incidentPlane(unsigned int blocks,unsigned int threads,
                               const double *coords_xyz,size_t ndip,
                               double cx,double cy,double cz,
                               double px,double py,double pz,
                               double ex,double ey,double ez,double wave_num,
                               AddaCudaKernelComplex *out)
{
    ADDA_GPU_LAUNCH_1D(incidentPlaneKernel, blocks, threads, coords_xyz,ndip,cx,cy,cz, px,py,pz,ex,ey,ez,wave_num,out);
}
void adda_kernel_incidentGaussian(unsigned int blocks,unsigned int threads,
                                  const double *coords_xyz,size_t ndip,
                                  const double *params,int model,
                                  AddaCudaKernelComplex *out)
{
    ADDA_GPU_LAUNCH_1D(incidentGaussianKernel, blocks, threads, coords_xyz,ndip,params,model,out);
}
void adda_kernel_greenExpand(unsigned int blocks,unsigned int threads,
                             const AddaCudaKernelComplex *spatial,
                             AddaCudaKernelComplex *grid,
                             size_t nx,size_t ny,size_t nz,int component)
{
    ADDA_GPU_LAUNCH_1D(greenExpandKernel, blocks, threads, spatial,grid,nx,ny,nz,component);
}
void adda_kernel_greenExtract(unsigned int blocks,unsigned int threads,
                              const AddaCudaKernelComplex *grid,
                              AddaCudaKernelComplex *spectral,
                              size_t nx,size_t ny,size_t nz,int component)
{
    ADDA_GPU_LAUNCH_1D(greenExtractKernel, blocks, threads, grid,spectral,nx,ny,nz,component);
}
void adda_kernel_greenPointSpatial(unsigned int blocks,unsigned int threads,
                                   AddaCudaKernelComplex *spatial,
                                   size_t nx,size_t ny,size_t nz,
                                   size_t boxX,size_t boxY,size_t boxZ,
                                   double dsX,double dsY,double dsZ,double wave_num)
{
    ADDA_GPU_LAUNCH_1D(greenPointSpatialKernel, blocks, threads, spatial,nx,ny,nz,boxX,boxY,boxZ, dsX,dsY,dsZ,wave_num);
}
void adda_kernel_greenNlocSpatial(unsigned int blocks,unsigned int threads,
                                  AddaCudaKernelComplex *spatial,
                                  size_t nx,size_t ny,size_t nz,
                                  size_t boxX,size_t boxY,size_t boxZ,
                                  double dsX,double dsY,double dsZ,
                                  double gridspace,double gaussian_width,
                                  int averageH)
{
    ADDA_GPU_LAUNCH_1D(greenNlocSpatialKernel, blocks, threads, spatial,nx,ny,nz, boxX,boxY,boxZ,dsX,dsY,dsZ, gridspace,gaussian_width,averageH);
}
void adda_kernel_crossSectionPartial(unsigned int blocks,unsigned int threads,
                                     const AddaCudaKernelComplex *pvec,
                                     const AddaCudaKernelComplex *einc,
                                     const unsigned char *material,
                                     const double *coeffs,size_t ndip,
                                     int nmat,int mode,double *partials)
{
    ADDA_GPU_LAUNCH_1D(crossSectionPartialKernel, blocks, threads, pvec,einc,material,coeffs, ndip,nmat,mode,partials);
}
void adda_kernel_crossSectionFinish(unsigned int threads,
                                    const double *partials,size_t blocks,
                                    double *result)
{
    ADDA_GPU_LAUNCH_1D(crossSectionFinishKernel, 1, threads, partials,blocks,result);
}
void adda_kernel_scatterKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *grid, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t gridX, size_t gridY, size_t gridN, int her)
{
    ADDA_GPU_LAUNCH_1D(scatterKernel, dipBlocks, threads, arg, grid, material, position, cc, ndip, gridX, gridY, gridN, her);
}
void adda_kernel_spectralMultiplyKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *grid, const AddaCudaKernelComplex *gridR, const AddaCudaKernelComplex *D, const AddaCudaKernelComplex *R, size_t gridX, size_t gridY, size_t gridZ, size_t gridN, size_t DsizeY, size_t DsizeZ, size_t RsizeY, int reduced, int transposed, int surface)
{
    ADDA_GPU_LAUNCH_1D(spectralMultiplyKernel, dipBlocks, threads, grid, gridR, D, R, gridX, gridY, gridZ, gridN, DsizeY, DsizeZ, RsizeY, reduced, transposed, surface);
}
void adda_kernel_gatherKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *result, const AddaCudaKernelComplex *grid, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t gridX, size_t gridY, size_t gridN, int her)
{
    ADDA_GPU_LAUNCH_1D(gatherKernel, dipBlocks, threads, arg, result, grid, material, position, cc, ndip, gridX, gridY, gridN, her);
}
void adda_kernel_lanierBoxScatterKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *grid, const unsigned short *position, size_t ndip,size_t nx,size_t ny,size_t n)
{
    ADDA_GPU_LAUNCH_1D(lanierBoxScatterKernel, dipBlocks, threads, arg, grid, position, ndip, nx, ny, n);
}
void adda_kernel_lanierBoxGatherKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *grid, AddaCudaKernelComplex *out, const unsigned short *position, size_t ndip,size_t nx,size_t ny,size_t n)
{
    ADDA_GPU_LAUNCH_1D(lanierBoxGatherKernel, dipBlocks, threads, grid, out, position, ndip, nx, ny, n);
}
void adda_kernel_lanierFullBoxScatterKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *grid, const unsigned short *position, const unsigned char *material, const AddaCudaKernelComplex *cc, size_t ndip,size_t nx,size_t ny,size_t n,AddaCudaKernelReal sqrt_dipvol, int active_material,size_t x0,size_t y0,size_t z0)
{
    ADDA_GPU_LAUNCH_1D(lanierFullBoxScatterKernel, dipBlocks, threads, arg, grid, position, material, cc, ndip, nx, ny, n, sqrt_dipvol, active_material, x0, y0, z0);
}
void adda_kernel_lanierFullBoxGatherKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *grid, AddaCudaKernelComplex *out, const unsigned short *position, const unsigned char *material, const AddaCudaKernelComplex *cc, size_t ndip,size_t nx,size_t ny,size_t n,AddaCudaKernelReal sqrt_dipvol, int active_material,size_t x0,size_t y0,size_t z0)
{
    ADDA_GPU_LAUNCH_1D(lanierFullBoxGatherKernel, dipBlocks, threads, grid, out, position, material, cc, ndip, nx, ny, n, sqrt_dipvol, active_material, x0, y0, z0);
}
void adda_kernel_materialProjectionKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *v,const unsigned char *material, size_t ndip,int active_material)
{
    ADDA_GPU_LAUNCH_1D(materialProjectionKernel, dipBlocks, threads, v, material, ndip, active_material);
}
void adda_kernel_lanierReducedMultiplyKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *grid, const AddaCudaKernelComplex *coef, size_t nx,size_t ny,size_t nz,size_t n, size_t rx,size_t ry,size_t rz,size_t nred)
{
    ADDA_GPU_LAUNCH_1D(lanierReducedMultiplyKernel, dipBlocks, threads, grid, coef, nx, ny, nz, n, rx, ry, rz, nred);
}
void adda_kernel_scatterSliceKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *slice, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t boxX, size_t boxY, size_t sliceN, int her)
{
    ADDA_GPU_LAUNCH_1D(scatterSliceKernel, dipBlocks, threads, arg, slice, material, position, cc, ndip, boxX, boxY, sliceN, her);
}
void adda_kernel_sliceToPlaneBatchKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *slice, AddaCudaKernelComplex *plane, size_t kz0, size_t activeSlices, size_t boxX, size_t boxY, size_t gridX, size_t boxXY, size_t sliceN, size_t planeN)
{
    ADDA_GPU_LAUNCH_1D(sliceToPlaneBatchKernel, dipBlocks, threads, slice, plane, kz0, activeSlices, boxX, boxY, gridX, boxXY, sliceN, planeN);
}
void adda_kernel_spectralMultiplySliceBatchKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *plane, const AddaCudaKernelComplex *D, size_t kz0, size_t activeSlices, size_t gridX, size_t gridY, size_t gridZ, size_t planeN, size_t DsizeX, size_t DsizeY, size_t DsizeZ, int reduced, int transposed, int lowMemGreen)
{
    ADDA_GPU_LAUNCH_1D(spectralMultiplySliceBatchKernel, dipBlocks, threads, plane, D, kz0, activeSlices, gridX, gridY, gridZ, planeN, DsizeX, DsizeY, DsizeZ, reduced, transposed, lowMemGreen);
}
void adda_kernel_planeToSliceBatchKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *plane, AddaCudaKernelComplex *slice, size_t kz0, size_t activeSlices, size_t boxX, size_t gridX, size_t boxXY, size_t sliceN, size_t planeN)
{
    ADDA_GPU_LAUNCH_1D(planeToSliceBatchKernel, dipBlocks, threads, plane, slice, kz0, activeSlices, boxX, gridX, boxXY, sliceN, planeN);
}
void adda_kernel_gatherSliceKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *result, const AddaCudaKernelComplex *slice, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t boxX, size_t boxY, size_t sliceN, int her)
{
    ADDA_GPU_LAUNCH_1D(gatherSliceKernel, dipBlocks, threads, arg, result, slice, material, position, cc, ndip, boxX, boxY, sliceN, her);
}
void adda_kernel_qmrMultKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelComplex c, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrMultKernel, dipBlocks, threads, a, b, c, n);
}
void adda_kernel_qmrMultSelfKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, AddaCudaKernelComplex c, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrMultSelfKernel, dipBlocks, threads, a, c, n);
}
void adda_kernel_qmrLinComb1Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrLinComb1Kernel, dipBlocks, threads, a, b, c, c1, n);
}
void adda_kernel_qmrLinCombKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrLinCombKernel, dipBlocks, threads, a, b, c, c1, c2, n);
}
void adda_kernel_qmrIncrem110Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrIncrem110Kernel, dipBlocks, threads, a, b, c, c1, c2, n);
}
void adda_kernel_qmrIncrem111Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, AddaCudaKernelComplex c3, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrIncrem111Kernel, dipBlocks, threads, a, b, c, c1, c2, c3, n);
}
void adda_kernel_qmrIncrem01Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelComplex c, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrIncrem01Kernel, dipBlocks, threads, a, b, c, n);
}
void adda_kernel_qmrIncrem11DCKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelReal c1, AddaCudaKernelComplex c2, size_t n)
{
    ADDA_GPU_LAUNCH_1D(qmrIncrem11DCKernel, dipBlocks, threads, a, b, c1, c2, n);
}
void adda_kernel_iterCopyKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, size_t n)
{
    ADDA_GPU_LAUNCH_1D(iterCopyKernel, dipBlocks, threads, a, b, n);
}
void adda_kernel_iterIncrem10Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelComplex c, size_t n)
{
    ADDA_GPU_LAUNCH_1D(iterIncrem10Kernel, dipBlocks, threads, a, b, c, n);
}
void adda_kernel_iterIncrem011Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, size_t n)
{
    ADDA_GPU_LAUNCH_1D(iterIncrem011Kernel, dipBlocks, threads, a, b, c, c1, c2, n);
}
void adda_kernel_iterLinComb1ConjKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, size_t n)
{
    ADDA_GPU_LAUNCH_1D(iterLinComb1ConjKernel, dipBlocks, threads, a, b, c, c1, n);
}
void adda_kernel_iterIncrem110DCConjKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelReal c1, AddaCudaKernelComplex c2, size_t n)
{
    ADDA_GPU_LAUNCH_1D(iterIncrem110DCConjKernel, dipBlocks, threads, a, b, c, c1, c2, n);
}
void adda_kernel_iterMultSelfConjKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, AddaCudaKernelReal c, size_t n)
{
    ADDA_GPU_LAUNCH_1D(iterMultSelfConjKernel, dipBlocks, threads, a, c, n);
}
void adda_kernel_convertComplexF32ToF64Kernel(unsigned int dipBlocks, unsigned int threads, const cuFloatComplex *src, AddaCudaKernelDoubleComplex *dst, size_t n)
{
    ADDA_GPU_LAUNCH_1D(convertComplexF32ToF64Kernel, dipBlocks, threads, src, dst, n);
}
void adda_kernel_convertComplexPairF32ToF64Kernel(unsigned int dipBlocks, unsigned int threads, const cuFloatComplex *src_a, const cuFloatComplex *src_b, AddaCudaKernelDoubleComplex *dst_a, AddaCudaKernelDoubleComplex *dst_b, size_t n)
{
    ADDA_GPU_LAUNCH_1D(convertComplexPairF32ToF64Kernel, dipBlocks, threads, src_a, src_b, dst_a, dst_b, n);
}
void adda_kernel_farfield_partials(unsigned int groups,unsigned int angles,
                                   const AddaCudaKernelComplex *pvec,
                                   const unsigned short *position,size_t ndip,
                                   const double *directions_xyz,
                                   double kdX,double kdY,double kdZ,
                                   AddaCudaKernelComplex *partials)
{
    ADDA_GPU_LAUNCH_2D(farfieldPartialsKernel, groups, angles, 256, 1, pvec,position,ndip,directions_xyz, static_cast<AddaCudaReal>(kdX), static_cast<AddaCudaReal>(kdY), static_cast<AddaCudaReal>(kdZ),partials);
}
void adda_kernel_farfield_finish(unsigned int groups,unsigned int angles,
                                 const AddaCudaKernelComplex *partials,
                                 const double *directions_xyz,
                                 double kdX,double kdY,double kdZ,
                                 double originX,double originY,double originZ,
                                 double wave_num,int igt_so,
                                 AddaCudaKernelComplex *out_xyz_complex)
{
    ADDA_GPU_LAUNCH_1D(farfieldFinishKernel, angles, 256, partials,groups,directions_xyz, static_cast<AddaCudaReal>(kdX), static_cast<AddaCudaReal>(kdY), static_cast<AddaCudaReal>(kdZ), static_cast<AddaCudaReal>(originX), static_cast<AddaCudaReal>(originY), static_cast<AddaCudaReal>(originZ), static_cast<AddaCudaReal>(wave_num), igt_so,out_xyz_complex);
}
}
