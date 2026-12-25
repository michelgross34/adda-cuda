/* Common device source for ADDA's CUDA and OpenCL backends. */
#ifdef ADDA_GPU_OPENCL
# if defined(ADDA_GPU_SINGLE) || defined(ADDA_GPU_SINGLE_BACKEND)
typedef float2 cuDoubleComplex;
typedef float AddaCudaReal;
# else
typedef double2 cuDoubleComplex;
typedef double AddaCudaReal;
# endif
typedef float2 cuFloatComplex;
typedef double2 AddaCudaKernelDoubleComplex;
# define make_cuDoubleComplex(x,y) ((cuDoubleComplex)((x),(y)))
# define ADDA_GPU_INLINE static inline
# define ADDA_GPU_KERNEL __kernel
# define ADDA_GPU_GLOBAL __global
# define ADDA_GPU_INDEX_X get_global_id(0)
# ifdef SIZET_UINT
typedef uint AddaGpuCount;
# else
typedef ulong AddaGpuCount;
# endif
# ifndef ADDA_CUDA_SLICE_BATCH
#  define ADDA_CUDA_SLICE_BATCH 4
# endif
#else
# define ADDA_GPU_INLINE __host__ __device__ inline
# define ADDA_GPU_KERNEL __global__
# define ADDA_GPU_GLOBAL
# define ADDA_GPU_INDEX_X ((size_t)blockIdx.x * blockDim.x + threadIdx.x)
typedef size_t AddaGpuCount;
#endif

ADDA_GPU_INLINE cuDoubleComplex cmul(const cuDoubleComplex a, const cuDoubleComplex b)
{
    return make_cuDoubleComplex(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x);
}

ADDA_GPU_INLINE cuDoubleComplex cadd_hd(const cuDoubleComplex a, const cuDoubleComplex b)
{
    return make_cuDoubleComplex(a.x + b.x, a.y + b.y);
}

ADDA_GPU_INLINE cuDoubleComplex csub_hd(const cuDoubleComplex a, const cuDoubleComplex b)
{
    return make_cuDoubleComplex(a.x - b.x, a.y - b.y);
}

ADDA_GPU_INLINE cuDoubleComplex cscale_hd(const cuDoubleComplex a, const AddaCudaReal s)
{
    return make_cuDoubleComplex(a.x*s,a.y*s);
}

ADDA_GPU_INLINE cuDoubleComplex cdiv_hd(const cuDoubleComplex a, const cuDoubleComplex b)
{
    const AddaCudaReal den=b.x*b.x+b.y*b.y;
    return make_cuDoubleComplex((a.x*b.x+a.y*b.y)/den,
                                (a.y*b.x-a.x*b.y)/den);
}

ADDA_GPU_INLINE AddaCudaReal cabs2_hd(const cuDoubleComplex a)
{
    return a.x*a.x+a.y*a.y;
}

ADDA_GPU_INLINE cuDoubleComplex cneg_hd(const cuDoubleComplex a)
{
    return make_cuDoubleComplex(-a.x, -a.y);
}

ADDA_GPU_INLINE cuDoubleComplex cconj_hd(const cuDoubleComplex a)
{
    return make_cuDoubleComplex(a.x, -a.y);
}

ADDA_GPU_KERNEL void scatterKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *arg,
                              ADDA_GPU_GLOBAL cuDoubleComplex *grid,
                              ADDA_GPU_GLOBAL const unsigned char *material,
                              ADDA_GPU_GLOBAL const unsigned short *position,
                              ADDA_GPU_GLOBAL const cuDoubleComplex *cc,
                              AddaGpuCount ndip,
                              AddaGpuCount gridX,
                              AddaGpuCount gridY,
                              AddaGpuCount gridN,
                              int her)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i >= ndip) return;

    const size_t p = 3 * i;
    const size_t x = position[p];
    const size_t y = position[p + 1];
    const size_t z = position[p + 2];
    const size_t index = (z * gridY + y) * gridX + x;
    const size_t mat = material[i];

#pragma unroll
    for (int c = 0; c < 3; ++c) {
        cuDoubleComplex a = arg[p + ((size_t)(c))];
        if (her) a = cconj_hd(a);
        grid[((size_t)(c)) * gridN + index] =
            cmul(cc[3 * mat + ((size_t)(c))], a);
    }
}

ADDA_GPU_INLINE void symMatVec(const cuDoubleComplex f[6],
                                 const cuDoubleComplex x[3],
                                 cuDoubleComplex y[3])
{
    y[0] = cadd_hd(cadd_hd(cmul(f[0],x[0]), cmul(f[1],x[1])), cmul(f[2],x[2]));
    y[1] = cadd_hd(cadd_hd(cmul(f[1],x[0]), cmul(f[3],x[1])), cmul(f[4],x[2]));
    y[2] = cadd_hd(cadd_hd(cmul(f[2],x[0]), cmul(f[4],x[1])), cmul(f[5],x[2]));
}

ADDA_GPU_INLINE void reflMatVec(const cuDoubleComplex f[6],
                                  const cuDoubleComplex x[3],
                                  cuDoubleComplex y[3])
{
    y[0] = cadd_hd(cadd_hd(cmul(f[0],x[0]), cmul(f[1],x[1])), cmul(f[2],x[2]));
    y[1] = cadd_hd(cadd_hd(cmul(f[1],x[0]), cmul(f[3],x[1])), cmul(f[4],x[2]));
    y[2] = cadd_hd(cadd_hd(cneg_hd(cmul(f[2],x[0])), cneg_hd(cmul(f[4],x[1]))), cmul(f[5],x[2]));
}

ADDA_GPU_KERNEL void spectralMultiplyKernel(ADDA_GPU_GLOBAL cuDoubleComplex *grid,
                                       ADDA_GPU_GLOBAL const cuDoubleComplex *gridR,
                                       ADDA_GPU_GLOBAL const cuDoubleComplex *D,
                                       ADDA_GPU_GLOBAL const cuDoubleComplex *R,
                                       AddaGpuCount gridX,
                                       AddaGpuCount gridY,
                                       AddaGpuCount gridZ,
                                       AddaGpuCount gridN,
                                       AddaGpuCount DsizeY,
                                       AddaGpuCount DsizeZ,
                                       AddaGpuCount RsizeY,
                                       int reduced,
                                       int transposed,
                                       int surface)
{
    const size_t index = ADDA_GPU_INDEX_X;
    if (index >= gridN) return;

    const size_t x0 = index % gridX;
    const size_t yz = index / gridX;
    const size_t y0 = yz % gridY;
    const size_t z0 = yz / gridY;

    cuDoubleComplex xv[3], yv[3], f[6];
#pragma unroll
    for (int c=0; c<3; ++c) xv[c] = grid[((size_t)(c))*gridN + index];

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
    for (int k=0; k<6; ++k) f[k]=D[dbase + ((size_t)(k))];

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
        for (int c=0; c<3; ++c) xr[c] = gridR[((size_t)(c))*gridN + index];

        x=x0; y=y0; z=z0;
        if (transposed) {
            if (x>0) x=gridX-x;
            if (y>0) y=gridY-y;
        }
        else if (y>=RsizeY) y=gridY-y;

        const size_t rbase = 6 * ((x*gridZ + z)*RsizeY + y);
#pragma unroll
        for (int k=0; k<6; ++k) f[k]=R[rbase + ((size_t)(k))];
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
    for (int c=0; c<3; ++c) {
        grid[((size_t)(c))*gridN + index]=yv[c];
    }
}

ADDA_GPU_KERNEL void gatherKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *arg,
                             ADDA_GPU_GLOBAL cuDoubleComplex *result,
                             ADDA_GPU_GLOBAL const cuDoubleComplex *grid,
                             ADDA_GPU_GLOBAL const unsigned char *material,
                             ADDA_GPU_GLOBAL const unsigned short *position,
                             ADDA_GPU_GLOBAL const cuDoubleComplex *cc,
                             AddaGpuCount ndip,
                             AddaGpuCount gridX,
                             AddaGpuCount gridY,
                             AddaGpuCount gridN,
                             int her)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i >= ndip) return;

    const size_t p = 3 * i;
    const size_t x = position[p];
    const size_t y = position[p + 1];
    const size_t z = position[p + 2];
    const size_t index = (z * gridY + y) * gridX + x;
    const size_t mat = material[i];

#pragma unroll
    for (int c=0; c<3; ++c) {
        cuDoubleComplex a = arg[p + ((size_t)(c))];
        if (her) a = cconj_hd(a);
        cuDoubleComplex r = cadd_hd(a,
            cmul(cc[3*mat + ((size_t)(c))],
                 grid[((size_t)(c))*gridN + index]));
        if (her) r = cconj_hd(r);
        result[p + ((size_t)(c))] = r;
    }
}

ADDA_GPU_KERNEL void lanierBoxScatterKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *arg,
                                       ADDA_GPU_GLOBAL cuDoubleComplex *grid,
                                       ADDA_GPU_GLOBAL const unsigned short *position,
                                       AddaGpuCount ndip,AddaGpuCount nx,AddaGpuCount ny,AddaGpuCount n)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if(i>=ndip) return;
    const size_t p=3*i;
    const size_t index=(((size_t)(position[p+2]))*ny+position[p+1])*nx+position[p];
#pragma unroll
    for(int c=0;c<3;c++) grid[((size_t)(c))*n+index]=arg[p+((size_t)(c))];
}

ADDA_GPU_KERNEL void lanierBoxGatherKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *grid,
                                      ADDA_GPU_GLOBAL cuDoubleComplex *out,
                                      ADDA_GPU_GLOBAL const unsigned short *position,
                                      AddaGpuCount ndip,AddaGpuCount nx,AddaGpuCount ny,AddaGpuCount n)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if(i>=ndip) return;
    const size_t p=3*i;
    const size_t index=(((size_t)(position[p+2]))*ny+position[p+1])*nx+position[p];
#pragma unroll
    for(int c=0;c<3;c++) out[p+((size_t)(c))]=grid[((size_t)(c))*n+index];
}

ADDA_GPU_KERNEL void lanierFullBoxScatterKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *arg,
                                           ADDA_GPU_GLOBAL cuDoubleComplex *grid,
                                           ADDA_GPU_GLOBAL const unsigned short *position,
                                           ADDA_GPU_GLOBAL const unsigned char *material,
                                           ADDA_GPU_GLOBAL const cuDoubleComplex *cc,
                                           AddaGpuCount ndip,AddaGpuCount nx,AddaGpuCount ny,AddaGpuCount n,AddaCudaReal sqrt_dipvol,
                                           int active_material,AddaGpuCount x0,AddaGpuCount y0,AddaGpuCount z0)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if(i>=ndip) return;
    const size_t mat=material[i];
    if(active_material>=0 && mat!=((size_t)(active_material))) return;
    const size_t p=3*i;
    const size_t gx=position[p],gy=position[p+1],gz=position[p+2];
    if(gx<x0 || gy<y0 || gz<z0) return;
    const size_t lx=gx-x0,ly=gy-y0,lz=gz-z0;
    if(lx>=nx || ly>=ny) return;
    const size_t index=(lz*ny+ly)*nx+lx;
    if(index>=n) return;
#pragma unroll
    for(int c=0;c<3;c++) {
        cuDoubleComplex v=cdiv_hd(arg[p+((size_t)(c))],cc[3*mat+((size_t)(c))]);
        grid[((size_t)(c))*n+index]=make_cuDoubleComplex(v.x*sqrt_dipvol,v.y*sqrt_dipvol);
    }
}

ADDA_GPU_KERNEL void lanierFullBoxGatherKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *grid,
                                          ADDA_GPU_GLOBAL cuDoubleComplex *out,
                                          ADDA_GPU_GLOBAL const unsigned short *position,
                                          ADDA_GPU_GLOBAL const unsigned char *material,
                                          ADDA_GPU_GLOBAL const cuDoubleComplex *cc,
                                          AddaGpuCount ndip,AddaGpuCount nx,AddaGpuCount ny,AddaGpuCount n,AddaCudaReal sqrt_dipvol,
                                          int active_material,AddaGpuCount x0,AddaGpuCount y0,AddaGpuCount z0)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if(i>=ndip) return;
    const size_t p=3*i;
    const size_t mat=material[i];
    if(active_material>=0 && mat!=((size_t)(active_material))) {
#pragma unroll
        for(int c=0;c<3;c++) out[p+((size_t)(c))]=make_cuDoubleComplex(0,0);
        return;
    }
    const size_t gx=position[p],gy=position[p+1],gz=position[p+2];
    if(gx<x0 || gy<y0 || gz<z0) {
#pragma unroll
        for(int c=0;c<3;c++) out[p+((size_t)(c))]=make_cuDoubleComplex(0,0);
        return;
    }
    const size_t lx=gx-x0,ly=gy-y0,lz=gz-z0;
    const size_t index=(lz*ny+ly)*nx+lx;
    if(lx>=nx || ly>=ny || index>=n) {
#pragma unroll
        for(int c=0;c<3;c++) out[p+((size_t)(c))]=make_cuDoubleComplex(0,0);
        return;
    }
#pragma unroll
    for(int c=0;c<3;c++) {
        cuDoubleComplex v=cdiv_hd(grid[((size_t)(c))*n+index],cc[3*mat+((size_t)(c))]);
        out[p+((size_t)(c))]=make_cuDoubleComplex(v.x*sqrt_dipvol,v.y*sqrt_dipvol);
    }
}

ADDA_GPU_KERNEL void materialProjectionKernel(ADDA_GPU_GLOBAL cuDoubleComplex *v,ADDA_GPU_GLOBAL const unsigned char *material,
                                         AddaGpuCount ndip,int active_material)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if(i>=ndip || material[i]==((unsigned char)(active_material))) return;
    const size_t p=3*i;
    v[p]=v[p+1]=v[p+2]=make_cuDoubleComplex(0,0);
}

ADDA_GPU_KERNEL void lanierReducedMultiplyKernel(ADDA_GPU_GLOBAL cuDoubleComplex *grid,
                                            ADDA_GPU_GLOBAL const cuDoubleComplex *coef,
                                            AddaGpuCount nx,AddaGpuCount ny,AddaGpuCount nz,AddaGpuCount n,
                                            AddaGpuCount rx,AddaGpuCount ry,AddaGpuCount rz,AddaGpuCount nred)
{
    const size_t index=ADDA_GPU_INDEX_X;
    if(index>=n) return;
    const size_t x=index%nx, yz=index/nx, y=yz%ny, z=yz/ny;
    const bool xr=x>nx/2, yr=y>ny/2, zr=z>nz/2;
    const size_t mx=xr ? nx-x : x;
    const size_t my=yr ? ny-y : y;
    const size_t mz=zr ? nz-z : z;
    const size_t ridx=(mx*ry+my)*rz+mz;
    (void)rx;
    const AddaCudaReal sxy=(xr^yr) ? ((AddaCudaReal)(-1)) : ((AddaCudaReal)(1));
    const AddaCudaReal sxz=(xr^zr) ? ((AddaCudaReal)(-1)) : ((AddaCudaReal)(1));
    const AddaCudaReal syz=(yr^zr) ? ((AddaCudaReal)(-1)) : ((AddaCudaReal)(1));
    cuDoubleComplex m[6],v[3],w[3];
    m[0]=coef[0*nred+ridx];
    m[1]=cscale_hd(coef[1*nred+ridx],sxy);
    m[2]=cscale_hd(coef[2*nred+ridx],sxz);
    m[3]=coef[3*nred+ridx];
    m[4]=cscale_hd(coef[4*nred+ridx],syz);
    m[5]=coef[5*nred+ridx];
#pragma unroll
    for(int c=0;c<3;c++) v[c]=grid[((size_t)(c))*n+index];
    symMatVec(m,v,w);
#pragma unroll
    for(int c=0;c<3;c++) grid[((size_t)(c))*n+index]=w[c];
}

ADDA_GPU_KERNEL void scatterSliceKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *arg, ADDA_GPU_GLOBAL cuDoubleComplex *slice,
                                   ADDA_GPU_GLOBAL const unsigned char *material, ADDA_GPU_GLOBAL const unsigned short *position,
                                   ADDA_GPU_GLOBAL const cuDoubleComplex *cc, AddaGpuCount ndip, AddaGpuCount boxX, AddaGpuCount boxY,
                                   AddaGpuCount sliceN, int her)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if (i>=ndip) return;
    const size_t p=3*i, x=position[p], y=position[p+1], z=position[p+2];
    /* Interleave components within each Z plane: [z][component][y][x].
     * The resulting 3*boxXY Z transforms can share one cuFFT planMany. */
    const size_t boxXY=boxX*boxY, index=y*boxX+x, mat=material[i];
    (void)sliceN;
#pragma unroll
    for (int c=0;c<3;++c) {
        cuDoubleComplex a=arg[p+((size_t)(c))];
        if (her) a=cconj_hd(a);
        slice[(z*3+((size_t)(c)))*boxXY+index]=
            cmul(cc[3*mat+((size_t)(c))],a);
    }
}

ADDA_GPU_KERNEL void sliceToPlaneBatchKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *slice, ADDA_GPU_GLOBAL cuDoubleComplex *plane,
                                        AddaGpuCount kz0, AddaGpuCount activeSlices,
                                        AddaGpuCount boxX, AddaGpuCount boxY, AddaGpuCount gridX,
                                        AddaGpuCount boxXY, AddaGpuCount sliceN, AddaGpuCount planeN)
{
    const size_t i=ADDA_GPU_INDEX_X;
    const size_t batchPlaneN=((size_t)(ADDA_CUDA_SLICE_BATCH))*planeN;
    if (i>=batchPlaneN) return;
    const size_t b=i/planeN;
    const size_t plane_offset=i-b*planeN;
    const size_t x=plane_offset%gridX, y=plane_offset/gridX;
    const bool valid=(b<activeSlices && x<boxX && y<boxY);
    const size_t src=valid ? y*boxX+x : 0;
    (void)sliceN;
#pragma unroll
    for (int c=0;c<3;++c) {
        const size_t dst=(b*3+((size_t)(c)))*planeN+plane_offset;
        plane[dst]=valid ? slice[((kz0+b)*3+((size_t)(c)))*boxXY+src]
                         : make_cuDoubleComplex(0.0,0.0);
    }
}

ADDA_GPU_KERNEL void spectralMultiplySliceBatchKernel(ADDA_GPU_GLOBAL cuDoubleComplex *plane, ADDA_GPU_GLOBAL const cuDoubleComplex *D,
                                                 AddaGpuCount kz0, AddaGpuCount activeSlices,
                                                 AddaGpuCount gridX, AddaGpuCount gridY, AddaGpuCount gridZ,
                                                 AddaGpuCount planeN, AddaGpuCount DsizeX, AddaGpuCount DsizeY, AddaGpuCount DsizeZ,
                                                 int reduced, int transposed, int lowMemGreen)
{
    const size_t index=ADDA_GPU_INDEX_X;
    const size_t activeN=activeSlices*planeN;
    if (index>=activeN) return;
    const size_t b=index/planeN;
    const size_t plane_offset=index-b*planeN;
    const size_t x0=plane_offset%gridX, y0=plane_offset/gridX, z0=kz0+b;
    cuDoubleComplex xv[3],yv[3],f[6];
#pragma unroll
    for (int c=0;c<3;++c)
        xv[c]=plane[(b*3+((size_t)(c)))*planeN+plane_offset];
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
    for (int j=0;j<6;++j) f[j]=D[dbase+((size_t)(j))];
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
        plane[(b*3+((size_t)(c)))*planeN+plane_offset]=yv[c];
}

ADDA_GPU_KERNEL void planeToSliceBatchKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *plane, ADDA_GPU_GLOBAL cuDoubleComplex *slice,
                                        AddaGpuCount kz0, AddaGpuCount activeSlices,
                                        AddaGpuCount boxX, AddaGpuCount gridX, AddaGpuCount boxXY,
                                        AddaGpuCount sliceN, AddaGpuCount planeN)
{
    const size_t i=ADDA_GPU_INDEX_X;
    const size_t activeN=activeSlices*boxXY;
    if (i>=activeN) return;
    const size_t b=i/boxXY;
    const size_t plane_offset=i-b*boxXY;
    const size_t x=plane_offset%boxX, y=plane_offset/boxX;
    const size_t src=y*gridX+x;
    (void)sliceN;
#pragma unroll
    for (int c=0;c<3;++c)
        slice[((kz0+b)*3+((size_t)(c)))*boxXY+plane_offset]=
            plane[(b*3+((size_t)(c)))*planeN+src];
}

ADDA_GPU_KERNEL void gatherSliceKernel(ADDA_GPU_GLOBAL const cuDoubleComplex *arg, ADDA_GPU_GLOBAL cuDoubleComplex *result,
                                  ADDA_GPU_GLOBAL const cuDoubleComplex *slice, ADDA_GPU_GLOBAL const unsigned char *material,
                                  ADDA_GPU_GLOBAL const unsigned short *position, ADDA_GPU_GLOBAL const cuDoubleComplex *cc,
                                  AddaGpuCount ndip, AddaGpuCount boxX, AddaGpuCount boxY, AddaGpuCount sliceN, int her)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if (i>=ndip) return;
    const size_t p=3*i, x=position[p], y=position[p+1], z=position[p+2];
    const size_t boxXY=boxX*boxY, index=y*boxX+x, mat=material[i];
    (void)sliceN;
#pragma unroll
    for (int c=0;c<3;++c) {
        cuDoubleComplex a=arg[p+((size_t)(c))];
        if (her) a=cconj_hd(a);
        cuDoubleComplex r=cadd_hd(a,cmul(cc[3*mat+((size_t)(c))],
                                        slice[(z*3+((size_t)(c)))*boxXY+index]));
        if (her) r=cconj_hd(r);
        result[p+((size_t)(c))]=r;
    }
}

ADDA_GPU_KERNEL void qmrMultKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                              cuDoubleComplex c, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cmul(c,b[i]);
}

ADDA_GPU_KERNEL void qmrMultSelfKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, cuDoubleComplex c, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cmul(c,a[i]);
}

ADDA_GPU_KERNEL void qmrLinComb1Kernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                  ADDA_GPU_GLOBAL const cuDoubleComplex *c, cuDoubleComplex c1, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cadd_hd(cmul(c1,b[i]),c[i]);
}

ADDA_GPU_KERNEL void qmrLinCombKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                 ADDA_GPU_GLOBAL const cuDoubleComplex *c, cuDoubleComplex c1,
                                 cuDoubleComplex c2, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cadd_hd(cmul(c1,b[i]),cmul(c2,c[i]));
}

ADDA_GPU_KERNEL void qmrIncrem110Kernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                   ADDA_GPU_GLOBAL const cuDoubleComplex *c, cuDoubleComplex c1,
                                   cuDoubleComplex c2, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cadd_hd(cadd_hd(cmul(c1,a[i]),cmul(c2,b[i])),c[i]);
}

ADDA_GPU_KERNEL void qmrIncrem111Kernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                   ADDA_GPU_GLOBAL const cuDoubleComplex *c, cuDoubleComplex c1,
                                   cuDoubleComplex c2, cuDoubleComplex c3, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cadd_hd(cadd_hd(cmul(c1,a[i]),cmul(c2,b[i])),cmul(c3,c[i]));
}

ADDA_GPU_KERNEL void qmrIncrem01Kernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                  cuDoubleComplex c, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i] = cadd_hd(a[i],cmul(c,b[i]));
}

ADDA_GPU_KERNEL void qmrIncrem11DCKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                    AddaCudaReal c1, cuDoubleComplex c2, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) {
        const cuDoubleComplex r1 = make_cuDoubleComplex(c1*a[i].x,c1*a[i].y);
        a[i] = cadd_hd(r1,cmul(c2,b[i]));
    }
}

ADDA_GPU_KERNEL void iterCopyKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i]=b[i];
}

ADDA_GPU_KERNEL void iterIncrem10Kernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                   cuDoubleComplex c, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i]=cadd_hd(cmul(c,a[i]),b[i]);
}

ADDA_GPU_KERNEL void iterIncrem011Kernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                    ADDA_GPU_GLOBAL const cuDoubleComplex *c, cuDoubleComplex c1,
                                    cuDoubleComplex c2, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i]=cadd_hd(a[i],cadd_hd(cmul(c1,b[i]),cmul(c2,c[i])));
}

ADDA_GPU_KERNEL void iterLinComb1ConjKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                       ADDA_GPU_GLOBAL const cuDoubleComplex *c, cuDoubleComplex c1, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i]=cadd_hd(cmul(c1,cconj_hd(b[i])),c[i]);
}

ADDA_GPU_KERNEL void iterIncrem110DCConjKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, ADDA_GPU_GLOBAL const cuDoubleComplex *b,
                                          ADDA_GPU_GLOBAL const cuDoubleComplex *c, AddaCudaReal c1,
                                          cuDoubleComplex c2, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) {
        const cuDoubleComplex ca=cconj_hd(a[i]);
        const cuDoubleComplex r1=make_cuDoubleComplex(c1*ca.x,c1*ca.y);
        a[i]=cadd_hd(cadd_hd(r1,cmul(c2,cconj_hd(b[i]))),c[i]);
    }
}

ADDA_GPU_KERNEL void iterMultSelfConjKernel(ADDA_GPU_GLOBAL cuDoubleComplex *a, AddaCudaReal c, AddaGpuCount n)
{
    const size_t i = ADDA_GPU_INDEX_X;
    if (i < n) a[i]=make_cuDoubleComplex(c*a[i].x,-c*a[i].y);
}

ADDA_GPU_KERNEL void convertComplexF32ToF64Kernel(ADDA_GPU_GLOBAL const cuFloatComplex *src,
                                             ADDA_GPU_GLOBAL AddaCudaKernelDoubleComplex *dst,
                                             AddaGpuCount n)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if (i<n) {
        dst[i].x=((double)(src[i].x));
        dst[i].y=((double)(src[i].y));
    }
}

ADDA_GPU_KERNEL void convertComplexPairF32ToF64Kernel(ADDA_GPU_GLOBAL const cuFloatComplex *src_a,
                                                 ADDA_GPU_GLOBAL const cuFloatComplex *src_b,
                                                 ADDA_GPU_GLOBAL AddaCudaKernelDoubleComplex *dst_a,
                                                 ADDA_GPU_GLOBAL AddaCudaKernelDoubleComplex *dst_b,
                                                 AddaGpuCount n)
{
    const size_t i=ADDA_GPU_INDEX_X;
    if (i<n) {
        dst_a[i].x=((double)(src_a[i].x));
        dst_a[i].y=((double)(src_a[i].y));
        dst_b[i].x=((double)(src_b[i].x));
        dst_b[i].y=((double)(src_b[i].y));
    }
}

#undef ADDA_GPU_INLINE
#undef ADDA_GPU_KERNEL
#undef ADDA_GPU_GLOBAL
#undef ADDA_GPU_INDEX_X
