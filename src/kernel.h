/* CUDA kernel-launch wrapper ABI for the split ADDA CUDA backend.
 * This is a private ABI between wrappermatvec_backend.cpp and kernel.cu.
 * The public ADDA ABI remains src/cudamatvec_backend.h.
 */
#ifndef ADDA_CUDA_KERNEL_H
#define ADDA_CUDA_KERNEL_H

#include <stddef.h>
#include <cuComplex.h>

typedef cuDoubleComplex AddaCudaKernelDoubleComplex;
#ifdef ADDA_CUDA_SINGLE_BACKEND
typedef cuFloatComplex AddaCudaKernelComplex;
typedef float AddaCudaKernelReal;
#else
typedef cuDoubleComplex AddaCudaKernelComplex;
typedef double AddaCudaKernelReal;
#endif

#ifdef __cplusplus
extern "C" {
#endif

void adda_kernel_scatterKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *grid, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t gridX, size_t gridY, size_t gridN, int her);
void adda_kernel_spectralMultiplyKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *grid, const AddaCudaKernelComplex *gridR, const AddaCudaKernelComplex *D, const AddaCudaKernelComplex *R, size_t gridX, size_t gridY, size_t gridZ, size_t gridN, size_t DsizeY, size_t DsizeZ, size_t RsizeY, int reduced, int transposed, int surface);
void adda_kernel_gatherKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *result, const AddaCudaKernelComplex *grid, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t gridX, size_t gridY, size_t gridN, int her);
void adda_kernel_lanierBoxScatterKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *grid, const unsigned short *position, size_t ndip,size_t nx,size_t ny,size_t n);
void adda_kernel_lanierBoxGatherKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *grid, AddaCudaKernelComplex *out, const unsigned short *position, size_t ndip,size_t nx,size_t ny,size_t n);
void adda_kernel_lanierFullBoxScatterKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *grid, const unsigned short *position, const unsigned char *material, const AddaCudaKernelComplex *cc, size_t ndip,size_t nx,size_t ny,size_t n,AddaCudaKernelReal sqrt_dipvol, int active_material,size_t x0,size_t y0,size_t z0);
void adda_kernel_lanierFullBoxGatherKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *grid, AddaCudaKernelComplex *out, const unsigned short *position, const unsigned char *material, const AddaCudaKernelComplex *cc, size_t ndip,size_t nx,size_t ny,size_t n,AddaCudaKernelReal sqrt_dipvol, int active_material,size_t x0,size_t y0,size_t z0);
void adda_kernel_materialProjectionKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *v,const unsigned char *material, size_t ndip,int active_material);
void adda_kernel_lanierReducedMultiplyKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *grid, const AddaCudaKernelComplex *coef, size_t nx,size_t ny,size_t nz,size_t n, size_t rx,size_t ry,size_t rz,size_t nred);
void adda_kernel_scatterSliceKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *slice, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t boxX, size_t boxY, size_t sliceN, int her);
void adda_kernel_sliceToPlaneBatchKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *slice, AddaCudaKernelComplex *plane, size_t kz0, size_t activeSlices, size_t boxX, size_t boxY, size_t gridX, size_t boxXY, size_t sliceN, size_t planeN);
void adda_kernel_spectralMultiplySliceBatchKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *plane, const AddaCudaKernelComplex *D, size_t kz0, size_t activeSlices, size_t gridX, size_t gridY, size_t gridZ, size_t planeN, size_t DsizeX, size_t DsizeY, size_t DsizeZ, int reduced, int transposed, int lowMemGreen);
void adda_kernel_planeToSliceBatchKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *plane, AddaCudaKernelComplex *slice, size_t kz0, size_t activeSlices, size_t boxX, size_t gridX, size_t boxXY, size_t sliceN, size_t planeN);
void adda_kernel_gatherSliceKernel(unsigned int dipBlocks, unsigned int threads, const AddaCudaKernelComplex *arg, AddaCudaKernelComplex *result, const AddaCudaKernelComplex *slice, const unsigned char *material, const unsigned short *position, const AddaCudaKernelComplex *cc, size_t ndip, size_t boxX, size_t boxY, size_t sliceN, int her);
void adda_kernel_qmrMultKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelComplex c, size_t n);
void adda_kernel_qmrMultSelfKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, AddaCudaKernelComplex c, size_t n);
void adda_kernel_qmrLinComb1Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, size_t n);
void adda_kernel_qmrLinCombKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, size_t n);
void adda_kernel_qmrIncrem110Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, size_t n);
void adda_kernel_qmrIncrem111Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, AddaCudaKernelComplex c3, size_t n);
void adda_kernel_qmrIncrem01Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelComplex c, size_t n);
void adda_kernel_qmrIncrem11DCKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelReal c1, AddaCudaKernelComplex c2, size_t n);
void adda_kernel_iterCopyKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, size_t n);
void adda_kernel_iterIncrem10Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, AddaCudaKernelComplex c, size_t n);
void adda_kernel_iterIncrem011Kernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, AddaCudaKernelComplex c2, size_t n);
void adda_kernel_iterLinComb1ConjKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelComplex c1, size_t n);
void adda_kernel_iterIncrem110DCConjKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, const AddaCudaKernelComplex *b, const AddaCudaKernelComplex *c, AddaCudaKernelReal c1, AddaCudaKernelComplex c2, size_t n);
void adda_kernel_iterMultSelfConjKernel(unsigned int dipBlocks, unsigned int threads, AddaCudaKernelComplex *a, AddaCudaKernelReal c, size_t n);
void adda_kernel_convertComplexF32ToF64Kernel(unsigned int dipBlocks, unsigned int threads, const cuFloatComplex *src, AddaCudaKernelDoubleComplex *dst, size_t n);
void adda_kernel_convertComplexPairF32ToF64Kernel(unsigned int dipBlocks, unsigned int threads, const cuFloatComplex *src_a, const cuFloatComplex *src_b, AddaCudaKernelDoubleComplex *dst_a, AddaCudaKernelDoubleComplex *dst_b, size_t n);

/* GPU-only far-field, phase 1 over angle x dipole-group and phase 2 over
 * groups. The two launchers are exported from the nvcc DLL; the split host
 * wrapper locates them at runtime to retain the historical .def import ABI. */
void adda_kernel_farfield_partials(unsigned int groups, unsigned int angles,
                                   const AddaCudaKernelComplex *pvec,
                                   const unsigned short *position, size_t ndip,
                                   const double *directions_xyz,
                                   double kdX, double kdY, double kdZ,
                                   AddaCudaKernelComplex *partials);
void adda_kernel_farfield_finish(unsigned int groups, unsigned int angles,
                                 const AddaCudaKernelComplex *partials,
                                 const double *directions_xyz,
                                 double kdX, double kdY, double kdZ,
                                 double originX, double originY, double originZ,
                                 double wave_num, int igt_so,
                                 AddaCudaKernelComplex *out_xyz_complex);

/* Plane-wave illumination; buffers are on device, parameters are physical doubles. */
void adda_kernel_incidentPlane(unsigned int blocks, unsigned int threads,
                               const double *coords_xyz, size_t ndip,
                               double center_x, double center_y, double center_z,
                               double prop_x, double prop_y, double prop_z,
                               double pol_x, double pol_y, double pol_z,
                               double wave_num, AddaCudaKernelComplex *out);

/* Shared POD GPU interface for Gaussian beams. 'params' is 16 doubles:
 * beam center[3], prop[3], ex[3], ey[3], wave_num,scale_x,scale_z,s.
 * The kernel evaluates the complete CPU polynomial in FP64, even when
 * AddaCudaKernelComplex is cuFloatComplex. model=1,3,5. */
void adda_kernel_incidentGaussian(unsigned int blocks,unsigned int threads,
                                  const double *coords_xyz,size_t ndip,
                                  const double *params,int model,
                                  AddaCudaKernelComplex *out);

void adda_kernel_greenExpand(unsigned int blocks,unsigned int threads,
                             const AddaCudaKernelComplex *spatial,
                             AddaCudaKernelComplex *grid,
                             size_t gridX,size_t gridY,size_t gridZ,
                             int component);
void adda_kernel_greenExtract(unsigned int blocks,unsigned int threads,
                              const AddaCudaKernelComplex *grid,
                              AddaCudaKernelComplex *spectral,
                              size_t gridX,size_t gridY,size_t gridZ,
                              int component);
void adda_kernel_greenPointSpatial(unsigned int blocks,unsigned int threads,
                                   AddaCudaKernelComplex *spatial,
                                   size_t nx,size_t ny,size_t nz,
                                   size_t boxX,size_t boxY,size_t boxZ,
                                   double dsX,double dsY,double dsZ,double wave_num);
void adda_kernel_greenNlocSpatial(unsigned int blocks,unsigned int threads,
                                  AddaCudaKernelComplex *spatial,
                                  size_t nx,size_t ny,size_t nz,
                                  size_t boxX,size_t boxY,size_t boxZ,
                                  double dsX,double dsY,double dsZ,
                                  double gridspace,double gaussian_width,
                                  int averageH);

void adda_kernel_crossSectionPartial(unsigned int blocks,unsigned int threads,
                                     const AddaCudaKernelComplex *pvec,
                                     const AddaCudaKernelComplex *einc,
                                     const unsigned char *material,
                                     const double *coeffs,size_t ndip,
                                     int nmat,int mode,double *partials);
void adda_kernel_crossSectionFinish(unsigned int threads,
                                    const double *partials,size_t blocks,
                                    double *result);

/* Frp_mat: phase one assigns a CUDA block to every j, with threads iterating
 * over all k != j; writes 6 FP64 partials (Finc[3], Fsca[3]) per dipole.
 * Phase two reduces all j deterministically to six FP64 totals. */
void adda_kernel_radiationForcePairs(unsigned int dipoles,unsigned int threads,
                                     const AddaCudaKernelComplex *pvec,
                                     const AddaCudaKernelComplex *einc,
                                     const double *coords_xyz,size_t ndip,
                                     double wave_num,
                                     double prop_x,double prop_y,double prop_z,
                                     double *per_j_six,double *frp_xyz);
void adda_kernel_radiationForceFinish(unsigned int threads,
                                      const double *per_j_six,size_t ndip,
                                      double *totals_six);

#ifdef __cplusplus
}
#endif

#endif
