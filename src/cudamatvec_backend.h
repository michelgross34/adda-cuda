/* Low-level CUDA backend for ADDA MatVec and CUDA-resident iterative solvers.
 *
 * This header deliberately uses only C ABI/POD types. The main ADDA code uses
 * C99 complex arrays (float or double, matching the selected backend), while
 * CUDA sources are compiled as C++. Complex vectors
 * are passed as opaque host-pointer identities; complex scalar values cross
 * the DLL boundary as separate real/imaginary doubles.
 */
#ifndef ADDA_CUDAMATVEC_BACKEND_H
#define ADDA_CUDAMATVEC_BACKEND_H

#include <stddef.h>

/* Number of kz slices processed together by adda_cuda_slice.  The C wrapper
 * uses the same value for memory reporting, while the CUDA backend creates one
 * 2-D cuFFT plan with 3*ADDA_CUDA_SLICE_BATCH transforms. */
#ifndef ADDA_CUDA_SLICE_BATCH
#define ADDA_CUDA_SLICE_BATCH 4
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Size, in bytes, of one real value in the compiled CUDA numerical path.
 * Used by the MinGW wrapper to reject accidental double/single DLL mismatch. */
int adda_cuda_backend_real_bytes(void);

typedef struct AddaCudaMatVecConfig {
    size_t gridX;
    size_t gridY;
    size_t gridZ;
    size_t DsizeY;
    size_t DsizeZ;
    size_t RsizeY;
    size_t ndip;
    size_t nrows;
    int surface;
    int reduced_fft;
    int device; /* < 0: use ADDA_CUDA_DEVICE or CUDA device 0 */
} AddaCudaMatVecConfig;

int adda_cuda_matvec_init(const AddaCudaMatVecConfig *cfg,
                          const void *Dmatrix,
                          const void *Rmatrix,
                          const unsigned char *material,
                          const unsigned short *position);

/* Slice backend initialization. Keeps the legacy AddaCudaMatVecConfig ABI intact
 * and supplies the physical non-zero-padded box separately. */
int adda_cuda_matvec_init_slice(const AddaCudaMatVecConfig *cfg,
                                size_t boxX, size_t boxY, size_t boxZ,
                                const void *Dmatrix,
                                const void *Rmatrix,
                                const unsigned char *material,
                                const unsigned short *position);

/* Low-memory slice backend. Stores only x=0..gridX/2 Green planes on GPU and
 * reconstructs the negative-kx octant by exact parity of the free-space Green
 * dyadic. Requires reduced_fft and does not support surface mode. */
int adda_cuda_matvec_init_low_mem(const AddaCudaMatVecConfig *cfg,
                                  size_t boxX, size_t boxY, size_t boxZ,
                                  const void *Dmatrix,
                                  const void *Rmatrix,
                                  const unsigned char *material,
                                  const unsigned short *position);

int adda_cuda_matvec_update_cc(const void *cc_sqrt, size_t complex_count);

typedef struct AddaCudaMemoryInfo {
    size_t device_total_bytes;
    size_t free_after_context_bytes;
    size_t free_after_libraries_bytes;
    size_t current_free_bytes;

    /* Exact live allocations owned by the ADDA CUDA backend. */
    size_t green_tensor_bytes;        /* Dmatrix */
    size_t surface_tensor_bytes;      /* Rmatrix */
    size_t fft_grid_bytes;            /* full-mode d_grid */
    size_t surface_fft_grid_bytes;    /* full-mode d_gridR */
    size_t slice_z_bytes;             /* slice-mode compact Z buffer */
    size_t slice_xy_bytes;            /* slice-mode batched XY buffer */
    size_t fft_workspace_bytes;       /* explicit shared cuFFT workspace (slice mode) */
    size_t reduction_scratch_bytes;   /* float32 backend: chunked FP64 cuBLAS reduction scratch */
    size_t matvec_vector_bytes;       /* d_arg + d_result */
    size_t iterative_vector_bytes;    /* solver-specific resident vectors */
    size_t lanier_workspace_bytes;    /* Lanier compact/grid/coeff workspaces, including nested blocks */
    size_t cc_bytes;                  /* cc_sqrt */
    size_t material_bytes;            /* material */
    size_t position_bytes;            /* position */

    size_t explicit_current_bytes;
    size_t explicit_peak_bytes;
} AddaCudaMemoryInfo;

/* Return CUDA memory information.  explicit_* counts only allocations made
 * explicitly by the ADDA CUDA backend.  cudaMemGetInfo-based fields also
 * include CUDA context/library usage and any memory used by other processes. */
int adda_cuda_memory_info(AddaCudaMemoryInfo *info);

/* CPU-facing MatVec: upload input, execute the GPU core, download output. */
int adda_cuda_matvec_execute(const void *argvec, void *resultvec, int her,
                             double *inprod, double *elapsed_ms);

/* CUDA-resident MatVec. Arguments are registered host-pointer identities.
 * No H2D/D2H vector copy is performed by this call. */
int adda_cuda_matvec_execute_gpu(const void *argvec_id, const void *resultvec_id,
                                 int her, double *inprod, double *elapsed_ms);

/* Free-space far-field amplitudes, independent of the MatVec FFT mode.
 * begin() snapshots 3*ndip C99 complex dipole polarizations and 3*ndip
 * unsigned-short lattice coordinates (x,y,z), holding both on the GPU until
 * end(). The complex precision is selected by adda_cuda_backend_real_bytes().
 * eval() accepts count contiguous real direction triplets and writes count
 * contiguous complex field triplets, with interleaved real/imaginary scalars
 * (C99 float/double complex == cuFloatComplex/cuDoubleComplex).
 * kd_xyz = (kdX,kdY,kdZ); origin_xyz is the physical first-voxel origin;
 * wave_num is the physical wave number. igt_so enables the second-order
 * voxel-integration correction. count=0 is a valid no-op.
 * All work is CUDA-only; non-zero return means an error retrievable from
 * adda_cuda_matvec_last_error(). No implicit CPU computation is performed. */
int adda_cuda_farfield_begin(const void *pvec, const unsigned short *position,
                             size_t ndip);
int adda_cuda_farfield_eval(const double *directions_xyz, size_t count,
                            const double *kd_xyz, const double *origin_xyz,
                            double wave_num, int igt_so, void *out_xyz_complex);
void adda_cuda_farfield_end(void);

/* Exact pairwise free-space Frp_mat radiation force (src/crosssec.c).
 * pvec and einc are 3*ndip packed C99 complex values in the backend's
 * selected precision (float/double). coords_xyz are 3*ndip physical doubles.
 * For every j, sum the full j != k scattering force; the incident term uses
 * the supplied plane-wave direction prop_xyz and wave number. All pairwise
 * interactions and reductions use FP64, including in the float32 backend.
 * frp_xyz, when non-NULL, receives the incident + scattered force per dipole
 * as 3*ndip doubles. finc_tot_xyz and fsca_tot_xyz are mandatory 3-vectors.
 * Non-zero status is an explicit CUDA/input error; retrieve the message with
 * adda_cuda_matvec_last_error(). Unsupported physical modes are screened by
 * the C99 frontend; this entry point itself never falls back to the CPU. */
int adda_cuda_radiation_force(const void *pvec,const void *einc,
                              const double *coords_xyz,size_t ndip,
                              double wave_num,const double *prop_xyz,
                              double *frp_xyz,double finc_tot_xyz[3],
                              double fsca_tot_xyz[3]);

/* Free-space plane-wave incident field, generated entirely by a CUDA kernel.
 * Coordinates, beam centre, direction and polarization are physical doubles.
 * The output is 3*ndip C99 complexes, represented by packed pairs of
 * float/double according to adda_cuda_backend_real_bytes().
 * Only the C99 frontend decides whether this fast path is physically valid. */
int adda_cuda_incident_plane_wave(const double *coords_xyz, size_t ndip,
                                  const double *beam_center_xyz,
                                  const double *prop_xyz,
                                  const double *polarization_xyz,
                                  double wave_num, void *out_xyz_complex);

/* Exact Gaussian-beam illumination of GenerateB.c (beam modes B_LMINUS,
 * B_DAVIS3 and B_BARTON5). model=1 (L-), 3 (Davis third order), 5
 * (Barton fifth order). The three beam vectors and coordinates are physical
 * doubles; scale_x, scale_z and s are computed by the unchanged C99 caller.
 * Each of the 3*ndip output samples is an interleaved complex scalar with
 * the CUDA backend's selected real precision (FP32/FP64). All internal
 * complex arithmetic is FP64; the output is converted only at storage.
 * Returns zero on success, or nonzero with details accessible through
 * adda_cuda_matvec_last_error(). No MatVec initialization is required. */
int adda_cuda_incident_gaussian_beam(const double *coords_xyz,size_t ndip,
                                    const double *beam_center_xyz,
                                    const double *prop_xyz,
                                    const double *ex_xyz,const double *ey_xyz,
                                    double wave_num,double scale_x,
                                    double scale_z,double s,int model,
                                    void *out_xyz_complex);

/* Green-tensor initialization FFT, free-space/reduced symmetry only.
 * spatial_green: six interleaved complex components on
 * [z=0..gridZ/2-1][y=0..gridY/2-1][x=0..gridX-1].
 * The kernel reconstructs the full y/z mirror parities, computes six
 * 3-D cuFFTs, and extracts -FFT(G)/N into:
 * [x][z=0..gridZ/2][y=0..gridY/2][six complex components].
 * The input/output may alias (the source data are uploaded first).
 * This ABI uses only opaque C99-compatible complex buffer pointers. */
int adda_cuda_green_fft_reduced(const void *spatial_green,
                               size_t gridX,size_t gridY,size_t gridZ,
                               void *spectral_green);

/* Point-dipole Green interaction in real space, one GPU thread per lattice
 * displacement. Produces the same six-component reduced spatial layout
 * accepted by adda_cuda_green_fft_reduced. Used only for G_POINT_DIP without
 * substrate, sparse or distributed modes. */
int adda_cuda_green_point_spatial(size_t gridX,size_t gridY,size_t gridZ,
                                  size_t boxX,size_t boxY,size_t boxZ,
                                  double dsX,double dsY,double dsZ,
                                  double wave_num,void *spatial_green_out);

/* NLOC and NLOC_AV: generate the six static nonlocal Green components in
 * C99 complex-compatible reduced spatial layout [z][y][x][6].
 * averageH=0 corresponds to -int nloc Rp; averageH=1 to nloc_av Rp.
 * Restricted by the frontend to cubic voxels, free space and reduced FFT. */
int adda_cuda_green_nloc_spatial(size_t gridX,size_t gridY,size_t gridZ,
                                 size_t boxX,size_t boxY,size_t boxZ,
                                 double dsX,double dsY,double dsZ,
                                 double gridspace,double gaussian_width,
                                 int averageH,void *spatial_green_out);

/* Fused NLOC/NLOC_AV spatial kernel + six cuFFT 3D transforms, with no
 * intermediate GPU->CPU->GPU copy of the large Green tensor.
 * The ONLY output transfer is the same reduced complex spectrum that
 * InitDmatrix() expects. This does not change the physical model. */
int adda_cuda_green_nloc_fft_reduced(size_t gridX,size_t gridY,size_t gridZ,
                                     size_t boxX,size_t boxY,size_t boxZ,
                                     double dsX,double dsY,double dsZ,
                                     double gridspace,double gaussian_width,
                                     int averageH,void *spectral_green_out);

/* Fused Green point-dipole initialisation: spatial generation and all six
 * 3-D cuFFTs run on the same GPU buffers without host intermediate copies.
 * Only the final reduced spectral Green tensor is returned in C99 packed
 * complex storage (layout identical to adda_cuda_green_fft_reduced).
 * The caller must restrict this to reduced, free-space, point-dipole mode. */
int adda_cuda_green_point_fft_reduced(size_t gridX,size_t gridY,size_t gridZ,
                                     size_t boxX,size_t boxY,size_t boxZ,
                                     double dsX,double dsY,double dsZ,
                                     double wave_num,void *spectral_green_out);

/* CUDA reduction for cross-section diagnostics. Inputs pvec and Einc
 * are packed triplets of C99 float/double complex values. Coeffs are
 * double[3*nmat] and material is unsigned char[ndip].
 * mode 0: sum(coeff[mat,c] * |P[dip,c]|^2)
 * mode 1: sum(Im(P[dip,c] * conj(Einc[dip,c])))
 * mode 2: sum(Im(P[dip,c] * Einc[dip,c])).
 * The result is a real double. All reductions occur on device;
 * no C99 complex types cross into NVCC/MSVC. */
int adda_cuda_cross_sections_reduce(const void *pvec, const void *einc,
                                    const unsigned char *material, size_t ndip,
                                    const double *coeffs, size_t nmat,
                                    int mode, double *sum_out);

/* ADDA_LANIER_REFERENCE15X_V4
 * Homogeneous 3-D circulant preconditioner for the transformed ADDA system
 * A = I + S D S. The CPU builder precomputes six reduced inverse spectra
 * (1x or 1.5x auxiliary grid), which are uploaded once. Application stays
 * GPU-resident and owns its own auxiliary 3-D FFT independently of whether
 * the physical MatVec backend is full-grid, slice, or low-memory. */
int adda_cuda_lanier_init(size_t nx,size_t ny,size_t nz,
                          size_t rx,size_t ry,size_t rz,
                          const void *inverse6_reduced,size_t complex_count);
int adda_cuda_lanier_release(void);
int adda_cuda_lanier_apply(const void *src_id, const void *dst_id);
int adda_cuda_lanier_matvec_right(const void *src_id, const void *dst_id,
                                  int her, double *inprod);
int adda_cuda_lanier_matvec_congruence(const void *src_id, const void *dst_id,
                                       double *inprod);
int adda_cuda_lanier_axpy(const void *dst_id, const void *src_id,
                          double alpha_re, double alpha_im);

/* LANIER_FULL_TQC_V1: separate full preconditioner path. The current
 * lanier/lanier1x/lanier15x ABI above is preserved unchanged. */
typedef struct AddaCudaLanierFullPrediction {
    float features[18];
    float action[6];
    float alpha_re, alpha_im;
    float max_alpha_mag;
    float k_shift, l_shift, blend_weight, shift_radius;
    int occupied_count;
} AddaCudaLanierFullPrediction;

int adda_cuda_lanier_full_predict(const void *cc_sqrt, size_t complex_count,
                                  const unsigned char *material,
                                  const unsigned short *position, size_t ndip,
                                  int boxX, int boxY, int boxZ, double kd, double dipvol,
                                  const char *actor_path,
                                  AddaCudaLanierFullPrediction *out);
int adda_cuda_lanier_full_apply(const void *src_id, const void *dst_id);
int adda_cuda_lanier_full_matvec_right(const void *src_id, const void *dst_id,
                                       int her, double *inprod);
int adda_cuda_lanier_full_matvec_congruence(const void *src_id, const void *dst_id,
                                            double *inprod);
int adda_cuda_lanier_full_axpy(const void *dst_id, const void *src_id,
                               double alpha_re, double alpha_im);

/* LANIER_PARTITION_V2 support. A regional FULL6 preconditioner reuses the
 * normal Lanier storage but addresses a material-local bounding box. The
 * material projection restricts the physical MatVec rows to one partition,
 * yielding the diagonal block A_ii while retaining the full Green operator. */
int adda_cuda_lanier_set_region(int active_material,size_t x0,size_t y0,size_t z0);
int adda_cuda_set_material_projection(int active_material); /* -1 disables */

/* LANIER_NESTED / LANIER_MULTIZONE: fixed strict-mask block-Jacobi FULL6
 * preconditioner. One state is cached per ADDA domain block. The same ABI is
 * used for two-block nested particles and N-zone geometries (up to 60 zones). */
int adda_cuda_lanier_nested_init_slot(int slot,int active_material,
                                      size_t x0,size_t y0,size_t z0,
                                      size_t nx,size_t ny,size_t nz,
                                      size_t rx,size_t ry,size_t rz,
                                      const void *inverse6_reduced,size_t complex_count);
int adda_cuda_lanier_nested_release(void);
int adda_cuda_lanier_nested_apply(const void *src_id,const void *dst_id);
int adda_cuda_lanier_nested_matvec_right(const void *src_id,const void *dst_id,
                                         int her,double *inprod);
int adda_cuda_lanier_nested_matvec_congruence(const void *src_id,const void *dst_id,
                                              double *inprod);
int adda_cuda_lanier_nested_axpy(const void *dst_id,const void *src_id,
                                 double alpha_re,double alpha_im);

/* LANIER_MULTIZONE_SCHWARZ: fixed-order multiplicative Schwarz (forward
 * block Gauss--Seidel) using the same per-zone FULL6 states.  The operator is
 * nonsymmetric, therefore this V1 API intentionally exposes right
 * preconditioning only; no congruence/Hermitian-adjoint entry point is
 * provided. */
int adda_cuda_lanier_schwarz_apply(const void *src_id,const void *dst_id);
int adda_cuda_lanier_schwarz_matvec_right(const void *src_id,const void *dst_id,
                                          double *inprod);
int adda_cuda_lanier_schwarz_axpy(const void *dst_id,const void *src_id,
                                  double alpha_re,double alpha_im);

/* LANIER_MULTIZONE_SCHWARZ_REVERSE: same multiplicative Schwarz construction
 * as the forward mode, but the strict-mask FULL6 blocks are traversed in
 * descending ADDA-domain order N..1. It is a fixed nonsymmetric right
 * preconditioner. */
int adda_cuda_lanier_schwarz_reverse_apply(const void *src_id,const void *dst_id);
int adda_cuda_lanier_schwarz_reverse_matvec_right(const void *src_id,const void *dst_id,
                                                  double *inprod);
int adda_cuda_lanier_schwarz_reverse_axpy(const void *dst_id,const void *src_id,
                                          double alpha_re,double alpha_im);

/* LANIER_MULTIZONE_SCHUR V2.1: damped ordered nearest-neighbor approximate Schur-LDU
 * chain. Each strict-mask FULL6 block B_i receives one first-order interface
 * feedback term B_i A_i,i-1 B_i-1 A_i-1,i B_i. Domain IDs define the chain
 * order. This is a fixed nonsymmetric right preconditioner. */
int adda_cuda_lanier_schur_set_omega(double omega);
int adda_cuda_lanier_schur_prepare(void);
int adda_cuda_lanier_schur_apply(const void *src_id,const void *dst_id);
int adda_cuda_lanier_schur_matvec_right(const void *src_id,const void *dst_id,
                                        double *inprod);
int adda_cuda_lanier_schur_axpy(const void *dst_id,const void *src_id,
                                double alpha_re,double alpha_im);

/* LANIER_MULTIZONE_SCHWARZ_SYM: forward sweep followed immediately by the
 * reverse sweep (1..N..1). It uses the same strict-mask FULL6 blocks and the
 * same shared FFT grid/workspace as LANIER_MULTIZONE V2. V1 exposes it as a
 * fixed right preconditioner; no transpose/congruence assumption is made. */
int adda_cuda_lanier_schwarz_sym_apply(const void *src_id,const void *dst_id);
int adda_cuda_lanier_schwarz_sym_matvec_right(const void *src_id,const void *dst_id,
                                              double *inprod);
int adda_cuda_lanier_schwarz_sym_axpy(const void *dst_id,const void *src_id,
                                      double alpha_re,double alpha_im);

/* Register vectors used by the selected iterative solver and upload current
 * host values. The legacy entry point covers vec1..vec7; the list entry point
 * supports memory-reduced higher-order solvers. In list mode host_ids[0:2]
 * must be xvec,rvec and are mapped onto the existing MatVec staging buffers. */
int adda_cuda_iter_init(const void *xvec, const void *rvec, const void *pvec,
                        const void *vec1, const void *vec2, const void *vec3,
                        const void *vec4, const void *vec5, const void *vec6,
                        const void *vec7, const void *Avecbuffer);
int adda_cuda_iter_init_list(const void * const *host_ids, size_t count);
int adda_cuda_iter_upload_all(void);
int adda_cuda_iter_download_all(void);
int adda_cuda_iter_upload_one(const void *id);
int adda_cuda_iter_download_one(const void *id);
/* Release only solver-specific resident vectors. MatVec staging buffers and all
 * static CUDA/FFT data remain allocated, so ordinary MatVec() stays usable. */
int adda_cuda_iter_release(void);

/* cuBLAS reductions. dotu = sum(a*b). dotc matches ADDA nDotProd(a,b),
 * i.e. sum(a*conj(b)). Norm functions return the squared Hermitian norm. */
int adda_cuda_iter_dotu(const void *a_id, const void *b_id,
                        double *out_re, double *out_im);
int adda_cuda_iter_dotc(const void *a_id, const void *b_id,
                        double *out_re, double *out_im);
int adda_cuda_iter_dotu_self_norm2(const void *a_id,
                                   double *out_re, double *out_im,
                                   double *norm2);
int adda_cuda_iter_norm2(const void *a_id, double *norm2);

/* Vector kernels. Optional norm2 pointers may be NULL. Complex coefficients
 * cross the ABI as real/imaginary pairs. */
int adda_cuda_iter_copy(const void *a_id, const void *b_id);
int adda_cuda_iter_mult(const void *a_id, const void *b_id,
                        double cr, double ci);
int adda_cuda_iter_mult_self(const void *a_id, double cr, double ci);
int adda_cuda_iter_mult_self_conj(const void *a_id, double c);

int adda_cuda_iter_lincomb1(const void *a_id, const void *b_id, const void *c_id,
                            double c1r, double c1i, double *norm2);
int adda_cuda_iter_lincomb(const void *a_id, const void *b_id, const void *c_id,
                           double c1r, double c1i, double c2r, double c2i,
                           double *norm2);
int adda_cuda_iter_lincomb1_conj(const void *a_id, const void *b_id, const void *c_id,
                                 double c1r, double c1i, double *norm2);

int adda_cuda_iter_increm01(const void *a_id, const void *b_id,
                            double cr, double ci, double *norm2);
int adda_cuda_iter_increm10(const void *a_id, const void *b_id,
                            double cr, double ci, double *norm2);
int adda_cuda_iter_increm011(const void *a_id, const void *b_id, const void *c_id,
                             double c1r, double c1i, double c2r, double c2i,
                             double *norm2);
int adda_cuda_iter_increm110(const void *a_id, const void *b_id, const void *c_id,
                             double c1r, double c1i, double c2r, double c2i);
int adda_cuda_iter_increm111(const void *a_id, const void *b_id, const void *c_id,
                             double c1r, double c1i, double c2r, double c2i,
                             double c3r, double c3i);
int adda_cuda_iter_increm11_d_c(const void *a_id, const void *b_id,
                                double c1, double c2r, double c2i,
                                double *norm2);
int adda_cuda_iter_increm110_d_c_conj(const void *a_id, const void *b_id, const void *c_id,
                                      double c1, double c2r, double c2i,
                                      double *norm2);

void adda_cuda_matvec_free(void);
const char *adda_cuda_matvec_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* ADDA_CUDAMATVEC_BACKEND_H */
