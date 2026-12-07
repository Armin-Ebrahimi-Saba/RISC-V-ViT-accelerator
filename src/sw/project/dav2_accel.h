/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Driver for the student_gemm int8 GEMM accelerator (src/rtl/student/).
 *
 * The accelerator is optional: every entry point degrades to "not available"
 * so the same sources build and run unchanged on the host, in an RTL
 * simulation without the block, and on the FPGA with it.
 */

#ifndef DAV2_ACCEL_H
#define DAV2_ACCEL_H

#include <stdint.h>
#include "dav2.h"

/* Probe the hardware and latch its capabilities. Safe to call more than once.
 * Returns non-zero when a usable accelerator was found. */
int dav2_accel_init(void);

/* on != 0: run everything on the CPU. The next dav2_accel_init() reports no
 * accelerator, so every operator takes its CPU path (the arithmetic of
 * dav2_host, the plain host build). on == 0: probe the block again. Call
 * only between frames, with no job pending. */
void dav2_accel_force_cpu(int on);

/* Non-zero once dav2_accel_init() has found a usable accelerator and no bus
 * error has disabled it since. */
int dav2_accel_present(void);

/* Human-readable one-line summary for the boot log. */
void dav2_accel_report(void);

/* Computes acc[m*N + n] = sum_k a->v[n*K+k] * wt->w[m*K+k] in hardware.
 *
 * Returns 1 when the whole product was produced by the accelerator, 0 when it
 * declined (absent, or the shape/alignment is outside what it supports, or a
 * bus error occurred). On 0 the contents of acc are undefined and the caller
 * must run the software kernel instead. */
/* Per-weight-row accumulator statistics the GEMM job writes as it drains:
 * v[(tile*M + m)*2] = max, v[..+1] = min over that tile's rows. tiles = 0 when
 * the block produced none (absent, or a K-split job), in which case the
 * caller scans acc itself. Allocated from the arena inside the caller's
 * mark/release. */
typedef struct {
    const int32_t *v;
    int            tiles;
} dav2_accel_stats_t;

/* A statistics slot not yet written by a running job (see *_async below). */
#define DAV2_STATS_EMPTY_MAX ((int32_t)0x80000000)
#define DAV2_STATS_EMPTY_MIN ((int32_t)0x7fffffff)

int dav2_accel_qgemm(const dav2_tensor_t *a, const dav2_qw_t *wt, int32_t *acc,
                     dav2_accel_stats_t *st);

/* Convolution with the A matrix gathered in hardware from the NHWC int16
 * image img (h x w x C): acc[m][n], n = output pixel, as dav2_accel_qgemm
 * would produce for the im2col matrix. wt rows are k*k*C long, kernel
 * position major (ky, kx, c). C must be a multiple of 4. Statistics as for
 * dav2_accel_qgemm (none when K is split). 0 = declined, use im2col. */
int dav2_accel_conv(const int16_t *img, int h, int w, int C, int k, int stride,
                    int pad, const int8_t *wt, int M, int32_t *acc,
                    dav2_accel_stats_t *st);
/* Depthwise convolution on the block (CTRL.dw): acc[m][n], m < C channels,
 * n < oh*ow pixels. wt: C rows of dav2_accel_dw_row_bytes(k) bytes, tap j
 * of channel m at byte 2j, all other bytes 0. stats (or 0): for each
 * 128-pixel tile t, {max, min} of channel m at stats[2 (t C + m)]. Returns 0
 * if it did not run. */
int dav2_accel_dw_row_bytes(int k);
/* 2 x 2 max pooling, stride 2, no padding, on NHWC int16 (CTRL.pmax);
 * out is (h / 2) x (w / 2) x C. Needs C even and w C a multiple of 4.
 * Returns 1 when done, 0 when declined. */
int dav2_accel_maxpool2(const int16_t *in, int h, int w, int C, int16_t *out);
/* rows per tile: CAPS.NROWS (16 without the block) */
int dav2_accel_rows(void);
int dav2_accel_dwconv(const int16_t *img, int h, int w, int C, int k, int stride,
                      int pad, const int8_t *wt, int32_t *acc, int32_t *stats, int pitch);
/* pitch (G_PITCH): channels per pixel in memory when img points into a
 * wider image (a channel group); 0 = C. Declined (0) when the block lacks it. */
/* dav2_accel_dwconv with the statistics of tile t at stats + 2 t stats_rows
 * (stats_rows >= C, so a group's rows sit in a wider table), and with
 * cr_base >= 0 the result in the result RAM at word cr_base + m N + n
 * instead of acc (CTRL.onchip) */
int dav2_accel_dwconv_ex(const int16_t *img, int h, int w, int C, int k, int stride,
                         int pad, const int8_t *wt, int32_t *acc, int32_t *stats, int pitch,
                         int stats_rows, long cr_base);
int dav2_accel_gpitch_ok(void);
/* the following convolution jobs (dav2_accel_conv*) read the image with
 * this many channels per pixel (G_PITCH): img points at the first channel
 * of a range of a wider image; 0 = the image has exactly C channels */
void dav2_accel_conv_pitch(int pitch);

/* Requantisation job: out[n][m] = sat14((acc[m][n]*mult + 2^(sh-1)) >> sh + bias)
 * with params[3m] = mult, [3m+1] = shift, [3m+2] = bias. M must be even.
 * *amax_out receives the largest |out| written (the block tracks it), or -1
 * if it is not available. Returns 1 when done in hardware, 0 when the
 * caller must do it. */
int dav2_accel_requant(const int32_t *acc, int N, int M, const int32_t *params,
                       int16_t *out, int32_t *amax_out);

/* The same product on raw pointers with explicit row strides (bytes; 0 =
 * contiguous), for operands that are slices of larger tensors -- attention
 * reads q, k and v out of the qkv tensor this way. K must be a multiple of 4
 * and at most CAPS.KMAX; all pointers 4-byte aligned. Same return contract. */
int dav2_accel_gemm_raw(const int16_t *a, uint32_t a_stride,
                        const int8_t *w, uint32_t w_stride,
                        int32_t *acc, int N, int K, int M);

/* Software reference for the same product and the same acc layout. Exposed so
 * dav2_accel_check() can compare the two. */
int dav2_accel_bigcheck(int N, int K, int M);
void dav2_qgemm_cpu(const int16_t *av, const int8_t *w, int32_t *acc,
                    int n, int k, int m);

/* Runs a small GEMM through both paths and compares them element by element.
 * Returns 0 on match, or the number of mismatching elements. Called once at
 * start-up so a broken accelerator is caught before the model runs, rather
 * than showing up as a subtly wrong depth map. */
int dav2_accel_check(void);

/* ---- asynchronous use ---------------------------------------------------
 *
 * The *_async variants behave like their synchronous twins, except that the
 * LAST job of the operation may be left running: they then return 2
 * instead of 1. Until dav2_accel_finish() has returned 1, the outputs of
 * that last job are not all there -- but a GEMM job writes each weight
 * row's accumulators and then its {max, min} statistics in row order, so a
 * caller may consume rows whose statistics have appeared (see dav2_qgemm).
 * dav2_accel_finish() returns 0 if the job failed; the caller then redoes
 * the work on the CPU. Starting any other accelerator operation settles a
 * pending job first, so at most one is ever outstanding. */
int dav2_accel_qgemm_async(const dav2_tensor_t *a, const dav2_qw_t *wt, int32_t *acc,
                           dav2_accel_stats_t *st);
/* in_relu: the block applies ReLU to the image while it gathers it
 * (CTRL.grelu); 0 (declined) when it cannot. */
int dav2_accel_conv_async(const int16_t *img, int h, int w, int C, int k, int stride,
                          int pad, const int8_t *wt, int M, int32_t *acc,
                          dav2_accel_stats_t *st, int in_relu);
int dav2_accel_gemm_raw_async(const int16_t *a, uint32_t a_stride,
                              const int8_t *w, uint32_t w_stride,
                              int32_t *acc, int N, int K, int M);
/* Rows m0..m0+mc of a requantisation (mc even, <= CAPS.KMAX/2); *amax is
 * raised to the largest |out| once the job has been collected. */
/* Optional epilogue of a requantisation job (CTRL.add / CTRL.relu):
 *   add:  out = sat14(apply(x[n][m], mx, sx) + apply(h, mh, sh)), x laid out
 *         like out (rows M int16 apart); h the plain requantised value
 *   relu: out = max(out, 0)
 * apply(v, mult, shift) is apply_multiplier in dav2_ops.c. With add, a chunk
 * is at most CAPS.KMAX/4 rows. */
typedef struct {
    const int16_t *x;
    int32_t        mx, mh;
    int            sx, sh;
    int            add, relu;
    /* CTRL.lut: out = lut[v + 8192] after add and ReLU (GELU). lut holds
     * 16384 int16 (32 kB, 4-byte aligned). lut_load: the block reads the
     * table first; set it on the first job of a GEMM only, the table is
     * kept for later jobs. */
    const int16_t *lut;
    int            lut_load;
    /* CTRL.ostats: each output row n's {max, min} of this job's columns,
     * as one word (max in bits 31:16), at ostats[n]. */
    uint32_t      *ostats;
    /* with ostats, CTRL.osums: four words per row at ostats[4n]: {max, min},
     * the row's sum, its sum of squares (bits 31:0, then 63:32) */
    int            osums;
    /* CTRL.onchip: the input is the result the last GEMM left in the
     * block's result RAM (dav2_accel_qgemm_onchip_async), not acc */
    int            onchip;
    /* with lut: the table is the 257-point interpolating one (CTRL.lutint,
     * 256 words, word i = {L[i+1], L[i]}); see dav2_accel_lutint_ok */
    int            lut_int;
    /* CTRL.dpar: the parameters of row m (m0 + i of the chunk) are derived
     * from the range table the last GEMM loaded (dav2_accel_rng_next):
     * mult = mulh(S_m, dp_fk) >> dp_r, shift = dp_shift, bias =
     * (mulh(B_m, dp_gb) + 2^(dp_k-1)) >> dp_k, or 0 with dp_nob; the
     * parameter array is not read */
    int            dpar;
    int32_t        dp_fk, dp_gb;
    int            dp_shift, dp_r, dp_k, dp_nob;
    /* CTRL.msums: each m's sum over the job's rows n of the final values,
     * M int32 at msums (instead of ostats; the job must be one n-tile) */
    int32_t       *msums;
    /* CTRL.nparam: parameter row n for output row n (N rows, not M) */
    int            nparam;
    /* CTRL.sat16: saturate at +-32767 (not with lut or add) */
    int            sat16;
    /* RQ_CLAMP: out = min(out, clamp_hi) after the ReLU (ReLU6 with relu) */
    int            clamp;
    int32_t        clamp_hi;
} dav2_rq_epi_t;
/* A GEMM whose int32 result stays in the block's result RAM (CTRL.onchip,
 * CAPS bit 28): N <= CAPS.NROWS, N*M <= DAV2_ACCEL_CR_WORDS. Only the row
 * statistics come back (st, as for dav2_accel_qgemm_async); the next
 * requantisation must read it with epi.onchip. 0 when not possible. */
#define DAV2_ACCEL_CR_WORDS 131072
int dav2_accel_onchip_ok(void);
int dav2_accel_qgemm_onchip_async(const dav2_tensor_t *a, const dav2_qw_t *wt,
                                  dav2_accel_stats_t *st);
/* A convolution (as dav2_accel_conv_async) whose result stays in the
 * result RAM: acc[m][n] at word m*N + n. Only when all k*k positions fit one
 * job and N*M <= DAV2_ACCEL_CR_WORDS; the statistics come back in st.
 * 0 when not possible. */
int dav2_accel_conv_onchip_async(const int16_t *img, int h, int w, int C, int k, int stride,
                                 int pad, const int8_t *wt, int M, dav2_accel_stats_t *st,
                                 int in_relu);
/* Non-zero if gather jobs can apply ReLU to the image (CAPS bit 31). */
int dav2_accel_grelu_ok(void);
/* Non-zero if the block writes output row statistics (CAPS bit 27). */
int dav2_accel_ostats_ok(void);
int dav2_accel_osums_ok(void);
/* Non-zero if the block has the lookup table (CAPS bit 24) and its boot
 * self-test passed. */
int dav2_accel_lut_ok(void);
/* A requantisation over int16 input (CTRL.a16): out[n][m] = sat14(round(
 * in[m][n] * mult_m / 2^shift_m) + bias_m), in rows of N int16 (N even),
 * out rows of M int16 (M even). Synchronous. Returns 0 when the block
 * lacks the mode (CAPS bit 25) or the shape; *amax gets the largest |out|. */
/* GEMM with int16 weights (CTRL.w16): acc[m][n] = sum_k a[n][k] w[m][k],
 * strides in bytes (0 = contiguous). stats, if given, receives each row's
 * {max, min} (N <= CAPS.NROWS). Left running like the other _async calls;
 * 0 when the block lacks the mode (CAPS bit 26) or the shape. */
int dav2_accel_w16_ok(void);
int dav2_accel_gemm16_async(const int16_t *a, uint32_t a_stride,
                            const int16_t *w, uint32_t w_stride,
                            int32_t *acc, int N, int K, int M, int32_t *stats);
/* the same with the weights shifted right by wsh (arithmetic) as they
 * enter the multipliers (CTRL.wsh); 0 (declined) without that feature */
int dav2_accel_gemm16_shift_async(const int16_t *a, uint32_t a_stride,
                                  const int16_t *w, uint32_t w_stride, int wsh,
                                  int32_t *acc, int N, int K, int M, int32_t *stats);
/* Non-zero if the block shifts int16 weights (CTRL.wsh) and has the
 * interpolating lookup table (CTRL.lutint); no CAPS bits, found by the
 * boot self-tests. */
int dav2_accel_wsh_ok(void);
int dav2_accel_lutint_ok(void);
/* LERP job (CTRL.lerp, found by a self-test): out[e] = t[e] + (((b[e] -
 * t[e]) * w) >> 8) for e < n (n a multiple of 4, at most CAPS.KMAX), with
 * b = t + row_stride bytes; row_stride a non-zero multiple of 4. Left
 * running (collect with dav2_accel_finish); 0 when declined. */
int dav2_accel_lerp_ok(void);
/* The attention's matrices in the result RAM (CTRL.onchip), at word
 * cr_base: an int16-weight GEMM that drains there (acc[m][n] at cr_base +
 * m*N + n; the statistics still go to stats), and the requantisations
 * that read their input from there. Left running; 0 when declined. */
int dav2_accel_gemm16_cr_async(const int16_t *a, uint32_t a_stride, const int16_t *w,
                               uint32_t w_stride, int wsh, uint32_t cr_base,
                               int N, int K, int M, int32_t *stats);
int dav2_accel_requant_lut_cr_async(uint32_t cr_base, int N, int M, const int32_t *params,
                                    int16_t *out, int out_stride, const int16_t *lut,
                                    int lut_load);
int dav2_accel_requant_stride_cr_async(uint32_t cr_base, int N, int M, const int32_t *params,
                                       int16_t *out, int out_stride);
/* out[n][m] = in[m][n] for int16 activations (|v| <= 8191): an int16-input
 * requantisation with identity parameters. M rows of N int16, in_pitch
 * bytes apart; output rows out_stride int16 apart. N, M even, M <= 256.
 * Left running (dav2_accel_finish); 0 when declined. */
int dav2_accel_transpose16_async(const int16_t *in, uint32_t in_pitch, int N, int M,
                                 int16_t *out, int out_stride);
/* The LayerNorm job (CTRL.ln, CAPS bit 23), in two phases that must run
 * one right after the other. Phase A: N tokens (N <= CAPS.NROWS) of C
 * int16 channels (C even, <= KMAX) at x, rows x_pitch bytes apart; per
 * token {mult, shift, bias} in tokpar; gamma g and beta b, C int32 each.
 * zq = sat14(round(x mult / 2^shift) + bias) stays in the block; ymax is
 * the largest |((z (g_c zs)) >> 31) + b_c| over each channel's extremes
 * z of zq (zs < 2^25). Phase B: G_c = mulh(g_c << 12, fm) >> rr,
 * B_c = (mulh(b_c, invm) + 2^(bsr-1)) >> bsr, out[t][c] = sat14(round(zq
 * G_c / 2^shift) + B_c), rows out_pitch bytes apart; amax the largest
 * |out|. Both wait for the job; 0 when declined or failed (then nothing
 * of the output may be used). */
int dav2_accel_ln_ok(void);
/* The range unit (CTRL.rng, CAPS bit 22). Armed for the next GEMM
 * operation (dav2_accel_qgemm_async, _onchip_async, dav2_accel_conv_async,
 * _onchip_async); its first job loads the table: per weight row the
 * scale s and the bias b as {m, sh} pairs, aligned to the exponents es,
 * eb (align(x, e) = x.m >> (x.sh - e)); every row's accumulator extremes
 * then give hv = mulh(max, S) + bv, lv = mulh(min, S) + bv with
 * bv = mulh(B, beta_m) >> beta_sh. dav2_accel_rng_get, after the
 * operation has finished: vmax = max(0, all hv), vmin = min(0, all lv);
 * 0 when the operation did not run with the range unit (declined, M over
 * 2048, a split convolution). */
typedef struct {
    const dav2_xf_t *s, *b;         /* b may be NULL */
    int              es, eb;
    int32_t          beta_m;
    int              beta_sh;       /* 0..31 */
} dav2_accel_rng_t;
int  dav2_accel_rng_ok(void);
/* The softmax's normalisation (CAPS bit 21). dav2_accel_exp_async: the
 * exponential job (dav2_accel_requant_lut_async's arithmetic, input from
 * acc, or from the result RAM at word cr_base when acc is NULL) that also
 * writes each column m's sum over the N rows to msums (M int32; N <=
 * CAPS.NROWS). dav2_accel_norm16_async: out[n][m] = sat15(round(pt[m][n]
 * mult_n / 2^shift_n) + bias_n) with the parameter row per n (N rows),
 * pt rows pt_pitch bytes apart, out rows out_stride int16 apart; the
 * columns M..out_stride-1 are not written. Both left running; 0 when
 * declined. */
int dav2_accel_smx_ok(void);
/* The HLERP job (CTRL.hlerp, CAPS bit 20): the horizontal step of a
 * bilinear upsampling. w source pixels of C int16 channels at src (pixels
 * src_pitch bytes apart; w <= CAPS.NROWS, C even); per output pixel j a
 * table row {x0 | x1 << 16, 0, wx}; out pixel j (out_pitch bytes apart)
 * = per channel a + (((b - a) * wx) >> 8), a from x0, b from x1, which is
 * (a (256 - wx) + b wx) >> 8. ow <= KMAX/2. Left running; 0 declined. */
int dav2_accel_hlerp_ok(void);
/* The VADD job (CTRL.vadd, CAPS bit 20): out[i] = sat14(round(a[i] ma /
 * 2^sa) + round(b[i] mb / 2^sb)) for n int16 (n a multiple of 4, at most
 * KMAX), the requantisation's add; *amax is raised to the largest |out|
 * (when the job is collected). Left running; 0 when declined. */
int dav2_accel_vadd_ok(void);
int dav2_accel_vadd_async(const int16_t *a, const int16_t *b, int16_t *out, int n,
                          int32_t ma, int sa, int32_t mb, int sb, int32_t *amax);
int dav2_accel_hlerp_async(const int16_t *src, uint32_t src_pitch, int w, int C,
                           const int32_t *tab, int ow, int16_t *out, uint32_t out_pitch);
int dav2_accel_exp_async(const int32_t *acc, uint32_t cr_base, int N, int M,
                         const int32_t *params, int16_t *out, int out_stride,
                         const int16_t *lut, int lut_load, int32_t *msums);
int dav2_accel_norm16_async(const int16_t *pt, uint32_t pt_pitch, int N, int M,
                            const int32_t *params, int16_t *out, int out_stride);
void dav2_accel_rng_next(const dav2_accel_rng_t *r);
int  dav2_accel_rng_get(int64_t *vmax, int64_t *vmin);
int dav2_accel_ln_a(const int16_t *x, uint32_t x_pitch, int N, int C, const int32_t *tokpar,
                    const int32_t *g, const int32_t *b, uint32_t zs, uint64_t *ymax);
int dav2_accel_ln_b(int N, int C, int16_t *out, uint32_t out_pitch, int32_t fm, int32_t invm,
                    int shift, int rr, int bsr, int32_t *amax);
int dav2_accel_lerp_async(const int16_t *t, uint32_t row_stride, int16_t *out, int n, int w);
/* dav2_accel_requant with output rows out_stride int16 apart (instead of
 * M): writes into a slice of a wider tensor. */
int dav2_accel_requant_stride(const int32_t *acc, int N, int M, const int32_t *params,
                              int16_t *out, int out_stride, int32_t *amax);
/* the same, one chunk (M <= CAPS.KMAX/2), left running: collect it with
 * dav2_accel_finish; 0 when declined */
int dav2_accel_requant_stride_async(const int32_t *acc, int N, int M, const int32_t *params,
                                    int16_t *out, int out_stride);
int dav2_accel_requant16(const int16_t *in, int N, int M, const int32_t *params,
                         int16_t *out, int32_t *amax, uint32_t *ostats);
/* Requantisation through the lookup table (CTRL.lut, CAPS bit 24):
 * out[n * out_stride + m] = lut[sat14(...)] for acc[m][n] as in
 * dav2_accel_requant; with lut_load the table (16384 int16, lut[x + 8192]
 * for x in -8192..8191) is loaded first, otherwise the block's table is
 * used. M even and at most CAPS.KMAX/2. Left running (collect with
 * dav2_accel_finish); 0 when declined. */
int dav2_accel_requant_lut_async(const int32_t *acc, int N, int M, const int32_t *params,
                                 int16_t *out, int out_stride, const int16_t *lut,
                                 int lut_load);

int dav2_accel_requant_rows_async(const int32_t *acc, int N, int M, int m0, int mc,
                                  const int32_t *params, int16_t *out, int32_t *amax,
                                  const dav2_rq_epi_t *epi);
int dav2_accel_finish(void);
int dav2_accel_busy(void);      /* a job is pending and still running */

#endif /* DAV2_ACCEL_H */
