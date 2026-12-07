/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Quantised kernels. See dav2.h for the numeric contract.
 *
 * Everything the network is built from lives here: the arena allocator, the
 * fixed-point helpers, GEMM, LayerNorm, GELU, residual add and the bilinear
 * resampler. dav2_engine.c composes these into layers; it never touches a
 * number itself.
 *
 * Terms:
 *   quantised   stored as a small integer plus one float scale: real = q*scale
 *   requantise  turn an int32 accumulator (the sum of many int8*int16
 *               products) back into a 14-bit int16 activation, using a
 *               precomputed (multiplier, shift) pair instead of a float divide
 *   GEMM        general matrix multiply, C = A * W^T; every linear layer,
 *               attention projection and MLP is one
 *   arena       bump allocator over a DDR3 region: alloc moves a pointer up,
 *               release moves it back to a saved mark
 *
 * Every GEMM goes through dav2_qgemm(), which asks the accelerator first and
 * falls back to dav2_qgemm_cpu() if it declines. Both produce the same int32
 * accumulators, so the requantisation after them is common code and the
 * result is bit-identical whichever ran.
 */

/* The build flow compiles every file with -Os. That is right for the boot
 * code and wrong for these loops, which are where the CPU spends every cycle
 * it does not spend waiting for the accelerator. -O2 here only; program
 * memory (224 kB) has room. */
#pragma GCC optimize ("O2")

#include "dav2.h"
#include "dav2_accel.h"
#include "dav2_gelu_phi.h"

#include <stdio.h>
#include <string.h>

/* ------------------------------------------------------------- profiler */

const char *const dav2_prof_name[DAV2_PROF_N] = {
    "gemm (accelerator)", "gemm (cpu)", "requantise", "attention",
    "layernorm", "gelu", "add/relu", "im2col", "interpolate", "other",
};
static uint64_t prof_acc[DAV2_PROF_N];
static uint64_t sub_acc[DAV2_SUB_N];
void     dav2_prof_reset(void)
{
    memset(prof_acc, 0, sizeof prof_acc);
    memset(sub_acc, 0, sizeof sub_acc);
}
void     dav2_prof_add(int b, uint64_t c)      { prof_acc[b] += c; }
uint64_t dav2_prof_get(int b)                  { return prof_acc[b]; }
const char *const dav2_sub_name[DAV2_SUB_N] = {
    "ln stats", "ln gamma/beta", "ln requant", "rq range", "rq params",
    "att prep q,k", "att prep v", "att softmax", "att normalise", "att wait",
    "gelu table",
};
void     dav2_sub_add(int d, uint64_t c)       { sub_acc[d] += c; }
uint64_t dav2_sub_get(int d)                   { return sub_acc[d]; }
#define SUB_START()       uint64_t sub_t0 = dav2_cycles()
#define SUB_LAP(d)        do { uint64_t sub_t1 = dav2_cycles(); \
                               dav2_sub_add((d), sub_t1 - sub_t0); sub_t0 = sub_t1; } while (0)
#define PROF_START()      uint64_t prof_t0 = dav2_cycles()
#define PROF_STOP(b)      dav2_prof_add((b), dav2_cycles() - prof_t0)
/* ------------------------------------------------------ copies, scratch */

/* libsys's memcpy copies one byte per iteration, and on this SoC the CPU has
 * no data cache of its own: every byte is a full bus transaction to the DDR3
 * block cache. The engine copies tens of megabytes per frame (im2col alone
 * gathers 36 MB), so a word-wise copy is a 4x win on all of it. Both ends
 * are int16 tensors from a 16-byte aligned arena, so the word path is the
 * common case; the byte tail handles odd element counts. */
void dav2_copy16(int16_t *dst, const int16_t *src, size_t n)
{
    if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0) {
        uint32_t *d = (uint32_t *)dst;
        const uint32_t *q = (const uint32_t *)src;
        size_t w = n >> 1;
        for (; w >= 4; w -= 4) {
            uint32_t a = q[0], b = q[1], c = q[2], e = q[3];
            d[0] = a; d[1] = b; d[2] = c; d[3] = e;
            d += 4; q += 4;
        }
        for (; w; w--) *d++ = *q++;
        if (n & 1) *(int16_t *)d = *(const int16_t *)q;
        return;
    }
    for (; n; n--) *dst++ = *src++;
}

void dav2_zero16(int16_t *dst, size_t n)
{
    if (((uintptr_t)dst & 3u) == 0) {
        uint32_t *d = (uint32_t *)dst;
        for (size_t w = n >> 1; w; w--) *d++ = 0;
        if (n & 1) *(int16_t *)d = 0;
        return;
    }
    for (; n; n--) *dst++ = 0;
}

/* On-chip scratch memory. The program's own RAM is block RAM with single-
 * cycle access; the activation arena is DDR3 behind a 16 kB direct-mapped
 * cache. Anything reused many times inside an operator -- a tile of
 * activations, the q/k/v of one attention head -- is copied here first.
 * Users never overlap in time, so one buffer serves them all. */
int16_t dav2_scratch[DAV2_SCRATCH_ELEMS] __attribute__((aligned(16)));
uint8_t dav2_boot_pool[DAV2_BOOT_POOL] __attribute__((aligned(16)));

#define PROF_LAP(b)       do { uint64_t prof_t1 = dav2_cycles(); \
                               dav2_prof_add((b), prof_t1 - prof_t0); \
                               prof_t0 = prof_t1; } while (0)

/* Build with -DDAV2_TRACE to print the dynamic range of every intermediate
 * tensor. Invaluable when a quantised network goes wrong, because the failure
 * always shows up first as a scale that runs away. */
#ifdef DAV2_TRACE
#include <stdio.h>
#include <math.h>
/* Host-only: a scale as a double, for printing. */
static double xf_d(dav2_xf_t a) { return ldexp((double)a.m, -a.sh); }
double dav2_mac_count = 0.0;      /* total multiply-accumulates, for costing */
double dav2_elem_count = 0.0;     /* total requantised output elements */
static const char *trace_tag = "?";
void dav2_trace_tag(const char *t) { trace_tag = t; }
static void trace_tensor(const char *op, const dav2_tensor_t *t)
{
    int32_t lo = 0, hi = 0;
    const int total = t->n * t->c;
    for (int i = 0; i < total; i++) {
        if (t->v[i] > hi) hi = t->v[i];
        if (t->v[i] < lo) lo = t->v[i];
    }
    printf("    %-12s %-8s n=%-6d c=%-5d q=[%6d,%6d] scale=%.6g real_max=%.6g\n",
           trace_tag, op, t->n, t->c, lo, hi, xf_d(t->scale),
           (double)(hi > -lo ? hi : -lo) * xf_d(t->scale));
}
/* Dump a dequantised tensor for offline comparison against the numpy
 * blueprint. Host-only; the target build compiles this away. */
void dav2_dump(const char *path, const dav2_tensor_t *t)
{
    FILE *f = fopen(path, "wb");
    if (!f) return;
    const int total = t->n * t->c;
    for (int i = 0; i < total; i++) {
        float v = (float)((double)t->v[i] * xf_d(t->scale));
        fwrite(&v, sizeof(float), 1, f);
    }
    fclose(f);
    printf("    dumped %s (%d x %d)\n", path, t->n, t->c);
}
#else
#define trace_tensor(op, t) ((void)0)
void dav2_trace_tag(const char *t) { (void)t; }
void dav2_dump(const char *path, const dav2_tensor_t *t) { (void)path; (void)t; }
#endif

uint32_t dav2_ln_eps_bits = 0x358637bdu;   /* 1e-6f */

/* ------------------------------------------------------------------ arena */

static uint8_t *arena_base;
static size_t   arena_size, arena_used, arena_high;

/* Set when an allocation fails. On the target a NULL dereference just hangs
 * the core, which is expensive to diagnose over JTAG, so the failure is
 * recorded and checked by the caller instead. */
int dav2_arena_failed;

void dav2_arena_init(void *base, size_t bytes)
{
    arena_base = (uint8_t *)base;
    arena_size = bytes;
    arena_used = 0;
    arena_high = 0;
    dav2_arena_failed = 0;
}

void *dav2_arena_alloc(size_t bytes)
{
    bytes = (bytes + 15u) & ~(size_t)15u;
    if (arena_used + bytes > arena_size) {
        dav2_arena_failed = 1;
        return 0;
    }
    void *p = arena_base + arena_used;
    arena_used += bytes;
    if (arena_used > arena_high)
        arena_high = arena_used;
    return p;
}

size_t dav2_arena_mark(void)        { return arena_used; }
void   dav2_arena_release(size_t m) { arena_used = m; }
size_t dav2_arena_peak(void)        { return arena_high; }

dav2_tensor_t dav2_tensor_new(int n, int c)
{
    dav2_tensor_t t;
    t.n = n;
    t.c = c;
    t.scale = XF_ONE;
    t.amax_q = -1;
    t.rst = 0;
    t.rsum = 0;
    t.v = (int16_t *)dav2_arena_alloc((size_t)n * (size_t)c * sizeof(int16_t));
    return t;
}

/* ---------------------------------------------------- fixed-point helpers */


static inline int32_t apply_multiplier(int32_t acc, int32_t mult, int shift)
{
    /* round(acc * mult / 2^shift), exactly, without a 64-bit shift.
     *
     * The multiplier is a normalised dav2_xf_t mantissa, in [2^30, 2^31),
     * so the shift is 31..62 for factors below 1 and smaller for larger
     * factors. Two straight-line cases cover everything this engine does;
     * on the CV32E40P a taken branch costs ~4 cycles, as much as the
     * multiply itself, so both are written without one.
     *
     * shift >= 33: the rounding constant 2^(shift-1) lies entirely in the
     * high word of the product, and the low word only adds a fraction below
     * one to a value that is then floored:
     *     (acc*mult + 2^(s-1)) >> s  ==  (hi + 2^(s-33)) >> (s-32).
     *
     * 1 <= shift <= 32 (the residual adds, factors near 1): add the rounding
     * constant to the low word, carry into the high word, and assemble the
     * shifted result from both halves. ">> (s-1) >> 1" is ">> s" that is
     * also defined for s == 32. */
    int32_t  hi = (int32_t)(((int64_t)acc * (int64_t)mult) >> 32);   /* mulh */
    if (shift >= 33)
        return (hi + (1 << (shift - 33))) >> (shift - 32);
    uint32_t lo  = (uint32_t)acc * (uint32_t)mult;                   /* mul  */
    if (shift == 0)                       /* factor >= 1 with no fraction bits */
        return (int32_t)lo;
    uint32_t lo2 = lo + (1u << (shift - 1));
    hi += (lo2 < lo);
    return (int32_t)(((uint32_t)hi << (32 - shift)) | ((lo2 >> (shift - 1)) >> 1));
}

/* The elementwise operators below read and write two int16 per 32-bit word
 * wherever the buffers allow it (they always do: the arena is 16-byte aligned
 * and every tensor here has an even element count). On this core each load
 * or store is a bus transaction of ~8 cycles, so halving them is the single
 * biggest lever these loops have. Results are the same as the scalar code. */
static inline int32_t lo16(uint32_t w) { return (int32_t)(int16_t)(w & 0xffffu); }
static inline int32_t hi16(uint32_t w) { return (int32_t)(int16_t)(w >> 16); }
static inline uint32_t pack16(int32_t lo, int32_t hi)
{
    return ((uint32_t)(uint16_t)lo) | ((uint32_t)(uint16_t)hi << 16);
}
static inline int words_ok(const void *p, const void *q, const void *r, int total)
{
    return ((((uintptr_t)p | (uintptr_t)q | (uintptr_t)r) & 3u) == 0) && (total & 1) == 0;
}

static inline int16_t sat_act(int32_t v)
{
    if (v >  DAV2_ACT_QMAX) return (int16_t) DAV2_ACT_QMAX;
    if (v < -DAV2_ACT_QMAX) return (int16_t)-DAV2_ACT_QMAX;
    return (int16_t)v;
}



/* ------------------------------------------------------------ embedding */

/* v * s * 2^k rounded half away from zero, v an int16-range value. */
static inline int64_t mul_xf_round(int32_t v, dav2_xf_t s, int k)
{
    int64_t p = (int64_t)v * s.m;
    int32_t sh = s.sh - k;
    if (sh <= 0)
        return p * ((int64_t)1 << (-sh > 20 ? 20 : -sh));
    if (sh > 62)
        return 0;
    int64_t a = p < 0 ? -p : p;
    a = (a + ((int64_t)1 << (sh - 1))) >> sh;
    return p < 0 ? -a : a;
}

/* dav2_embed_tokens in the usual case, |token| < 2^30 in Q24 (the shift r
 * below is 0): the tokens as int32, channel-major (v[c][n]), and the
 * patches two per word. The second pass, out[n][c] = sat(round(v[c][n] *
 * om / 2^osh)), is the requantisation job's arithmetic with mult om,
 * shift osh and bias 0 for every channel, so the block does it from this
 * layout and also gives each token's extremes and sums (rst, rsum), which
 * the first LayerNorm would otherwise compute. On a decline the CPU runs
 * the same arithmetic. The result is the general code's. Returns 0,
 * having written nothing to out, when a token is too large or the layout
 * does not allow words. */
static inline int32_t embed_mag(int32_t pv, uint32_t pm, uint32_t rnd, int psh)
{
    const uint32_t u = pv < 0 ? (uint32_t)-pv : (uint32_t)pv;
    const uint32_t lo = u * pm;
    uint32_t hi = (uint32_t)(((uint64_t)u * pm) >> 32);         /* mulhu */
    const uint32_t lo2 = lo + rnd;
    hi += lo2 < lo;
    const uint32_t mag = (hi << (32 - psh)) | ((lo2 >> (psh - 1)) >> 1);
    return pv < 0 ? -(int32_t)mag : (int32_t)mag;
}

/* |v| < 2^30 for v = s + p, with s and p below 2^30 in magnitude (so the
 * 32-bit sum is exact): as a bit pattern, bit 31 of the result is set
 * when one of the three is out of range. The sums wrap instead of
 * overflowing; a wrapped sum is then out of range itself or s or p is. */
static inline uint32_t embed_bad(int32_t s, int32_t p, int32_t v)
{
    return ((uint32_t)s + (1u << 30)) | ((uint32_t)p + (1u << 30))
         | ((uint32_t)v + ((1u << 30) - 1u));
}

static int embed_tokens_words(const dav2_tensor_t *patches, const int32_t *cls,
                              const int32_t *pos, dav2_tensor_t *out,
                              uint32_t *rst_want, uint32_t *rsum_want)
{
    const int C = patches->c, N = patches->n + 1;
    const int psh = patches->scale.sh - DAV2_POS_Q;
    if (psh < 16 || psh > 32 || (C & 1)
        || ((((uintptr_t)patches->v) | ((uintptr_t)out->v)) & 3u))
        return 0;
    const size_t mark = dav2_arena_mark();
    int32_t *v = (int32_t *)dav2_arena_alloc((size_t)N * C * sizeof(int32_t));
    if (!v) { dav2_arena_release(mark); return 0; }
    const uint32_t pm = (uint32_t)patches->scale.m;
    const uint32_t rnd = 1u << (psh - 1);
    /* bit 31 of bad: a value out of range; bits 0..29 of amax: the largest
     * magnitude (valid when bad's bit 31 is clear) */
    uint32_t bad = 0, amax = 0;
    for (int i = 0; i < C; i++) {
        const int32_t x = (int32_t)((uint32_t)cls[i] + (uint32_t)pos[i]);
        bad |= embed_bad(cls[i], pos[i], x);
        const uint32_t a = x < 0 ? (uint32_t)-x : (uint32_t)x;
        if (a > amax) amax = a;
        v[(size_t)i * N] = x;
    }
    const uint32_t *pw = (const uint32_t *)patches->v;
    for (int t = 1; t < N; t++) {
        const uint32_t *pr = pw + (size_t)(t - 1) * (C >> 1);
        const int32_t *ps = pos + (size_t)t * C;
        for (int c = 0; c < C; c += 2) {
            const uint32_t w = pr[c >> 1];
            int32_t *vc = v + (size_t)c * N + t;
            const int32_t s0 = embed_mag(lo16(w), pm, rnd, psh);
            const int32_t p0 = ps[c];
            const int32_t x0 = (int32_t)((uint32_t)s0 + (uint32_t)p0);
            bad |= embed_bad(s0, p0, x0);
            const uint32_t a0 = x0 < 0 ? (uint32_t)-x0 : (uint32_t)x0;
            if (a0 > amax) amax = a0;
            vc[0] = x0;
            const int32_t s1 = embed_mag(hi16(w), pm, rnd, psh);
            const int32_t p1 = ps[c + 1];
            const int32_t x1 = (int32_t)((uint32_t)s1 + (uint32_t)p1);
            bad |= embed_bad(s1, p1, x1);
            const uint32_t a1 = x1 < 0 ? (uint32_t)-x1 : (uint32_t)x1;
            if (a1 > amax) amax = a1;
            vc[N] = x1;
        }
    }
    if ((bad >> 31) || amax >= (1u << 30)) {
        dav2_arena_release(mark);
        return 0;
    }

    /* the general code's scale for r = 0 */
    dav2_xf_t out_scale = amax ? xf_div(xf_norm(amax, DAV2_POS_Q),
                                        xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    int32_t om; int osh;
    xf_to_mult(xf_div(xf_norm(1, DAV2_POS_Q), out_scale), &om, &osh);
    int32_t omax = -1;
    int32_t *par = (int32_t *)dav2_arena_alloc((size_t)C * 3 * sizeof(int32_t));
    const int sums = rst_want && rsum_want && dav2_accel_ostats_ok() && dav2_accel_osums_ok();
    uint32_t *st = sums ? (uint32_t *)dav2_arena_alloc((size_t)N * 4 * sizeof(uint32_t)) : 0;
    if (par && C <= 1024) {
        for (int c = 0; c < C; c++) {
            par[3 * c] = om;
            par[3 * c + 1] = osh;
            par[3 * c + 2] = 0;
        }
        dav2_rq_epi_t epi;
        memset(&epi, 0, sizeof epi);
        epi.ostats = st;
        epi.osums = st != 0;
        int32_t am = 0;
        if (dav2_accel_requant_rows_async(v, N, C, 0, C, par, out->v, &am, st ? &epi : 0)
            && dav2_accel_finish())
            omax = am;
    }
    if (omax < 0) {
        st = 0;
        omax = 0;
        for (int n = 0; n < N; n++) {
            uint32_t *ow = (uint32_t *)(out->v + (size_t)n * C);
            for (int c = 0; c < C; c += 2) {
                int32_t q0 = sat_act(apply_multiplier(v[(size_t)c * N + n], om, osh));
                int32_t q1 = sat_act(apply_multiplier(v[(size_t)(c + 1) * N + n], om, osh));
                ow[c >> 1] = pack16(q0, q1);
                if (q0 < 0) q0 = -q0;
                if (q1 < 0) q1 = -q1;
                if (q0 > omax) omax = q0;
                if (q1 > omax) omax = q1;
            }
        }
    }
    if (st) {
        for (int n = 0; n < N; n++) {
            rst_want[n] = st[4 * n];
            rsum_want[3 * n]     = st[4 * n + 1];
            rsum_want[3 * n + 1] = st[4 * n + 2];
            rsum_want[3 * n + 2] = st[4 * n + 3];
        }
        out->rst = rst_want;
        out->rsum = rsum_want;
    }
    out->n = N;
    out->c = C;
    out->scale = out_scale;
    out->amax_q = omax;
    dav2_arena_release(mark);
    return 1;
}

void dav2_embed_tokens(const dav2_tensor_t *patches, const int32_t *cls,
                       const int32_t *pos, dav2_tensor_t *out)
{
    const int C = patches->c, NP = patches->n, N = NP + 1;
    /* out->rst, out->rsum: where the caller wants the tokens' extremes and
     * sums (as for dav2_qgemm_ex); set again only when they are written */
    uint32_t *rst_want = out->rst, *rsum_want = out->rsum;
    out->rst = 0;
    out->rsum = 0;
    if (embed_tokens_words(patches, cls, pos, out, rst_want, rsum_want))
        return;
    const size_t mark = dav2_arena_mark();

    /* Every token value in Q24 (DAV2_POS_Q), as int64: row 0 is
     * cls + pos[0], row p+1 is patch[p] * scale + pos[p+1]. */
    int64_t *v = (int64_t *)dav2_arena_alloc((size_t)N * C * sizeof(int64_t));
    if (!v) { dav2_arena_release(mark); return; }
    int64_t amax = 0;
    const int psh = patches->scale.sh - DAV2_POS_Q;
    if (psh >= 16 && psh <= 32) {
        /* mul_xf_round in 32-bit pieces: |v| <= 2^15 and m < 2^31, so
         * |v m| < 2^46 and the rounded magnitude is below 2^30 */
        const uint32_t pm = (uint32_t)patches->scale.m;
        const uint32_t rnd = 1u << (psh - 1);
        for (int i = 0; i < C; i++) {
            int64_t x = (int64_t)cls[i] + pos[i];
            v[i] = x;
            int64_t a = x < 0 ? -x : x;
            if (a > amax) amax = a;
        }
        for (int i = C; i < N * C; i++) {
            int32_t pv = patches->v[i - C];
            uint32_t u = pv < 0 ? (uint32_t)-pv : (uint32_t)pv;
            uint32_t lo = u * pm;
            uint32_t hi = (uint32_t)(((uint64_t)u * pm) >> 32);     /* mulhu */
            uint32_t lo2 = lo + rnd;
            hi += lo2 < lo;
            uint32_t mag = (hi << (32 - psh)) | ((lo2 >> (psh - 1)) >> 1);
            int64_t x = (pv < 0 ? -(int64_t)mag : (int64_t)mag) + pos[i];
            v[i] = x;
            int64_t a = x < 0 ? -x : x;
            if (a > amax) amax = a;
        }
    } else {
        for (int i = 0; i < N * C; i++) {
            int64_t x = (i < C) ? (int64_t)cls[i]
                                : mul_xf_round(patches->v[i - C], patches->scale, DAV2_POS_Q);
            x += pos[i];
            v[i] = x;
            int64_t a = x < 0 ? -x : x;
            if (a > amax) amax = a;
        }
    }

    /* Common output scale amax / 8191. The values are brought into int32
     * range first (a right shift by r, normally 0), so apply_multiplier can
     * scale them. */
    int r = 0;
    while ((amax >> r) >= ((int64_t)1 << 30))
        r++;
    dav2_xf_t out_scale = amax ? xf_div(xf_norm(amax, DAV2_POS_Q),
                                        xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    int32_t om; int osh;
    xf_to_mult(xf_div(xf_norm(1, DAV2_POS_Q - r), out_scale), &om, &osh);
    int32_t omax = 0;
    if (r == 0) {
        /* |x| < 2^30: int32 */
        for (int i = 0; i < N * C; i++) {
            int32_t q = sat_act(apply_multiplier((int32_t)v[i], om, osh));
            out->v[i] = (int16_t)q;
            if (q < 0) q = -q;
            if (q > omax) omax = q;
        }
    } else
    for (int i = 0; i < N * C; i++) {
        int64_t x = v[i];
        if (r) {
            int64_t a = x < 0 ? -x : x;
            a = (a + ((int64_t)1 << (r - 1))) >> r;
            x = x < 0 ? -a : a;
        }
        int32_t q = sat_act(apply_multiplier((int32_t)x, om, osh));
        out->v[i] = (int16_t)q;
        if (q < 0) q = -q;
        if (q > omax) omax = q;
    }
    out->n = N;
    out->c = C;
    out->scale = out_scale;
    out->amax_q = omax;
    dav2_arena_release(mark);
}

/* ------------------------------------------------------------------- GEMM */

/* Activation rows are staged in the on-chip scratch so the inner loop reads
 * them from fast BRAM while the weight row streams sequentially from DDR3.
 * Sequential weight access matters: the DDR3 last-level cache is
 * direct-mapped. */
#define TILE_A_ELEMS DAV2_SCRATCH_ELEMS
#define tile_a       dav2_scratch

/* Software reference kernel. acc is in [m][n] order -- see dav2_qgemm(). */
void dav2_qgemm_cpu(const int16_t *av, const int8_t *w, int32_t *acc,
                    int N, int K, int M)
{
    int rows_per_tile = TILE_A_ELEMS / K;
    if (rows_per_tile < 1) rows_per_tile = 1;    /* K > tile: read from DDR3 */

    for (int n0 = 0; n0 < N; n0 += rows_per_tile) {
        int nt = N - n0;
        if (nt > rows_per_tile) nt = rows_per_tile;

        const int16_t *arows;
        if ((size_t)nt * K <= TILE_A_ELEMS) {
            dav2_copy16(tile_a, av + (size_t)n0 * K, (size_t)nt * K);
            arows = tile_a;
        } else {
            arows = av + (size_t)n0 * K;
        }

        for (int m = 0; m < M; m++) {
            const int8_t *wr = w + (size_t)m * K;
            int32_t *orow = acc + (size_t)m * N + n0;
            for (int t = 0; t < nt; t++) {
                const int16_t *ar = arows + (size_t)t * K;
                int32_t s = 0;
                int k = 0;
                /* unrolled by 4: fewer loop branches on a scalar in-order core */
                for (; k + 3 < K; k += 4) {
                    s += (int32_t)ar[k]     * (int32_t)wr[k];
                    s += (int32_t)ar[k + 1] * (int32_t)wr[k + 1];
                    s += (int32_t)ar[k + 2] * (int32_t)wr[k + 2];
                    s += (int32_t)ar[k + 3] * (int32_t)wr[k + 3];
                }
                for (; k < K; k++)
                    s += (int32_t)ar[k] * (int32_t)wr[k];
                orow[t] = s;
            }
        }
    }
}

/* out[n][m] = requant(sum_k a[n][k] * w[m][k] + bias[m])
 *
 * The int32 accumulator block is held in [m][n] order. That is the layout the
 * accelerator produces -- it emits one contiguous run of rows per output
 * channel, which keeps its write bursts sequential -- and it also suits the
 * CPU, because the requantisation pass below can then hoist mult/shift/bias
 * out of the inner loop. The software kernel uses the same layout so that
 * everything downstream is bit-identical whichever path ran. */
/* Largest |value| of a tensor, the scan dav2_add does when its producer did
 * not record amax_q. */
static int32_t amax_scan(const dav2_tensor_t *t)
{
    const int total = t->n * t->c;
    int32_t m = 0;
    for (int i = 0; i < total; i++) {
        int32_t v = t->v[i] < 0 ? -t->v[i] : t->v[i];
        if (v > m) m = v;
    }
    return m;
}

/* The parameters of out = a + b, from the operands' largest |values| and
 * scales. The sum is bounded by amax_a*sa + amax_b*sb, which becomes the
 * output's full range; ma/sha and mb/shb rescale a and b to the output
 * scale. dav2_add and the requantisation job's add epilogue both use this,
 * so the fused and the separate add agree to the bit. */
static void add_params(int32_t amax_a, dav2_xf_t sa, int32_t amax_b, dav2_xf_t sb,
                       dav2_xf_t *out_scale, int32_t *ma, int *sha,
                       int32_t *mb, int *shb)
{
    dav2_xf_t bound = xf_add(xf_mul(xf_from_int(amax_a), sa),
                             xf_mul(xf_from_int(amax_b), sb));
    *out_scale = bound.m ? xf_div(bound, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    dav2_xf_t inv = xf_recip(*out_scale);
    xf_to_mult(xf_mul(sa, inv), ma, sha);
    xf_to_mult(xf_mul(sb, inv), mb, shb);
}

/* n / c for c >= 1, by a multiply with inv = (2^32 - 1) / c and at most
 * three corrections: the estimate is below the quotient by less than 3.
 * The core's divide takes up to 35 cycles; this needs about 10. */
static inline uint32_t udiv_inv(uint32_t n, uint32_t c, uint32_t inv)
{
    uint32_t q = (uint32_t)(((uint64_t)n * inv) >> 32);
    uint32_t r = n - q * c;
    while (r >= c) { q++; r -= c; }
    return q;
}

/* round(sum * 2^16 / C), halves away from zero, for 1 <= C <= 65535 and
 * |sum| < 2^31: a row mean in Q16 with two 32-bit divisions instead of a
 * 64-bit one. With |sum| = q C + r: (|sum| 2^16 + C/2) / C
 * = q 2^16 + (r 2^16 + C/2) / C, and r 2^16 + C/2 < 2^32. The callers
 * use one C for many rows, so the reciprocal for udiv_inv is kept. */
static inline int32_t mean_q16(int32_t sum, int C)
{
    static uint32_t c_last, c_inv;
    const uint32_t c = (uint32_t)C;
    if (c != c_last) { c_last = c; c_inv = 0xffffffffu / c; }
    const uint32_t u = sum < 0 ? (uint32_t)0 - (uint32_t)sum : (uint32_t)sum;
    const uint32_t q = udiv_inv(u, c, c_inv), r = u - q * c;
    const uint32_t m = (q << 16) + udiv_inv((r << 16) + c / 2u, c, c_inv);
    return sum < 0 ? -(int32_t)m : (int32_t)m;
}

/* The mantissa of a (m, sh) pair at the common exponent e <= sh:
 * m * 2^-(sh - e), truncated. */
static inline int32_t align_mant(dav2_xf_t v, int e)
{
    int d = v.sh - e;
    return d > 31 ? (v.m < 0 ? -1 : 0) : (v.m >> d);
}

/* round(v * 2^-s), half up, for |v| < 2^62. s <= 0 shifts left, saturated
 * at +-2^62. */
static inline int64_t shr_round64(int64_t v, int s)
{
    if (s > 62)
        return 0;
    if (s > 0)
        return (v + ((int64_t)1 << (s - 1))) >> s;
    const int64_t lim = (int64_t)1 << 62;
    for (; s < 0; s++) {
        if (v >= lim / 2) return lim;
        if (v <= -lim / 2) return -lim;
        v *= 2;
    }
    return v;
}

/* the high word of a * b */
static inline int32_t mulh32(int32_t a, int32_t b)
{
    return (int32_t)(((int64_t)a * (int64_t)b) >> 32);
}

static inline int32_t sat_i32(int64_t v)
{
    return v > 2147483647 ? 2147483647 : v < -2147483647 ? -2147483647 : (int32_t)v;
}

/* ---- producers (dav2.h) */
static dav2_producer_t *g_producer;
uint64_t dav2_producer_cycles;

void dav2_producer_set(dav2_producer_t *p) { g_producer = p; }

void dav2_producer_need(int npix)
{
    dav2_producer_t *p = g_producer;
    if (!p)
        return;
    if (npix > p->total_pix)
        npix = p->total_pix;
    if (p->need) {
        p->need(p, npix);
        return;
    }
    while (p->done_pix < npix && p->step(p))
        ;
}

/* background work (dav2_background_set): done in the waits when the
 * foreground producer has nothing left */
static dav2_producer_t *g_background;

int dav2_producer_idle(void)
{
#ifdef DAV2_PRODUCER_NO_IDLE
    return 0;                     /* test: rows only through dav2_producer_need */
#endif
    dav2_producer_t *p = g_producer;
    if (p && p->done_pix < p->total_pix && p->step(p))
        return 1;
    p = g_background;
    return p && p->done_pix < p->total_pix && (p->step(p), 1);
}

void dav2_background_set(dav2_producer_t *p)
{
    dav2_background_complete();   /* one at a time */
    g_background = p;
}

void dav2_background_complete(void)
{
    dav2_producer_t *p = g_background;
    if (p)
        while (p->done_pix < p->total_pix && p->step(p))
            ;
    g_background = 0;
}

void dav2_producer_complete(void)
{
    dav2_producer_t *p = g_producer;
    if (p && p->need)
        p->need(p, p->total_pix);
    else if (p)
        while (p->done_pix < p->total_pix && p->step(p))
            ;
}

/* A convolution's geometry, for a GEMM whose A matrix is the im2col of an
 * image rather than a tensor in memory. */
/* dw: a depthwise convolution (weights k*k per channel, M = C) */
typedef struct { int h, w, k, stride, pad, in_relu, dw; } conv_desc_t;

static void qgemm_impl(const dav2_tensor_t *a, const conv_desc_t *cv,
                       const dav2_qw_t *wt, const dav2_tensor_t *res, int relu,
                       int gelu, dav2_tensor_t *out);
static int16_t *gelu_table(dav2_xf_t in_scale, dav2_xf_t *out_scale_ret, int packed);
static int qgemm_no_onchip;             /* set while redoing a GEMM on the CPU */
/* dav2_conv2d_range: the input is a view of channels of a wider tensor
 * with this many channels per pixel; the CPU paths copy it first */
static int conv_view_pitch;
/* dav2_qgemm_colext: each output column's largest and smallest value */
static int16_t *g_cext_max, *g_cext_min;

void dav2_qgemm(const dav2_tensor_t *a, const dav2_qw_t *wt, dav2_tensor_t *out)
{
    qgemm_impl(a, 0, wt, 0, 0, 0, out);
}

/* dav2_qgemm, and each output column m's largest and smallest value in
 * cmax[m], cmin[m]. The requantisation is non-decreasing in the
 * accumulator (the multipliers are >= 0), so they are the requantised
 * extremes of the column's accumulators, which the range pass reads
 * anyway: exact, without a pass over the output. */
void dav2_qgemm_colext(const dav2_tensor_t *a, const dav2_qw_t *wt, dav2_tensor_t *out,
                       int16_t *cmax, int16_t *cmin)
{
    g_cext_max = cmax;
    g_cext_min = cmin;
    qgemm_impl(a, 0, wt, 0, 0, 0, out);
    g_cext_max = g_cext_min = 0;
}

/* the requested column extremes (see dav2_qgemm_colext) from the row
 * extremes of acc and the finished parameters */
static void qgemm_colext(const int32_t *rmax, const int32_t *rmin, const int32_t *par, int M)
{
    if (!g_cext_max || !rmax)
        return;
    for (int m = 0; m < M; m++) {
        g_cext_max[m] = sat_act(apply_multiplier(rmax[m], par[3 * m], par[3 * m + 1])
                                + par[3 * m + 2]);
        g_cext_min[m] = sat_act(apply_multiplier(rmin[m], par[3 * m], par[3 * m + 1])
                                + par[3 * m + 2]);
    }
}

/* dav2_qgemm then dav2_gelu, bit-identical; on the accelerator the GELU
 * table is applied inside the requantisation job (CTRL.lut). */
void dav2_qgemm_gelu(const dav2_tensor_t *a, const dav2_qw_t *wt, dav2_tensor_t *out)
{
    qgemm_impl(a, 0, wt, 0, 0, 1, out);
}

/* dav2_qgemm followed by dav2_add(res, result) and/or dav2_relu, with the
 * same result bit for bit. On the accelerator the add and the ReLU happen
 * inside the requantisation job (its epilogue), so neither the
 * intermediate tensor nor the CPU pass over it exists. out may be res. */
void dav2_qgemm_ex(const dav2_tensor_t *a, const dav2_qw_t *wt,
                   const dav2_tensor_t *res, int relu, dav2_tensor_t *out)
{
    qgemm_impl(a, 0, wt, res, relu, 0, out);
}

/* The common exponents of a weight's scales and biases (the smallest
 * shifts of the non-zero ones), kept per weight: the weights are the
 * blob's, fixed for the program's life. */
static void qgemm_exps(const dav2_qw_t *wt, int *es_out, int *eb_out)
{
    enum { NE = 128 };
    static struct { const dav2_xf_t *s; int m, es, eb; } cache[NE];
    unsigned h = (unsigned)(((uintptr_t)wt->s >> 3) ^ (uintptr_t)wt->m) & (NE - 1u);
    for (unsigned i = 0; i < NE; i++, h = (h + 1u) & (NE - 1u)) {
        if (cache[h].s == wt->s && cache[h].m == wt->m) {
            *es_out = cache[h].es;
            *eb_out = cache[h].eb;
            return;
        }
        if (!cache[h].s)
            break;
    }
    int es = 1 << 30, eb = 1 << 30;
    for (int m = 0; m < wt->m; m++) {
        if (wt->s[m].m && wt->s[m].sh < es) es = wt->s[m].sh;
        if (wt->b && wt->b[m].m && wt->b[m].sh < eb) eb = wt->b[m].sh;
    }
    if (!cache[h].s) {
        cache[h].s = wt->s; cache[h].m = wt->m; cache[h].es = es; cache[h].eb = eb;
    }
    *es_out = es;
    *eb_out = eb;
}

/* A depthwise convolution's product acc[m][n] (M = C channels) on the
 * block: the depthwise job (CTRL.dw), a wide layer in channel groups that
 * the block reads out of the whole image (G_PITCH), the tiles' row
 * extremes into st in qgemm_impl's layout, and the result in the result
 * RAM when *use_onchip and it fits (else in acc). 0: declined. */
static int dw_product(const dav2_tensor_t *a, const conv_desc_t *cv, const dav2_qw_t *wt,
                      int N, int32_t *acc, dav2_accel_stats_t *st, int *use_onchip)
{
    const int C = a->c, k = cv->k, taps = k * k, cg = (2048 / taps) & ~3;
    /* The block needs C to be a multiple of 4 (K = taps * C, a multiple
     * of 4). Other channel counts are padded with zero channels to Cp: a
     * copy of the image with Cp channels, zero weight rows and Cp rows of
     * result and statistics. Only rows 0..C-1 are used afterwards. */
    const int Cp = (C + 3) & ~3;
    if (cv->in_relu || conv_view_pitch || C < 1 || cg < 4 || wt->m != C || wt->k != taps)
        return 0;
    if (Cp != C && Cp > cg)                 /* padding only for a single group */
        return 0;
    if (Cp > cg && !dav2_accel_gpitch_ok())
        return 0;
    const int wrow = dav2_accel_dw_row_bytes(k);
    const int tiles = (N + dav2_accel_rows() - 1) / dav2_accel_rows();
    int8_t *wd = (int8_t *)dav2_arena_alloc((size_t)Cp * wrow);
    int32_t *sv = (int32_t *)dav2_arena_alloc((size_t)tiles * Cp * 2 * sizeof(int32_t));
    if (!wd || !sv)
        return 0;
    memset(wd, 0, (size_t)Cp * wrow);
    for (int m = 0; m < C; m++)
        for (int j = 0; j < taps; j++)
            wd[(size_t)m * wrow + 2 * j] = wt->w[(size_t)m * wt->k + j];
    const int16_t *img = a->v;
    int32_t *accp = acc;                    /* Cp rows of N when padded */
    if (Cp != C) {
        const size_t px = (size_t)cv->h * cv->w;
        int16_t *ip = (int16_t *)dav2_arena_alloc(px * Cp * sizeof(int16_t));
        if (!ip)
            return 0;
        for (size_t p = 0; p < px; p++) {
            memcpy(ip + p * Cp, a->v + p * C, (size_t)C * sizeof(int16_t));
            memset(ip + p * Cp + C, 0, (size_t)(Cp - C) * sizeof(int16_t));
        }
        img = ip;
        accp = 0;                           /* allocated only if off chip */
    }
    for (int onchip = *use_onchip; onchip >= 0; onchip--) {
        if (!onchip && !accp) {
            accp = (int32_t *)dav2_arena_alloc((size_t)Cp * N * sizeof(int32_t));
            if (!accp)
                return 0;
        }
        int ok = 1;
        for (int c0 = 0; ok && c0 < Cp; c0 += cg) {
            const int nc = Cp - c0 < cg ? Cp - c0 : cg;
            const int grp = Cp > cg;
            ok = dav2_accel_dwconv_ex(img + (grp ? c0 : 0), cv->h, cv->w, nc, k, cv->stride,
                                      cv->pad, wd + (size_t)c0 * wrow,
                                      onchip ? 0 : accp + (size_t)c0 * N, sv + (size_t)c0 * 2,
                                      grp ? Cp : 0, Cp, onchip ? (long)c0 * N : -1);
        }
        if (ok) {
            if (Cp != C) {
                /* rows 0..C-1 to the caller's layout: acc with C rows, and
                 * the statistics with C rows per tile */
                if (!onchip)
                    memcpy(acc, accp, (size_t)C * N * sizeof(int32_t));
                for (int t = 0; t < tiles; t++)
                    memmove(sv + (size_t)t * C * 2, sv + (size_t)t * Cp * 2,
                            (size_t)C * 2 * sizeof(int32_t));
            }
            *use_onchip = onchip;
            st->v = sv;
            st->tiles = tiles;
            return 1;
        }
    }
    return 0;
}

/* The same product on the CPU, with zero padding */
static void dw_cpu(const dav2_tensor_t *a, const conv_desc_t *cv, const dav2_qw_t *wt,
                   int N, int32_t *acc)
{
    const int C = a->c, k = cv->k, h = cv->h, w = cv->w;
    const int ow = (w + 2 * cv->pad - k) / cv->stride + 1;
    for (int m = 0; m < C; m++) {
        const int8_t *wr = wt->w + (size_t)m * wt->k;
        int32_t *ar = acc + (size_t)m * N;
        for (int p = 0; p < N; p++) {
            const int oy = p / ow, ox = p % ow;
            int32_t s = 0;
            for (int ky = 0; ky < k; ky++) {
                const int y = oy * cv->stride - cv->pad + ky;
                if (y < 0 || y >= h) continue;
                for (int kx = 0; kx < k; kx++) {
                    const int x = ox * cv->stride - cv->pad + kx;
                    if (x < 0 || x >= w) continue;
                    s += (int32_t)a->v[((size_t)y * w + x) * C + m] * wr[ky * k + kx];
                }
            }
            ar[p] = s;
        }
    }
}

/* relu == 2 (ReLU6): the largest output value, round(6 / scale), as
 * DAV2_UN_RELU6 computes it */
static int32_t relu6_top(dav2_xf_t scale)
{
    const int64_t q6 = xf_round(xf_div(xf_from_int(6), scale), 0);
    return q6 > DAV2_ACT_QMAX ? DAV2_ACT_QMAX : (int32_t)q6;
}

/* per frame, printed by dav2_graph.c: GEMMs, with the result RAM, with
 * dpar, with the requantisation on the block; output values through DDR3;
 * cycles in the hardware path (MAC and range, requantisation) and on the
 * CPU path */
uint64_t dav2_cv_prof[8];

/* set by qgemm_impl_core when the requantisation job applied the ReLU6
 * limit (RQ_CLAMP) to the whole output */
static int relu6_hw;

/* a is the input image when cv is set: N = output pixels, K = k*k*C.
 * res, relu: the epilogue, see dav2_qgemm_ex; relu == 2 is ReLU6. */
static void qgemm_impl_core(const dav2_tensor_t *a, const conv_desc_t *cv,
                            const dav2_qw_t *wt, const dav2_tensor_t *res, int relu,
                            int gelu, dav2_tensor_t *out)
{
    /* out->rst on entry asks for the output's row ranges (filled only when
     * the requantisation job reports them); otherwise they are unknown */
    uint32_t *rst_want = out->rst, *rsum_want = out->rsum;
    out->rst = 0;
    out->rsum = 0;
    const int M = wt->m;
    const int N = cv ? ((cv->h + 2 * cv->pad - cv->k) / cv->stride + 1)
                     * ((cv->w + 2 * cv->pad - cv->k) / cv->stride + 1)
                     : a->n;
    const int K = cv ? cv->k * cv->k * (cv->dw ? 1 : a->c) : a->c;
#ifdef DAV2_TRACE
    dav2_mac_count += (double)N * (double)K * (double)M;
    dav2_elem_count += (double)N * (double)M;
#endif

    const size_t mark = dav2_arena_mark();
    /* the operands as given, for a redo after a failure (a and cv may be
     * replaced below by a rectified copy in the arena) */
    const dav2_tensor_t *const a_in = a;
    const conv_desc_t *const cv_in = cv;
    /* ReLU on a convolution's input: the block applies it while gathering
     * (CTRL.grelu); otherwise a rectified copy of the input is used */
    dav2_tensor_t a_relu;
    conv_desc_t cv_plain;
    const uint64_t prod_c0 = dav2_producer_cycles;
    if (cv && cv->in_relu && !dav2_accel_grelu_ok()) {
        dav2_producer_complete();              /* the copy reads all of a */
        a_relu = dav2_tensor_new(a->n, a->c);
        if (!a_relu.v) { dav2_arena_release(mark); return; }
        dav2_copy_relu(&a_relu, a);
        a = &a_relu;
        cv_plain = *cv;
        cv_plain.in_relu = 0;
        cv = &cv_plain;
    }
    int32_t *acc    = (int32_t *)dav2_arena_alloc((size_t)N * M * sizeof(int32_t));
    /* per-row requantisation parameters, {mult, shift, bias} interleaved:
     * the layout the accelerator's requantisation job reads */
    int32_t *par    = (int32_t *)dav2_arena_alloc((size_t)M * 3 * sizeof(int32_t));
    /* with a residual: each row's extreme accumulators, kept for the add */
    /* ... also for the column extremes of dav2_qgemm_colext (plain only) */
    const int want_ext = g_cext_max && !res && !relu && !gelu;
    int32_t *rmax   = (res || want_ext)
                    ? (int32_t *)dav2_arena_alloc((size_t)M * 2 * sizeof(int32_t)) : 0;
    int32_t *rmin   = rmax ? rmax + M : 0;
    if (!acc || !par || ((res || want_ext) && !rmax)) {
        /* dav2_arena_failed is set; unwinding here beats faulting on NULL,
         * which on the target just hangs the core. */
        dav2_arena_release(mark);
        out->n = N;
        out->c = M;
        out->scale = XF_ONE;
        return;
    }

    /* ---- the product ------------------------------------------------------
     *
     * On the accelerator the operation's last job is left running (run == 2)
     * and the per-row range below is computed while it drains: the block
     * writes each weight row's {max, min} as it finishes the row, so the CPU
     * takes row m's range -- a dozen soft-float operations -- while rows
     * m+1.. are still being computed. Profile: "gemm (accelerator)" counts
     * only the time the CPU actually waits for the block. */
    uint64_t t_start = dav2_cycles(), waited = 0;
    /* The range unit (CTRL.rng): the block computes the range below from
     * each row's extremes and the scales and biases, and later derives
     * the requantisation parameters itself (CTRL.dpar). The same integer
     * arithmetic as the CPU's, so the same result. */
    int es, eb;
    qgemm_exps(wt, &es, &eb);
    const dav2_xf_t a_scale = a->scale.m ? a->scale : XF_ONE;
    dav2_xf_t beta = xf_recip(a_scale);
    beta.sh += eb - es;
    const int b_fast = beta.sh >= 0 && beta.sh <= 31;
    /* (not for a depthwise convolution: its channel groups would each
     * start the range unit's table at row 0) */
    const int rng_try = dav2_accel_rng_ok() && b_fast && M <= 2048 && !(cv && cv->dw);
    dav2_accel_rng_t rcfg = { wt->s, wt->b, es, wt->b ? eb : 0, beta.m, beta.sh };
#define RNG_ARM() do { if (rng_try) dav2_accel_rng_next(&rcfg); } while (0)
    /* a convolution's tiles all drain into the result RAM (C_ADDR = n0) */
    int use_onchip = !qgemm_no_onchip && dav2_accel_onchip_ok()
                  && (M & 1) == 0 && (cv || N <= 128) && (long)N * M <= DAV2_ACCEL_CR_WORDS
                  && (!res || (res->n == N && res->c == M && (((uintptr_t)res->v) & 3u) == 0));
    dav2_accel_stats_t st;
    st.v = 0;
    st.tiles = 0;
    int run = 0;
    if (cv && cv->dw) {
        dav2_producer_complete();
        run = dw_product(a, cv, wt, N, acc, &st, &use_onchip);
        if (!run)
            use_onchip = 0;
    }
    if (cv && !cv->dw && use_onchip) {
        RNG_ARM();
        run = dav2_accel_conv_onchip_async(a->v, cv->h, cv->w, a->c, cv->k, cv->stride,
                                           cv->pad, wt->w, M, &st, cv->in_relu);
    }
    if (cv && !cv->dw && !run) {
        use_onchip = 0;
        RNG_ARM();
        run = dav2_accel_conv_async(a->v, cv->h, cv->w, a->c, cv->k, cv->stride,
                                    cv->pad, wt->w, M, acc, &st, cv->in_relu);
    }
    if (cv && run) {
        /* the block gathers the patches itself: no im2col matrix */
        dav2_producer_complete();
    } else if (cv && cv->dw) {
        dw_cpu(a, cv, wt, N, acc);
        dav2_prof_add(DAV2_PROF_GEMM_CPU, dav2_cycles() - t_start);
        t_start = dav2_cycles();
    } else {
        dav2_tensor_t a_compact;
        if (cv && conv_view_pitch) {
            /* the block declined the view (dav2_conv2d_range): the CPU
             * paths below need the channels side by side */
            a_compact = dav2_tensor_new(a->n, a->c);
            if (!a_compact.v) { dav2_arena_release(mark); return; }
            for (int r = 0; r < a->n; r++)
                memcpy(a_compact.v + (size_t)r * a->c, a->v + (size_t)r * conv_view_pitch,
                       (size_t)a->c * sizeof(int16_t));
            a_compact.scale = a->scale;
            a = &a_compact;
        }
        dav2_tensor_t cols = *a;
        if (cv) {
            dav2_producer_complete();         /* im2col reads all of a */
            use_onchip = 0;                   /* the im2col GEMM keeps acc in DDR3 */
            const dav2_tensor_t *src = a;
            if (cv->in_relu) {                /* the block declined the gather */
                a_relu = dav2_tensor_new(a->n, a->c);
                if (!a_relu.v) { dav2_arena_release(mark); return; }
                dav2_copy_relu(&a_relu, a);
                src = &a_relu;
            }
            cols = dav2_tensor_new(N, K);
            if (!cols.v) { dav2_arena_release(mark); return; }
            dav2_im2col(src, cv->h, cv->w, cv->k, cv->k, cv->stride, cv->pad, &cols);
            t_start = dav2_cycles();          /* im2col counted in its own bucket */
        }
        /* keep the int32 result on chip when it fits and the whole
         * requantisation can run on the block (M even, no odd residual) */
        if (use_onchip) {
            RNG_ARM();
            run = dav2_accel_qgemm_onchip_async(&cols, wt, &st);
        }
        if (!run) {
            use_onchip = 0;
            RNG_ARM();
            run = dav2_accel_qgemm_async(&cols, wt, acc, &st);
        }
        /* the accelerator took its tiles' rows as they were made; the
         * rest (and everything, for the CPU) now */
        dav2_producer_complete();
        if (!run) {
            dav2_qgemm_cpu(cols.v, wt->w, acc, N, K, M);
            dav2_prof_add(DAV2_PROF_GEMM_CPU, dav2_cycles() - t_start);
            t_start = dav2_cycles();
        }
    }
    if (run == 2 && !st.tiles) {
        /* running, but without statistics to stream: acc is scanned below */
        uint64_t w0 = dav2_cycles();
        if (!dav2_accel_finish()) goto redo_on_cpu;
        waited += dav2_cycles() - w0;
        run = 1;
    }

    /* Row scales and biases at one exponent per matrix:
     *
     *   s[m] = S_m * 2^-es,  b[m] = B_m * 2^-eb,
     *
     * with es, eb the smallest exponents (the largest values) of the matrix.
     * Each row then costs a shift instead of normalised (m, sh) arithmetic,
     * and the range and parameter passes below are a few 64-bit integer
     * products per row. The largest S_m and |B_m| keep all 31 bits; a row
     * 2^k smaller keeps 31 - k. The largest spread in this model is 2^16
     * (blk0.proj); such a row contributes at most 2^-16 of the output range,
     * so its lost bits do not matter. The biases' lost bits are absolute
     * errors below 2^-30 of the largest bias. */
    uint64_t range_t0 = dav2_cycles();
    const uint64_t range_w0 = waited;
#undef RNG_ARM
    /* with the range unit: the operation's result, once it has finished */
    int rng_used = 0;
    int64_t rng_vmax = 0, rng_vmin = 0;
    if (run && rng_try && st.tiles) {
        uint64_t w0 = dav2_cycles();
        if (run == 2 && !dav2_accel_finish()) goto redo_on_cpu;
        waited += dav2_cycles() - w0;
        run = 1;
        rng_used = dav2_accel_rng_get(&rng_vmax, &rng_vmin);
    }
    /* The range is computed in units of V = 2^(32-es) * a->scale: the high
     * word of acc * S_m (mulh), and the bias as mulh(B_m, beta.m) >> beta.sh.
     * 32-bit operations with shifts that are constant for the GEMM; the
     * floor of the high word underestimates by less than one V, about 2^-27
     * of a typical range, and the output saturates at DAV2_ACT_QMAX anyway.
     * A bias exponent outside 0..31 (never in this model) takes the 64-bit
     * path. */
    /* Exact output range, including bias, so nothing clips. The per-row
     * extremes come from the accelerator's drain when it produced them (two
     * words per row per tile); otherwise from a scan of acc. */
    int64_t vmax = rng_vmax, vmin = rng_vmin;   /* in units of V */
    for (int m = 0; rng_used && rmax && m < M; m++) {
        /* only the row extremes, for the add and the column extremes */
        const int32_t *sv = st.v + (size_t)m * 2;
        int32_t cmax = sv[0], cmin = sv[1];
        for (int t = 1; t < st.tiles; t++) {
            const int32_t *tv = sv + (size_t)t * M * 2;
            if (tv[0] > cmax) cmax = tv[0];
            if (tv[1] < cmin) cmin = tv[1];
        }
        rmax[m] = cmax; rmin[m] = cmin;
    }
    for (int m = 0; !rng_used && m < M; m++) {
        int32_t cmax, cmin;
        if (st.tiles) {
            const volatile int32_t *sv = st.v + (size_t)m * 2;
            if (run == 2) {
                /* the last tile's slot, filled while the job runs */
                const volatile int32_t *lv = sv + (size_t)(st.tiles - 1) * M * 2;
                if (lv[0] == DAV2_STATS_EMPTY_MAX && lv[1] == DAV2_STATS_EMPTY_MIN) {
                    uint64_t w0 = dav2_cycles();
                    while (lv[0] == DAV2_STATS_EMPTY_MAX && lv[1] == DAV2_STATS_EMPTY_MIN
                           && dav2_accel_busy())
                        dav2_producer_idle();      /* background work meanwhile */
                    waited += dav2_cycles() - w0;
                }
            }
            cmax = sv[0]; cmin = sv[1];
            for (int t = 1; t < st.tiles; t++) {
                const volatile int32_t *tv = sv + (size_t)t * M * 2;
                if (tv[0] > cmax) cmax = tv[0];
                if (tv[1] < cmin) cmin = tv[1];
            }
        } else {
            const int32_t *ar = acc + (size_t)m * N;
            cmax = ar[0]; cmin = ar[0];
            for (int n = 1; n < N; n++) {
                if (ar[n] > cmax) cmax = ar[n];
                if (ar[n] < cmin) cmin = ar[n];
            }
        }
        if (rmax) { rmax[m] = cmax; rmin[m] = cmin; }
        /* S_m, kept in the row's first parameter word for the pass below */
        const int32_t S = align_mant(wt->s[m], es);
        par[3 * m] = S;
        int32_t bv = 0;
        if (wt->b) {
            int32_t B = align_mant(wt->b[m], eb);
            bv = b_fast ? mulh32(B, beta.m) >> beta.sh
                        : (int32_t)(shr_round64((int64_t)B * beta.m, beta.sh + 32));
        }
        /* S >= 0, so the row's largest value comes from cmax, the smallest
         * from cmin */
        int64_t hv = (int64_t)mulh32(cmax, S) + bv;
        int64_t lv = (int64_t)mulh32(cmin, S) + bv;
        if (hv > vmax) vmax = hv;
        if (lv < vmin) vmin = lv;
    }
    dav2_xf_t amax = xf_mul(xf_norm(vmax > -vmin ? vmax : -vmin, es - 32), a_scale);
    dav2_sub_add(DAV2_SUB_RQ_RANGE, (dav2_cycles() - range_t0) - (waited - range_w0));
    if (run == 2) {
        /* every row's statistics have been read, so the job is done or
         * failed; collect it (and learn which) */
        uint64_t w0 = dav2_cycles();
        if (!dav2_accel_finish()) goto redo_on_cpu;
        waited += dav2_cycles() - w0;
    }
    const dav2_xf_t qmax = xf_from_int(DAV2_ACT_QMAX);
    dav2_xf_t out_scale = amax.m ? xf_div(amax, qmax) : XF_ONE;
    dav2_xf_t inv_out = xf_recip(out_scale);

    /* ---- requantisation ---------------------------------------------------
     *
     * Per-row parameters, then the int32 -> int16 conversion. On the
     * accelerator this runs in chunks of RQ_CHUNK rows, and the parameters
     * of chunk c+1 are computed while the block converts chunk c. The
     * parameters are the same numbers in any order, so the result is too.
     *
     * The row multiplier is a->scale * s[m] / out_scale = S_m * F with
     * F = a->scale * 2^-es / out_scale, one value per GEMM:
     *
     *   mult = mulh(S_m, F.m) >> r,  shift = F.sh - 32 - r,
     *
     * the same shift for every row. S_m, F.m < 2^31, so mult < 2^30. r
     * keeps the shift within 62 (the block's shift field has 6 bits). The
     * multiplier need not be normalised: apply_multiplier and the block
     * compute round(acc * mult / 2^shift) for any mult. The bias is
     * round(B_m * 2^-eb / out_scale) = round(mulh(B_m, G.m) / 2^(G.sh-32)),
     * with a 64-bit fallback when that shift is outside 1..31. */
    dav2_xf_t fk = xf_mul(a_scale, inv_out);
    fk.sh += es;
    int par_r = 0, par_shift = fk.sh - 32;
    if (par_shift > 62) { par_r = par_shift - 62; par_shift = 62; }
    if (par_r > 31) par_r = 31;                   /* mult is then 0 */
    dav2_xf_t gb = inv_out;
    gb.sh += eb;
    const int gb_k = gb.sh - 32;
    const int gb_fast = gb_k >= 1 && gb_k <= 31;
    int par_done = 0;
    /* CTRL.dpar: the block derives the parameters from its range table */
    int dpar = rng_used && par_shift >= 1 && (!wt->b || gb_fast);
    dav2_cv_prof[0]++;
    dav2_cv_prof[1] += use_onchip != 0;
    dav2_cv_prof[2] += dpar != 0;
    if (!use_onchip) dav2_cv_prof[4] += (uint64_t)N * M;
    dav2_cv_prof[5] += dav2_cycles() - t_start;
    const uint64_t t_rq0 = dav2_cycles();
#define PAR_UPTO(end_m) do {                                                  \
        uint64_t par_t0_ = dav2_cycles();                                     \
        for (; !dpar && par_done < (end_m); par_done++) {                     \
            int m_ = par_done;                                                \
            if (par_shift >= 1) {                                             \
                const int32_t S_ = rng_used ? align_mant(wt->s[m_], es)       \
                                            : par[3 * m_];                    \
                par[3 * m_] = mulh32(S_, fk.m) >> par_r;                      \
                par[3 * m_ + 1] = par_shift;                                  \
            } else {                  /* factor >= 1: never in this model */  \
                int sh_;                                                      \
                xf_to_mult(xf_mul(xf_mul(a_scale, wt->s[m_]), inv_out),       \
                           &par[3 * m_], &sh_);                               \
                par[3 * m_ + 1] = sh_;                                        \
            }                                                                 \
            if (!wt->b) {                                                     \
                par[3 * m_ + 2] = 0;                                          \
            } else if (gb_fast) {                                             \
                par[3 * m_ + 2] = (mulh32(align_mant(wt->b[m_], eb), gb.m)    \
                                   + (1 << (gb_k - 1))) >> gb_k;              \
            } else {                                                          \
                par[3 * m_ + 2] = sat_i32(shr_round64(                        \
                    (int64_t)align_mant(wt->b[m_], eb) * gb.m, gb.sh));       \
            }                                                                 \
        }                                                                     \
        dav2_sub_add(DAV2_SUB_RQ_PAR, dav2_cycles() - par_t0_);               \
    } while (0)

    const int res_ok = !res || (res->n == N && res->c == M
                                && (((uintptr_t)res->v) & 3u) == 0);
    if ((M & 1) == 0 && run && res_ok) {
        enum { RQ_CHUNK = 256 };          /* <= CAPS.KMAX/4, the add-mode limit */
        int32_t rq_amax = 0;
        int ok = 1;
        dav2_xf_t fin_scale = out_scale;
        dav2_rq_epi_t epi;
        memset(&epi, 0, sizeof epi);
        epi.relu = relu;
        epi.onchip = use_onchip;
        if (dpar) {
            epi.dpar = 1;
            epi.dp_fk = fk.m;
            epi.dp_gb = gb.m;
            epi.dp_shift = par_shift;
            epi.dp_r = par_r;
            epi.dp_k = wt->b ? gb_k : 1;
            epi.dp_nob = !wt->b;
        }
        /* With dpar the row extremes go through the same parameters in a
         * job of their own (rows max and min, as a 2-column matrix): the
         * add's largest |h|, and the column extremes. */
        int32_t amax_x2 = -1;
        int16_t *ext2 = 0;
        if (dpar && (res || want_ext)) {
            int32_t *rm2 = (int32_t *)dav2_arena_alloc((size_t)M * 2 * sizeof(int32_t));
            ext2 = (int16_t *)dav2_arena_alloc((size_t)M * 2 * sizeof(int16_t));
            dav2_rq_epi_t e2;
            memset(&e2, 0, sizeof e2);
            e2.dpar = 1; e2.dp_fk = epi.dp_fk; e2.dp_gb = epi.dp_gb; e2.dp_shift = epi.dp_shift;
            e2.dp_r = epi.dp_r; e2.dp_k = epi.dp_k; e2.dp_nob = epi.dp_nob;
            int ok2 = rm2 && ext2;
            for (int m = 0; ok2 && m < M; m++) { rm2[2 * m] = rmax[m]; rm2[2 * m + 1] = rmin[m]; }
            int32_t a2 = 0;
            for (int m0 = 0; ok2 && m0 < M; m0 += RQ_CHUNK) {
                const int mc = M - m0 < RQ_CHUNK ? M - m0 : RQ_CHUNK;
                ok2 = dav2_accel_requant_rows_async(rm2, 2, M, m0, mc, 0, ext2, &a2, &e2) != 0;
            }
            ok2 = ok2 && dav2_accel_finish();
            if (ok2) amax_x2 = a2;
            else     ext2 = 0;
            if (!ok2) {
                /* the block failed (or declined): parameters on the CPU */
                dpar = 0;
                epi.dpar = 0;
            }
        }
        uint64_t gelu_cycles = 0;
        /* the output's row ranges, when the caller asks (out->rst): one
         * statistics word per row and chunk, combined below */
        uint32_t *rst_chunks = 0;
        const int n_chunks = (M + RQ_CHUNK - 1) / RQ_CHUNK;
        /* with the row sums (rsum): four words per row and chunk */
        const int sums = rst_want && rsum_want && dav2_accel_osums_ok();
        const int wpr = sums ? 4 : 1;
        epi.osums = sums;
        if (rst_want && dav2_accel_ostats_ok())
            rst_chunks = (uint32_t *)dav2_arena_alloc((size_t)n_chunks * N * wpr * sizeof(uint32_t));
        if (gelu && dav2_accel_lut_ok()) {
            /* GELU inside the job: the table for this result's scale goes
             * into the block's lookup-table RAM with the first chunk */
            uint64_t g0 = dav2_cycles();
            dav2_xf_t gscale;
            const int packed = dav2_accel_lutint_ok();
            int16_t *tab = gelu_table(out_scale, &gscale, packed);
            if (tab) {
                epi.lut = tab;
                epi.lut_load = 1;
                epi.lut_int = packed;
                fin_scale = gscale;
            }
            gelu_cycles = dav2_cycles() - g0;
        }
        if (res) {
            /* The add's scale needs the largest |h| of this result before
             * any h exists. Per row, h is a non-decreasing function of the
             * accumulator (the multiplier is >= 0), so that maximum is
             * reached at the row's largest or smallest accumulator -- which
             * the range pass kept. Exactly the value a scan of h would give,
             * so the parameters below are dav2_add's, bit for bit. This
             * needs every row's parameters first, so in add mode they are
             * not overlapped with the chunks. */
            PAR_UPTO(M);
            int32_t amax_h = amax_x2 >= 0 ? amax_x2 : 0;
            for (int m = 0; amax_x2 < 0 && m < M; m++) {
                int32_t e0 = sat_act(apply_multiplier(rmax[m], par[3 * m], par[3 * m + 1])
                                     + par[3 * m + 2]);
                int32_t e1 = sat_act(apply_multiplier(rmin[m], par[3 * m], par[3 * m + 1])
                                     + par[3 * m + 2]);
                if (e0 < 0) e0 = -e0;
                if (e1 < 0) e1 = -e1;
                if (e0 > amax_h) amax_h = e0;
                if (e1 > amax_h) amax_h = e1;
            }
            int32_t amax_x = res->amax_q >= 0 ? res->amax_q : amax_scan(res);
            /* exactly as dav2_add(res, h) computes them */
            add_params(amax_x, res->scale, amax_h, out_scale,
                       &fin_scale, &epi.mx, &epi.sx, &epi.mh, &epi.sh);
            epi.x = res->v;
            epi.add = 1;
        }
        /* In place (out is the residual): write elsewhere and copy back
         * only once every job has succeeded, so a failure leaves the
         * residual intact for the CPU redo. */
        int16_t *dst = out->v;
        if (res && out->v == res->v) {
            dst = (int16_t *)dav2_arena_alloc((size_t)N * M * sizeof(int16_t));
            if (!dst) ok = 0;
        }
        if (relu == 2 && !epi.lut) {
            /* ReLU6: the upper limit in the same job (RQ_CLAMP) */
            epi.clamp = 1;
            epi.clamp_hi = relu6_top(fin_scale);
        }
        for (int m0 = 0; m0 < M && ok; m0 += RQ_CHUNK) {
            int mc = M - m0 < RQ_CHUNK ? M - m0 : RQ_CHUNK;
            PAR_UPTO(m0 + mc);                    /* overlaps the previous chunk */
            epi.ostats = rst_chunks ? rst_chunks + (size_t)(m0 / RQ_CHUNK) * N * wpr : 0;
            uint64_t w0 = dav2_cycles();
            ok = dav2_accel_requant_rows_async(acc, N, M, m0, mc, par, dst, &rq_amax,
                                               (epi.add || epi.relu || epi.lut || epi.ostats
                                                || epi.onchip || epi.dpar) ? &epi : 0) != 0;
            epi.lut_load = 0;                     /* the block keeps the table */
            waited += dav2_cycles() - w0;         /* includes settling the previous */
        }
        if (ok) {
            uint64_t w0 = dav2_cycles();
            ok = dav2_accel_finish();
            waited += dav2_cycles() - w0;
        }
        if (ok && dst != out->v)
            dav2_copy16(out->v, dst, (size_t)N * M);
        if (ok) {
            uint64_t now = dav2_cycles();
            /* a producer's steps (dav2_producer_t) are in their own bucket */
            uint64_t own = (now - t_start) - waited - gelu_cycles;
            const uint64_t prod = dav2_producer_cycles - prod_c0;
            own = own > prod ? own - prod : 0;
            dav2_prof_add(DAV2_PROF_GEMM_ACCEL, waited);
            dav2_prof_add(DAV2_PROF_GELU, gelu_cycles);
            dav2_prof_add(DAV2_PROF_REQUANT, own);
            out->n = N;
            out->c = M;
            out->scale = fin_scale;
            out->amax_q = epi.lut ? -1 : rq_amax;
            relu6_hw = epi.clamp;
            dav2_cv_prof[3]++;
            dav2_cv_prof[6] += dav2_cycles() - t_rq0;
            if (rst_chunks) {
                for (int n = 0; n < N; n++) {
                    int32_t mx = -32768, mn = 32767, sm = 0;
                    uint64_t sq = 0;
                    for (int c = 0; c < n_chunks; c++) {
                        const uint32_t *r = rst_chunks + ((size_t)c * N + n) * wpr;
                        uint32_t w = r[0];
                        if ((int16_t)(w >> 16) > mx) mx = (int16_t)(w >> 16);
                        if ((int16_t)(w & 0xffffu) < mn) mn = (int16_t)(w & 0xffffu);
                        if (sums) {
                            sm += (int32_t)r[1];
                            sq += ((uint64_t)r[3] << 32) | r[2];
                        }
                    }
                    rst_want[n] = ((uint32_t)(uint16_t)mx << 16) | (uint16_t)mn;
                    if (sums) {
                        rsum_want[3 * n]     = (uint32_t)sm;
                        rsum_want[3 * n + 1] = (uint32_t)sq;
                        rsum_want[3 * n + 2] = (uint32_t)(sq >> 32);
                    }
                }
                out->rst = rst_want;
                if (sums) out->rsum = rsum_want;
            }
            trace_tensor("qgemm", out);
            if (want_ext && ext2) {
                dav2_copy16(g_cext_max, ext2, (size_t)M);
                dav2_copy16(g_cext_min, ext2 + M, (size_t)M);
            } else if (want_ext) {
                PAR_UPTO(M);
                qgemm_colext(rmax, rmin, par, M);
            }
            if (gelu && !epi.lut)
                dav2_gelu(out);                   /* no lookup table: on the CPU */
            dav2_arena_release(mark);
            return;
        }
        /* Declined or failed: the CPU path below does the whole conversion
         * (the residual is intact, see dst above). A result left on chip is
         * not in acc: then the whole GEMM is redone on the CPU. */
        if (use_onchip)
            goto redo_on_cpu;
    }
    if (use_onchip)
        goto redo_on_cpu;
    dpar = 0;                                  /* the CPU converts: parameters here */
    PAR_UPTO(M);
#undef PAR_UPTO
    dav2_prof_add(DAV2_PROF_GEMM_ACCEL, waited);
    uint64_t prof_t0 = t_start + waited + (dav2_producer_cycles - prod_c0);

    /* with an epilogue, the plain result goes to a temporary first */
    dav2_tensor_t htmp, *hdst = out;
    if (res) {
        htmp = dav2_tensor_new(N, M);
        if (!htmp.v) { dav2_arena_release(mark); return; }
        hdst = &htmp;
    }

    /* acc is [m][n]; out is [n][m]. Either loop order strides one side by
     * hundreds of bytes and misses the 16 kB direct-mapped DDR3 cache on
     * every access (a "miss" fetches a 32-byte line from DRAM; a "direct-
     * mapped" cache has exactly one slot per address, so strided accesses
     * evict each other). So: read acc in chunks of RQ_MB rows -- sequential,
     * one pass -- into on-chip scratch, and write the output RQ_MB elements
     * (32 bytes, one cache line) at a time per row. Both sides now touch
     * each line exactly once. Bit-identical to the plain loop. */
    enum { RQ_MB = 16 };
    int32_t *tile = (int32_t *)dav2_scratch;          /* RQ_MB x N int32 */
    const int max_n = (int)(DAV2_SCRATCH_ELEMS / 2 / RQ_MB);
    int32_t omax = 0;
    for (int m0 = 0; m0 < M; m0 += RQ_MB) {
        int mb = M - m0;
        if (mb > RQ_MB) mb = RQ_MB;
        for (int n0 = 0; n0 < N; n0 += max_n) {
            int nb = N - n0;
            if (nb > max_n) nb = max_n;
            for (int j = 0; j < mb; j++)
                dav2_copy16((int16_t *)(tile + (size_t)j * nb),
                            (const int16_t *)(acc + (size_t)(m0 + j) * N + n0),
                            (size_t)nb * 2);
            for (int n = 0; n < nb; n++) {
                int16_t *orow = hdst->v + (size_t)(n0 + n) * M + m0;
                int j = 0;
                /* Two outputs per word store: every store is a bus
                 * transaction on this core, so pairs halve them. M is a
                 * multiple of 16 in this model, but odd tails are handled. */
                if ((((uintptr_t)orow) & 3u) == 0) {
                    for (; j + 1 < mb; j += 2) {
                        int m = m0 + j;
                        int32_t r0 = sat_act(apply_multiplier(tile[(size_t)j * nb + n],
                                                              par[3 * m], par[3 * m + 1]) + par[3 * m + 2]);
                        int32_t r1 = sat_act(apply_multiplier(tile[(size_t)(j + 1) * nb + n],
                                                              par[3 * m + 3], par[3 * m + 4]) + par[3 * m + 5]);
                        *(uint32_t *)(orow + j) = pack16(r0, r1);
                        if (r0 < 0) r0 = -r0;
                        if (r1 < 0) r1 = -r1;
                        if (r0 > omax) omax = r0;
                        if (r1 > omax) omax = r1;
                    }
                }
                for (; j < mb; j++) {
                    int m = m0 + j;
                    int32_t r = sat_act(apply_multiplier(tile[(size_t)j * nb + n],
                                                         par[3 * m], par[3 * m + 1]) + par[3 * m + 2]);
                    orow[j] = (int16_t)r;
                    if (r < 0) r = -r;
                    if (r > omax) omax = r;
                }
            }
        }
    }

    PROF_STOP(DAV2_PROF_REQUANT);
    if (want_ext)
        qgemm_colext(rmax, rmin, par, M);
    hdst->n = N;
    hdst->c = M;
    hdst->scale = out_scale;
    hdst->amax_q = omax;
    trace_tensor("qgemm", hdst);
    if (res)
        dav2_add(res, hdst, out);
    if (relu)
        dav2_relu(out);
    if (gelu)
        dav2_gelu(out);
    dav2_arena_release(mark);
    return;

redo_on_cpu:
    /* The accelerator failed mid-operation (it has disabled itself and
     * printed why); acc is incomplete. Start over -- every path is now the
     * CPU's. */
    dav2_arena_release(mark);
    qgemm_no_onchip++;                    /* the redo keeps its result in DDR3 */
    qgemm_impl_core(a_in, cv_in, wt, res, relu, gelu, out);
    qgemm_no_onchip--;
}

/* qgemm_impl_core, and ReLU6's upper limit on the CPU when the block did
 * not apply it. The limit after a ReLU is idempotent, so the result is the
 * same either way. */
static void qgemm_impl(const dav2_tensor_t *a, const conv_desc_t *cv,
                       const dav2_qw_t *wt, const dav2_tensor_t *res, int relu,
                       int gelu, dav2_tensor_t *out)
{
    relu6_hw = 0;
    qgemm_impl_core(a, cv, wt, res, relu, gelu, out);
    if (relu != 2 || relu6_hw)
        return;
    const int32_t top = relu6_top(out->scale);
    const int total = out->n * out->c;
    int32_t omax = 0;
    for (int i = 0; i < total; i++) {
        int32_t v = out->v[i];
        if (v > top) out->v[i] = (int16_t)(v = top);
        if (v > omax) omax = v;
    }
    out->amax_q = omax;
}

/* -------------------------------------------------------------- LayerNorm */

/* round(d * mult / 2^shift) for shift >= 33: apply_multiplier's first
 * case, with rnd = 2^(shift-33) and s = shift - 32 computed by the caller
 * once per row or tensor */
static inline int32_t mul_hi_round(int32_t d, int32_t mult, int32_t rnd, int s)
{
    return (mulh32(d, mult) + rnd) >> s;
}

static void layernorm_affine_cpu(const dav2_tensor_t *in, const int32_t *gq,
                             const int32_t *bq, dav2_tensor_t *out)
{
    const int N = in->n, C = in->c;
    const size_t mark = dav2_arena_mark();

    /* All integer. Per element (N*C = 31k):
     *
     *   out = (z * g[c] + b[c]) / scale,   z = (x - mean) * r,
     *
     * with r = s * inv_std per row, g in Q15 and b in Q16 (converted
     * offline, dav2_blob_int.py). Per row (N = 82), the statistics are
     * exact integers:
     *
     *   var_q = (C * sum(x^2) - sum(x)^2) / C^2        (in units of s^2)
     *   r = s / sqrt(var_q * s^2 + eps) = 1 / sqrt(var_q + eps/s^2)
     *
     * and the reciprocal square root is a Newton iteration (xf_rsqrt).
     *
     * The second half, out = z * G[c] + B[c], is a per-channel multiply,
     * add and saturation: exactly the accelerator's requantisation job
     * with the channels as its rows. So the CPU computes only z (Q16, one
     * mulh per element), channel by channel into zc[c][n], and keeps each
     * channel's smallest and largest z. Those give the exact range of
     * z * g[c] + b[c] per channel, hence the output scale, before any
     * output exists. The job then applies g and b and the scale, saturates,
     * writes out[n][c] and reports the largest |out|. Without an
     * accelerator the CPU runs the same arithmetic (apply_multiplier), so
     * both give the same result. */
    int32_t *zc = (int32_t *)dav2_arena_alloc((size_t)N * C * sizeof(int32_t));
    int32_t *rowp = (int32_t *)dav2_arena_alloc((size_t)N * 5 * sizeof(int32_t));
    int32_t *par = (int32_t *)dav2_arena_alloc((size_t)C * 3 * sizeof(int32_t));
    if (!zc || !rowp || !par) { dav2_arena_release(mark); return; }

    /* per call: 1/C^2 and eps/s^2, eps = 1e-6 as in PyTorch (the exact
     * float32 value 1e-6f, 0x358637bd) unless a graph sets another
     * (dav2_ln_eps_bits) */
    const dav2_xf_t inv_c2 = xf_recip(xf_from_int((int64_t)C * C));
    const dav2_xf_t inv_s  = xf_recip(in->scale);
    const dav2_xf_t eps_s2 = xf_mul(xf_from_f32_bits(dav2_ln_eps_bits), xf_mul(inv_s, inv_s));
    const int wide = (((uintptr_t)in->v | (uintptr_t)out->v) & 3u) == 0 && (C & 3) == 0;
    const int fast = wide;
    SUB_START();
    for (int n = 0; n < N; n++) {
        const int16_t *row = in->v + (size_t)n * C;
        int32_t sum = 0;
        uint64_t sq = 0;
        if (wide) {
            /* x^2 in 32 bits, 64 at a time: activations are within
             * +-DAV2_ACT_QMAX, and 64 * 8191^2 < 2^32 */
            const uint32_t *rw = (const uint32_t *)row;
            for (int c0 = 0; c0 < C / 2; c0 += 32) {
                const int c1 = c0 + 32 < C / 2 ? c0 + 32 : C / 2;
                uint32_t sq32 = 0;
                #pragma GCC unroll 4
                for (int c = c0; c < c1; c++) {
                    uint32_t x = rw[c];
                    int32_t d0 = lo16(x), d1 = hi16(x);
                    sum += d0 + d1;
                    sq32 += (uint32_t)(d0 * d0) + (uint32_t)(d1 * d1);
                }
                sq += sq32;
            }
        } else {
            for (int c = 0; c < C; c++) {
                int32_t d = (int32_t)row[c];
                sum += d;
                sq += (uint64_t)((int64_t)d * (int64_t)d);
            }
        }
        int64_t num = (int64_t)C * (int64_t)sq - (int64_t)sum * sum;  /* C^2 * var_q, exact */
        if (num < 0) num = 0;
        dav2_xf_t v = xf_add(xf_mul(xf_from_int(num), inv_c2), eps_s2);
        int32_t am; int ash;
        xf_to_mult(xf_rsqrt(v), &am, &ash);                   /* r */
        /* z = round(d16 * am / 2^ash) as one mulh: (mulh(d16 << up, am) +
         * rnd) >> (sh - 32) with sh = max(ash, 33), up = sh - ash. A row with
         * ash < 33 has a small spread: r ~ 1/std = am 2^-ash gives std <
         * 2^(ash - 30), and |d16| <= sqrt(C - 1) std 2^16 < 2^(ash - 10), so
         * d16 << up < 2^23 fits. The rounding constant is a multiple of 2^32,
         * so this is exactly apply_multiplier's result. */
        const int shz = ash > 33 ? ash : 33;
        int32_t *p = rowp + (size_t)n * 5;
        p[0] = mean_q16(sum, C);            /* mean in Q16, halves away from zero */
        p[1] = am;
        p[2] = shz - 32;
        p[3] = 1 << (shz - 33);
        p[4] = shz - ash;
    }
    SUB_LAP(DAV2_SUB_LN_STATS);

    /* z = (x - mean) * r in Q16, two channels at a time, into zc[c][n],
     * with each channel's extremes. |z| <= sqrt(C - 1) < 2^5, so z16 fits. */
    int64_t ymax_all = 0;                          /* largest |y| in Q16 */
    for (int c = 0; c < C; c += (fast ? 2 : 1)) {
        int32_t lo0 = 0x7fffffff, hi0 = -0x7fffffff - 1, lo1 = lo0, hi1 = hi0;
        int32_t *z0 = zc + (size_t)c * N;
        if (fast) {
            int32_t *z1 = z0 + N;
            const int16_t *col = in->v + c;
            #pragma GCC unroll 2
            for (int n = 0; n < N; n++) {
                const int32_t *p = rowp + (size_t)n * 5;
                uint32_t x = *(const uint32_t *)(col + (size_t)n * C);
                const int sh = p[2], up = p[4];
                int32_t a = (mulh32(((lo16(x) << 16) - p[0]) << up, p[1]) + p[3]) >> sh;
                int32_t b = (mulh32(((hi16(x) << 16) - p[0]) << up, p[1]) + p[3]) >> sh;
                z0[n] = a;
                z1[n] = b;
                if (a < lo0) lo0 = a;
                if (a > hi0) hi0 = a;
                if (b < lo1) lo1 = b;
                if (b > hi1) hi1 = b;
            }
        } else {
            for (int n = 0; n < N; n++) {
                const int32_t *p = rowp + (size_t)n * 5;
                int32_t a = (mulh32((((int32_t)in->v[(size_t)n * C + c] << 16) - p[0]) << p[4],
                                    p[1]) + p[3]) >> p[2];
                z0[n] = a;
                if (a < lo0) lo0 = a;
                if (a > hi0) hi0 = a;
            }
        }
        /* y = z g / 2^15 + b, Q16, at the channel's extremes */
        for (int k = 0; k < (fast ? 2 : 1); k++) {
            const int64_t g = gq[c + k], b = bq[c + k];
            const int64_t zl = k ? lo1 : lo0, zh = k ? hi1 : hi0;
            int64_t y0 = ((zl * g) >> 15) + b, y1 = ((zh * g) >> 15) + b;
            if (y0 < 0) y0 = -y0;
            if (y1 < 0) y1 = -y1;
            if (y0 > ymax_all) ymax_all = y0;
            if (y1 > ymax_all) ymax_all = y1;
        }
    }
    SUB_LAP(DAV2_SUB_LN_Y);

    /* the scale, then per channel: mult = g / 2^31 / scale, bias = b / 2^16
     * / scale. mult = mulh(g << 12, F.m) with F = 2^-31 / scale: the same
     * shift F.sh - 20 for every channel; |g| < 2^19, so g << 12 fits. */
    dav2_xf_t out_scale = ymax_all ? xf_div(xf_norm(ymax_all, 16), xf_from_int(DAV2_ACT_QMAX))
                                   : XF_ONE;
    dav2_xf_t inv = xf_recip(out_scale);
    dav2_xf_t F = inv;
    F.sh += 31;
    int shift = F.sh - 20, r = 0;
    if (shift > 62) { r = shift - 62; shift = 62; }
    if (r > 31) r = 31;
    const int shift_ok = shift >= 1;
    for (int c = 0; c < C; c++) {
        if (shift_ok) {
            par[3 * c] = mulh32(gq[c] << 12, F.m) >> r;
            par[3 * c + 1] = shift;
        } else {                           /* factor >= 1: never in this model */
            int sh;
            xf_to_mult(xf_mul(xf_norm(gq[c], 31), inv), &par[3 * c], &sh);
            par[3 * c + 1] = sh;
        }
        par[3 * c + 2] = sat_i32(shr_round64((int64_t)bq[c] * inv.m, inv.sh + 16));
    }

    int32_t omax = -1;
    if (!(C & 1) && !dav2_accel_requant(zc, N, C, par, out->v, &omax)) {
        omax = -1;
    }
    if (omax < 0) {
        /* no accelerator: the same arithmetic on the CPU */
        omax = 0;
        for (int n = 0; n < N; n++) {
            int16_t *orow = out->v + (size_t)n * C;
            for (int c = 0; c < C; c++) {
                int32_t o = sat_act(apply_multiplier(zc[(size_t)c * N + n], par[3 * c],
                                                     par[3 * c + 1]) + par[3 * c + 2]);
                orow[c] = (int16_t)o;
                if (o < 0) o = -o;
                if (o > omax) omax = o;
            }
        }
    }
    SUB_LAP(DAV2_SUB_LN_OUT);
    out->scale = out_scale;
    out->n = N;
    out->c = C;
    out->amax_q = omax;
    dav2_arena_release(mark);
}

/* A requantisation job over int16 input (the block's A16 mode):
 * out[n][m] = sat14(round(in[m][n] * mult_m / 2^shift_m) + bias_m), in
 * rows of N int16, out rows of M int16. On the accelerator when it has the
 * mode, otherwise the same arithmetic on the CPU. Returns the largest
 * |out|. */
static int32_t requant16(const int16_t *in, int N, int M, const int32_t *par, int16_t *out,
                         uint32_t *ostats)
{
    /* ostats, if given, receives each output row's {max, min}: from the
     * block (CTRL.ostats), or found here */
    int32_t amax = -1;
    if (dav2_accel_requant16(in, N, M, par, out, &amax, ostats))
        return amax;
    if (ostats && dav2_accel_requant16(in, N, M, par, out, &amax, 0)) {
        for (int n = 0; n < N; n++) {
            const int16_t *orow = out + (size_t)n * M;
            int32_t mx = orow[0], mn = orow[0];
            for (int m = 1; m < M; m++) {
                if (orow[m] > mx) mx = orow[m];
                if (orow[m] < mn) mn = orow[m];
            }
            ostats[n] = ((uint32_t)(uint16_t)mx << 16) | (uint16_t)mn;
        }
        return amax;
    }
    amax = 0;
    for (int n = 0; n < N; n++) {
        int16_t *orow = out + (size_t)n * M;
        int32_t mx = -32768, mn = 32767;
        for (int m = 0; m < M; m++) {
            int32_t o = sat_act(apply_multiplier(in[(size_t)m * N + n], par[3 * m],
                                                 par[3 * m + 1]) + par[3 * m + 2]);
            orow[m] = (int16_t)o;
            if (o > mx) mx = o;
            if (o < mn) mn = o;
            if (o < 0) o = -o;
            if (o > amax) amax = o;
        }
        if (ostats)
            ostats[n] = ((uint32_t)(uint16_t)mx << 16) | (uint16_t)mn;
    }
    return amax;
}

/* A row's sum and sum of squares, and its extremes unless they are known
 * (rst): x^2 in 32 bits, 64 at a time (activations are within
 * +-DAV2_ACT_QMAX, and 64 * 8191^2 < 2^32). The loop without the extremes
 * has no compare per value; a compare costs a taken branch (3 cycles)
 * whenever the extreme does not change. */
static inline void row_stats(const int16_t *row, int C, int wide, const uint32_t *rst,
                             const uint32_t *rsum, int32_t *sum_out, uint64_t *sq_out,
                             int32_t *xmax_out, int32_t *xmin_out)
{
    int32_t sum = 0, xmax = -32768, xmin = 32767;
    uint64_t sq = 0;
    if (rst && rsum) {
        /* all four from the requantisation job that wrote the row */
        sum = (int32_t)rsum[0];
        sq = ((uint64_t)rsum[2] << 32) | rsum[1];
        xmax = (int16_t)(*rst >> 16);
        xmin = (int16_t)(*rst & 0xffffu);
    } else if (wide && rst) {
        const uint32_t *rw = (const uint32_t *)row;
        for (int c0 = 0; c0 < C / 2; c0 += 32) {
            const int c1 = c0 + 32 < C / 2 ? c0 + 32 : C / 2;
            uint32_t sq32 = 0;
            #pragma GCC unroll 8
            for (int c = c0; c < c1; c++) {
                uint32_t x = rw[c];
                int32_t d0 = lo16(x), d1 = hi16(x);
                sum += d0 + d1;
                sq32 += (uint32_t)(d0 * d0) + (uint32_t)(d1 * d1);
            }
            sq += sq32;
        }
        xmax = (int16_t)(*rst >> 16);
        xmin = (int16_t)(*rst & 0xffffu);
    } else if (wide) {
        const uint32_t *rw = (const uint32_t *)row;
        for (int c0 = 0; c0 < C / 2; c0 += 32) {
            const int c1 = c0 + 32 < C / 2 ? c0 + 32 : C / 2;
            uint32_t sq32 = 0;
            #pragma GCC unroll 4
            for (int c = c0; c < c1; c++) {
                uint32_t x = rw[c];
                int32_t d0 = lo16(x), d1 = hi16(x);
                sum += d0 + d1;
                sq32 += (uint32_t)(d0 * d0) + (uint32_t)(d1 * d1);
                if (d0 > xmax) xmax = d0;
                if (d0 < xmin) xmin = d0;
                if (d1 > xmax) xmax = d1;
                if (d1 < xmin) xmin = d1;
            }
            sq += sq32;
        }
    } else {
        for (int c = 0; c < C; c++) {
            int32_t d = (int32_t)row[c];
            sum += d;
            sq += (uint64_t)((int64_t)d * (int64_t)d);
            if (d > xmax) xmax = d;
            if (d < xmin) xmin = d;
        }
    }
    *sum_out = sum; *sq_out = sq; *xmax_out = xmax; *xmin_out = xmin;
}

/* LayerNorm's output scale from the largest |y| (Q16), and the parameters
 * of the channels' requantisation: per channel G = g zs / scale and
 * B = b / scale, G = mulh(g << 12, F.m) >> rr with F = zs 2^-15 / scale and
 * one shift F.sh - 20 for every channel. B = round(b inv.m / 2^s),
 * s = inv.sh + 16: for s >= 33 the rounding constant is a multiple of 2^32,
 * so it is (mulh(b, inv.m) + 2^(s-33)) >> (s-32), which fits 32 bits. */
typedef struct {
    dav2_xf_t out_scale, inv, F;
    int shift, rr, bs, b_fast;
} ln_scale_t;

static void ln_out_scale(int64_t ymax_all, dav2_xf_t zs, ln_scale_t *ls)
{
    ls->out_scale = ymax_all ? xf_div(xf_norm(ymax_all, 16), xf_from_int(DAV2_ACT_QMAX))
                             : XF_ONE;
    ls->inv = xf_recip(ls->out_scale);
    ls->F = xf_mul(zs, ls->inv);
    ls->F.sh += 15;
    ls->shift = ls->F.sh - 20;
    ls->rr = 0;
    if (ls->shift > 62) { ls->rr = ls->shift - 62; ls->shift = 62; }
    if (ls->rr > 31) ls->rr = 31;
    ls->bs = ls->inv.sh + 16;
    ls->b_fast = ls->bs >= 33 && ls->bs <= 62;
}

static void layernorm_affine(const dav2_tensor_t *in, const int32_t *gq,
                             const int32_t *bq, dav2_tensor_t *out)
{
    const int N = in->n, C = in->c;
    const size_t mark = dav2_arena_mark();

    /* All integer, in three steps, two of them requantisation jobs:
     *
     *   1. CPU, per token n: mean, r = s * inv_std (exact integer
     *      statistics, xf_rsqrt) and the extremes of x. They give the
     *      largest |z| of the tensor, z = (x - mean) * r, hence a common
     *      14-bit scale zs for z.
     *   2. Job, tokens as rows: zq[c][n] = sat14(round(x[n][c] * mult_n)
     *      + bias_n), mult_n = r_n / zs, bias_n = -round(mean_n r_n / zs).
     *      The output is channel by channel, the layout step 3 reads.
     *   3. CPU: each channel's smallest and largest zq (contiguous rows,
     *      one pass), hence the exact range of y = zq zs g[c] + b[c] and
     *      the output scale. Job, channels as rows: out[n][c] =
     *      sat14(round(zq[c][n] * G_c) + B_c) with G_c = g_c zs / scale,
     *      B_c = b_c / scale.
     *
     * Both jobs read int16 (the block's A16 mode); without it the CPU runs
     * the same arithmetic. zq keeps 14 bits of z, the same resolution as
     * the output. */
    int16_t *zq   = (int16_t *)dav2_arena_alloc((size_t)N * C * sizeof(int16_t));
    int32_t *rowp = (int32_t *)dav2_arena_alloc((size_t)N * 3 * sizeof(int32_t));
    int32_t *parn = (int32_t *)dav2_arena_alloc((size_t)(N > C ? N : C) * 3 * sizeof(int32_t));
    if (!zq || !rowp || !parn || (N & 1)) {
        dav2_arena_release(mark);
        layernorm_affine_cpu(in, gq, bq, out);
        return;
    }

    const dav2_xf_t inv_c2 = xf_recip(xf_from_int((int64_t)C * C));
    const dav2_xf_t inv_s  = xf_recip(in->scale);
    const dav2_xf_t eps_s2 = xf_mul(xf_from_f32_bits(0x358637bdu), xf_mul(inv_s, inv_s));
    const int wide = (((uintptr_t)in->v) & 3u) == 0 && (C & 1) == 0;
    SUB_START();
    dav2_xf_t zmax_all = XF_ZERO;
    for (int n = 0; n < N; n++) {
        const int16_t *row = in->v + (size_t)n * C;
        int32_t sum, xmax, xmin;
        uint64_t sq;
        row_stats(row, C, wide, in->rst ? in->rst + n : 0,
                  in->rsum ? in->rsum + 3 * n : 0, &sum, &sq, &xmax, &xmin);
        int64_t num = (int64_t)C * (int64_t)sq - (int64_t)sum * sum;  /* C^2 * var_q, exact */
        if (num < 0) num = 0;
        dav2_xf_t r = xf_rsqrt(xf_add(xf_mul(xf_from_int(num), inv_c2), eps_s2));
        int32_t mean16 = mean_q16(sum, C);
        int32_t dmax = (xmax << 16) - mean16, dmin = (xmin << 16) - mean16;
        int32_t dev = dmax > -dmin ? dmax : -dmin;
        dav2_xf_t zmax = xf_mul(xf_norm(dev, 16), r);
        if (xf_cmp_abs(zmax, zmax_all) > 0) zmax_all = zmax;
        int32_t *p = rowp + (size_t)n * 3;
        p[0] = mean16; p[1] = r.m; p[2] = r.sh;
    }

    /* step 2: per token, mult = r / zs, bias = -mean r / zs */
    dav2_xf_t zs = zmax_all.m ? xf_div(zmax_all, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    dav2_xf_t izs = xf_recip(zs);
    for (int n = 0; n < N; n++) {
        const int32_t *p = rowp + (size_t)n * 3;
        dav2_xf_t k = xf_mul((dav2_xf_t){ p[1], p[2] }, izs);
        int sh;
        xf_to_mult(k, &parn[3 * n], &sh);
        parn[3 * n + 1] = sh;
        parn[3 * n + 2] = (int32_t)-xf_round(xf_mul(xf_norm(p[0], 16), k), 0);
    }
    SUB_LAP(DAV2_SUB_LN_STATS);
    /* ZS = zs 2^32 (|zq g| < 2^33, ZS < 2^24: the product fits int64) */
    const int64_t ZS = xf_round(zs, 32);

    /* Steps 2 and 3 in the block (CTRL.ln): phase A makes zq and the
     * largest |y|, phase B the output with the parameters below. The same
     * arithmetic as the two jobs and the CPU pass that follow, so the same
     * result; on a decline or a failure they run instead (x is intact). */
    uint64_t ym;
    if (dav2_accel_ln_ok() && ZS >= 0 && ZS < ((int64_t)1 << 25)
        && dav2_accel_ln_a(in->v, (uint32_t)C * 2u, N, C, parn, gq, bq, (uint32_t)ZS, &ym)) {
        SUB_LAP(DAV2_SUB_LN_Y);
        ln_scale_t ls;
        ln_out_scale((int64_t)ym, zs, &ls);
        int32_t omax;
        if (ls.shift >= 1 && ls.b_fast
            && dav2_accel_ln_b(N, C, out->v, (uint32_t)C * 2u, ls.F.m, ls.inv.m, ls.shift,
                               ls.rr, ls.bs - 32, &omax)) {
            SUB_LAP(DAV2_SUB_LN_OUT);
            out->scale = ls.out_scale;
            out->n = N;
            out->c = C;
            out->amax_q = omax;
            dav2_arena_release(mark);
            return;
        }
    }

    /* rows n, C columns -> zq[c][n], and each channel's {max, min} */
    uint32_t *zst = (uint32_t *)dav2_arena_alloc((size_t)C * sizeof(uint32_t));
    requant16(in->v, C, N, parn, zq, zst);

    /* step 3: channel extremes of zq, the exact range of y in Q16 */
    int64_t ymax_all = 0;
    for (int c = 0; c < C; c++) {
        const int16_t *zr = zq + (size_t)c * N;
        int32_t lo = 32767, hi = -32768;
        if (zst) {
            hi = (int16_t)(zst[c] >> 16);
            lo = (int16_t)(zst[c] & 0xffffu);
        } else if ((N & 1) == 0 && (((uintptr_t)zr) & 3u) == 0) {
            const uint32_t *zw = (const uint32_t *)zr;
            #pragma GCC unroll 4
            for (int n = 0; n < N / 2; n++) {
                uint32_t w = zw[n];
                int32_t a = lo16(w), b = hi16(w);
                if (a < lo) lo = a;
                if (a > hi) hi = a;
                if (b < lo) lo = b;
                if (b > hi) hi = b;
            }
        } else {
            for (int n = 0; n < N; n++) {
                if (zr[n] < lo) lo = zr[n];
                if (zr[n] > hi) hi = zr[n];
            }
        }
        const int64_t b = bq[c];
        /* lo g ZS and hi g ZS with G = g ZS once per channel, each as two
         * 32-bit partial products in wrap-around 64-bit arithmetic: exact,
         * since the true value is below 2^57 (see above) */
        const int64_t G = (int64_t)gq[c] * ZS;
        const int32_t Gh = (int32_t)(G >> 32);
        const uint32_t Gl = (uint32_t)G;
        const int64_t p0 = (int64_t)(((uint64_t)((int64_t)lo * Gh) << 32)
                                     + (uint64_t)((int64_t)lo * (int64_t)Gl));
        const int64_t p1 = (int64_t)(((uint64_t)((int64_t)hi * Gh) << 32)
                                     + (uint64_t)((int64_t)hi * (int64_t)Gl));
        int64_t y0 = (p0 >> 31) + b;                        /* Q15 * 2^32 >> 31 = Q16 */
        int64_t y1 = (p1 >> 31) + b;
        if (y0 < 0) y0 = -y0;
        if (y1 < 0) y1 = -y1;
        if (y0 > ymax_all) ymax_all = y0;
        if (y1 > ymax_all) ymax_all = y1;
    }
    SUB_LAP(DAV2_SUB_LN_Y);

    ln_scale_t ls;
    ln_out_scale(ymax_all, zs, &ls);
    const dav2_xf_t out_scale = ls.out_scale, inv = ls.inv, F = ls.F;
    const int shift = ls.shift, rr = ls.rr, bs = ls.bs, b_fast = ls.b_fast;
    for (int c = 0; c < C; c++) {
        if (shift >= 1) {
            parn[3 * c] = mulh32(gq[c] << 12, F.m) >> rr;
            parn[3 * c + 1] = shift;
        } else {                           /* factor >= 1: never in this model */
            int sh;
            xf_to_mult(xf_mul(xf_norm(gq[c], 15), F), &parn[3 * c], &sh);
            parn[3 * c + 1] = sh;
        }
        parn[3 * c + 2] = b_fast
            ? (int32_t)(((int64_t)mulh32(bq[c], inv.m) + ((int64_t)1 << (bs - 33))) >> (bs - 32))
            : sat_i32(shr_round64((int64_t)bq[c] * inv.m, bs));
    }
    int32_t omax = requant16(zq, N, C, parn, out->v, 0);   /* rows c, N columns -> out[n][c] */
    SUB_LAP(DAV2_SUB_LN_OUT);
    out->scale = out_scale;
    out->n = N;
    out->c = C;
    out->amax_q = omax;
    dav2_arena_release(mark);
}

/* layernorm_plain in parts (dav2_lnplain_t, dav2.h): begin runs pass 1
 * and fixes the output scale; each step makes one output row, so the rows
 * can be made as background work while the block runs (dav2_background_set).
 * Rows below skip are not written: out row n - skip is input row n. */
static int lnplain_step(dav2_producer_t *pr)
{
    dav2_lnplain_t *s = (dav2_lnplain_t *)pr;
    if (s->n >= s->N)
        return 0;
    const uint64_t t0 = dav2_cycles();
    const dav2_tensor_t *in = s->in;
    const int C = s->C, wide = s->wide, n = s->n;
    const int32_t *rp = s->rp;
    const dav2_xf_t inv16 = s->inv16;
    const int32_t *p = rp + (size_t)n * 5;
    const int32_t mean16 = p[0];
    dav2_xf_t r = { p[1], p[2] };
    int32_t cm; int csh;
    xf_to_mult(xf_mul(r, inv16), &cm, &csh);

    /* the row's largest |out|, from its extremes (see above) */
    int32_t e0 = sat_act(apply_multiplier(p[3], cm, csh));
    int32_t e1 = sat_act(apply_multiplier(p[4], cm, csh));
    if (e0 < 0) e0 = -e0;
    if (e1 < 0) e1 = -e1;
    if (e0 > s->omax) s->omax = e0;
    if (e1 > s->omax) s->omax = e1;

    const int16_t *row = in->v + (size_t)n * C;
    int16_t *orow = s->out_v + (size_t)(n - s->skip) * C;
    if (wide && csh >= 33) {
        /* apply_multiplier's shift >= 33 case with the row's constants
         * hoisted: one mulh, an add and a shift per element */
        const int32_t rnd = 1 << (csh - 33);
        const int sh = csh - 32;
        const uint32_t *rw = (const uint32_t *)row;
        uint32_t *ow = (uint32_t *)orow;
        #pragma GCC unroll 4
        for (int c = 0; c < C / 2; c++) {
            uint32_t x = rw[c];
            int32_t d0 = (lo16(x) << 16) - mean16, d1 = (hi16(x) << 16) - mean16;
            int32_t h0 = (int32_t)(((int64_t)d0 * (int64_t)cm) >> 32);
            int32_t h1 = (int32_t)(((int64_t)d1 * (int64_t)cm) >> 32);
            ow[c] = pack16(sat_act((h0 + rnd) >> sh), sat_act((h1 + rnd) >> sh));
        }
    } else {
        for (int c = 0; c < C; c++)
            orow[c] = sat_act(apply_multiplier(((int32_t)row[c] << 16) - mean16, cm, csh));
    }
    s->n++;
    pr->done_pix = s->n - s->skip;
    if (s->bg) {                    /* as background work: its own bucket */
        dav2_prof_add(DAV2_PROF_LAYERNORM, dav2_cycles() - t0);
        dav2_producer_cycles += dav2_cycles() - t0;
    }
    return s->n < s->N;
}

int dav2_lnplain_begin(dav2_lnplain_t *s, const dav2_tensor_t *in, int16_t *out_v, int skip)
{
    const int N = in->n, C = in->c;
    /* out = (x - mean) / std, without gamma and beta. The final norm's are
     * folded into the weights of the layers that read its output
     * (dav2_blob_int.py). All integer.
     *
     * Pass 1, per row: sum(x), sum(x^2), max(x) and min(x). The statistics
     * are exact integers:
     *
     *   var_q = (C * sum(x^2) - sum(x)^2) / C^2        (in units of s^2)
     *   r = s * inv_std = 1 / sqrt(var_q + eps/s^2)    (xf_rsqrt)
     *
     * and z = (x - mean) * r. z is a non-decreasing function of x, so the
     * row's largest |z| is at its max or min. The largest |z| of all rows
     * gives the output scale before any output exists.
     *
     * Pass 2, per element: one multiply, out = round((x - mean) * r / scale),
     * with x - mean in Q16 and r / scale as one (mult, shift) pair per row.
     * With gamma and beta (layernorm_affine), the output range is not known
     * before the outputs exist, so that version stores an int32
     * intermediate and requantises it in a third pass. */
    memset(s, 0, sizeof *s);
    s->base.step = lnplain_step;
    s->base.total_pix = N - skip;
    s->in_t = *in;                  /* the caller's tensor may change later */
    s->in = &s->in_t;
    s->out_v = out_v; s->skip = skip; s->N = N; s->C = C; s->n = N;
    int32_t *rp = s->rp = (int32_t *)dav2_arena_alloc((size_t)N * 5 * sizeof(int32_t));
    if (!rp) { s->base.done_pix = s->base.total_pix; return 0; }

    /* per call: 1/C^2 and eps/s^2, eps = 1e-6 as in PyTorch (the exact
     * float32 value 1e-6f, 0x358637bd) */
    const dav2_xf_t inv_c2 = xf_recip(xf_from_int((int64_t)C * C));
    const dav2_xf_t inv_s  = xf_recip(in->scale);
    const dav2_xf_t eps_s2 = xf_mul(xf_from_f32_bits(0x358637bdu), xf_mul(inv_s, inv_s));
    const int wide = (((uintptr_t)in->v | (uintptr_t)out_v) & 3u) == 0 && (C & 3) == 0;
    dav2_xf_t zmax_all = XF_ZERO;
    for (int n = 0; n < N; n++) {
        const int16_t *row = in->v + (size_t)n * C;
        int32_t sum, xmax, xmin;
        uint64_t sq;
        row_stats(row, C, wide, in->rst ? in->rst + n : 0,
                  in->rsum ? in->rsum + 3 * n : 0, &sum, &sq, &xmax, &xmin);
        int64_t num = (int64_t)C * (int64_t)sq - (int64_t)sum * sum;  /* C^2 * var_q, exact */
        if (num < 0) num = 0;
        dav2_xf_t r = xf_rsqrt(xf_add(xf_mul(xf_from_int(num), inv_c2), eps_s2));

        /* mean in Q16, rounded half away from zero */
        int32_t mean16 = mean_q16(sum, C);
        int32_t dmax = (xmax << 16) - mean16, dmin = (xmin << 16) - mean16;
        int32_t dev = dmax > -dmin ? dmax : -dmin;
        dav2_xf_t zmax = xf_mul(xf_norm(dev, 16), r);
        if (xf_cmp_abs(zmax, zmax_all) > 0) zmax_all = zmax;

        int32_t *p = rp + (size_t)n * 5;
        p[0] = mean16; p[1] = r.m; p[2] = r.sh; p[3] = dmax; p[4] = dmin;
    }

    s->out_scale = zmax_all.m ? xf_div(zmax_all, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    s->inv16 = xf_recip(s->out_scale);
    s->inv16.sh += 16;                               /* x - mean is in Q16 */
    s->wide = wide;
    s->n = skip;
    return 1;
}

static void layernorm_plain(const dav2_tensor_t *in, dav2_tensor_t *out)
{
    const size_t mark = dav2_arena_mark();
    dav2_lnplain_t s;
    if (dav2_lnplain_begin(&s, in, out->v, 0))
        while (lnplain_step(&s.base))
            ;
    out->scale = s.out_scale;
    out->n = in->n;
    out->c = in->c;
    out->amax_q = s.omax;
    dav2_arena_release(mark);
}

void dav2_layernorm(const dav2_tensor_t *in, const int32_t *gq, const int32_t *bq,
                    dav2_tensor_t *out)
{
    PROF_START();
    if (gq)
        layernorm_affine(in, gq, bq, out);
    else
        layernorm_plain(in, out);
    PROF_STOP(DAV2_PROF_LAYERNORM);
    trace_tensor("layernorm", out);
}

/* The elements e0 .. e1 - 1 (even for the word paths) of the sum; the
 * largest |value| goes into *omax_io. */
static void add_range(const dav2_tensor_t *a, const dav2_tensor_t *b, dav2_tensor_t *out,
                      int wide, int small, int32_t ma, int sa, int32_t mb, int sb,
                      int e0, int e1, int32_t *omax_io)
{
    int32_t omax = *omax_io;
    if (wide && sa >= 17 && sa <= 47 && sb >= 17 && sb <= 47 && small) {
        /* round(v m / 2^s) with m = mh 2^16 + ml, all in 32 bits and with
         * two 1-cycle multiplies instead of a 6-cycle mulh:
         *   (v mh + ((v ml) >> 16) + 2^(s-17)) >> (s-16),
         * since 2^(s-1) is a multiple of 2^16 and floor shifts compose.
         * |v| < 2^14: |v mh| < 2^29, |v ml| < 2^30, 2^(s-17) <= 2^30. */
        const int32_t mah = ma >> 16, mal = ma & 0xffff, mbh = mb >> 16, mbl = mb & 0xffff;
        const int32_t ra = 1 << (sa - 17), rb = 1 << (sb - 17);
        const int ka = sa - 16, kb = sb - 16;
        const uint32_t *aw = (const uint32_t *)a->v, *bw = (const uint32_t *)b->v;
        uint32_t *ow = (uint32_t *)out->v;
        #pragma GCC unroll 2
        for (int i = e0 / 2; i < e1 / 2; i++) {
            uint32_t x = aw[i], y = bw[i];
            int32_t x0 = lo16(x), x1 = hi16(x), y0 = lo16(y), y1 = hi16(y);
            int32_t r0 = sat_act(((x0 * mah + ((x0 * mal) >> 16) + ra) >> ka)
                               + ((y0 * mbh + ((y0 * mbl) >> 16) + rb) >> kb));
            int32_t r1 = sat_act(((x1 * mah + ((x1 * mal) >> 16) + ra) >> ka)
                               + ((y1 * mbh + ((y1 * mbl) >> 16) + rb) >> kb));
            ow[i] = pack16(r0, r1);
            if (r0 < 0) r0 = -r0;
            if (r1 < 0) r1 = -r1;
            if (r0 > omax) omax = r0;
            if (r1 > omax) omax = r1;
        }
    } else if (wide && sa >= 17 && sb >= 17) {
        /* The factors are near 1, so the shifts are about 31 and
         * apply_multiplier takes its slower branch (shift <= 32). With the
         * int16 input moved up by 16 bits the shift becomes >= 33 and one
         * mulh does it: round(v m / 2^s) = round((v 2^16) m / 2^(s+16)),
         * the same value. |v| < 2^15, so v << 16 fits. */
        const int32_t ra = 1 << (sa + 16 - 33), rb = 1 << (sb + 16 - 33);
        const int ka = sa + 16 - 32, kb = sb + 16 - 32;
        const uint32_t *aw = (const uint32_t *)a->v, *bw = (const uint32_t *)b->v;
        uint32_t *ow = (uint32_t *)out->v;
        #pragma GCC unroll 2
        for (int i = e0 / 2; i < e1 / 2; i++) {
            uint32_t x = aw[i], y = bw[i];
            int32_t r0 = sat_act(((mulh32(lo16(x) << 16, ma) + ra) >> ka)
                               + ((mulh32(lo16(y) << 16, mb) + rb) >> kb));
            int32_t r1 = sat_act(((mulh32(hi16(x) << 16, ma) + ra) >> ka)
                               + ((mulh32(hi16(y) << 16, mb) + rb) >> kb));
            ow[i] = pack16(r0, r1);
            if (r0 < 0) r0 = -r0;
            if (r1 < 0) r1 = -r1;
            if (r0 > omax) omax = r0;
            if (r1 > omax) omax = r1;
        }
    } else if (wide) {
        const uint32_t *aw = (const uint32_t *)a->v, *bw = (const uint32_t *)b->v;
        uint32_t *ow = (uint32_t *)out->v;
        #pragma GCC unroll 4
        for (int i = e0 / 2; i < e1 / 2; i++) {
            uint32_t x = aw[i], y = bw[i];
            int32_t r0 = sat_act(apply_multiplier(lo16(x), ma, sa) + apply_multiplier(lo16(y), mb, sb));
            int32_t r1 = sat_act(apply_multiplier(hi16(x), ma, sa) + apply_multiplier(hi16(y), mb, sb));
            ow[i] = pack16(r0, r1);
            if (r0 < 0) r0 = -r0;
            if (r1 < 0) r1 = -r1;
            if (r0 > omax) omax = r0;
            if (r1 > omax) omax = r1;
        }
    } else {
        for (int i = e0; i < e1; i++) {
            int32_t v = sat_act(apply_multiplier(a->v[i], ma, sa)
                              + apply_multiplier(b->v[i], mb, sb));
            out->v[i] = (int16_t)v;
            if (v < 0) v = -v;
            if (v > omax) omax = v;
        }
    }
    *omax_io = omax;
}

/* dav2_add in parts (dav2_add_t, dav2.h): begin finds the scale, each step
 * adds step_elems elements (a producer for the next convolution). */
static int add_step(dav2_producer_t *pr)
{
    dav2_add_t *st = (dav2_add_t *)pr;
    /* with the VADD job the rows are the block's (add_need) */
    if (st->e >= st->total || st->hw)
        return 0;
    const uint64_t t0 = dav2_cycles();
    int e1 = st->e + st->step_elems;
    if (e1 > st->total) e1 = st->total;
    add_range(st->a, st->b, st->out, st->wide, st->small, st->ma, st->sa, st->mb, st->sb,
              st->e, e1, &st->omax);
    st->e = e1;
    pr->done_pix = st->e / st->out->c;
    if (st->e >= st->total)
        st->out->amax_q = st->omax;
    dav2_prof_add(DAV2_PROF_ADD_RELU, dav2_cycles() - t0);
    dav2_producer_cycles += dav2_cycles() - t0;
    return st->e < st->total;
}

/* The rows a tile needs (dav2_producer_need): VADD jobs of up to 2048
 * elements, the CPU's add where a job is declined or fails. The waits'
 * steps (add_step) stay on the CPU. */
static void add_need(dav2_producer_t *pr, int npix)
{
    dav2_add_t *st = (dav2_add_t *)pr;
    int e_end = npix * st->out->c;
    if (e_end > st->total) e_end = st->total;
    while (st->e < e_end) {
        /* claim the range first: the waits' steps (add_step) go on after it */
        const int e0 = st->e;
        int e1 = e0 + 2048;
        if (e1 > e_end) e1 = e_end;
        const int n = e1 - e0;
        st->e = e1;
        const uint64_t t0 = dav2_cycles();
        if (!(st->hw && (n & 3) == 0
              && dav2_accel_vadd_async(st->a->v + e0, st->b->v + e0, st->out->v + e0, n,
                                       st->ma, st->sa, st->mb, st->sb, &st->omax)
              && dav2_accel_finish()))
            add_range(st->a, st->b, st->out, st->wide, st->small, st->ma, st->sa, st->mb, st->sb,
                      e0, e1, &st->omax);
        dav2_producer_cycles += dav2_cycles() - t0;
    }
    pr->done_pix = st->e / st->out->c;
    if (st->e >= st->total)
        st->out->amax_q = st->omax;
}

void dav2_add_begin(dav2_add_t *st, const dav2_tensor_t *a, const dav2_tensor_t *b,
                    dav2_tensor_t *out, int step_pix)
{
    const int total = a->n * a->c;
    memset(st, 0, sizeof *st);
    st->base.step = add_step;
    st->base.total_pix = a->n;
    st->a = a; st->b = b; st->out = out;
    st->total = total;
    st->step_elems = (step_pix > 0 ? step_pix : a->n) * a->c;
    if (st->step_elems & 1) st->step_elems *= 2;      /* whole words */
    /* Upper bound on the sum's magnitude; at most one bit of range is lost.
     * The operands' ranges come from their producers when known (every
     * streaming operator records the largest |value| it wrote), otherwise
     * from a scan; either way the same number. */
    int32_t amax_a = a->amax_q, amax_b = b->amax_q;
    const int wide = st->wide = words_ok(a->v, b->v, out->v, total);
    if (amax_a >= 0 && amax_b >= 0) {
        /* nothing to scan */
    } else if (wide) {
        amax_a = 0; amax_b = 0;
        const uint32_t *aw = (const uint32_t *)a->v, *bw = (const uint32_t *)b->v;
        for (int i = 0; i < total / 2; i++) {
            uint32_t x = aw[i], y = bw[i];
            int32_t v0 = lo16(x), v1 = hi16(x), u0 = lo16(y), u1 = hi16(y);
            if (v0 < 0) v0 = -v0;
            if (v1 < 0) v1 = -v1;
            if (u0 < 0) u0 = -u0;
            if (u1 < 0) u1 = -u1;
            if (v0 > amax_a) amax_a = v0;
            if (v1 > amax_a) amax_a = v1;
            if (u0 > amax_b) amax_b = u0;
            if (u1 > amax_b) amax_b = u1;
        }
    } else {
        amax_a = 0; amax_b = 0;
        for (int i = 0; i < total; i++) {
            int32_t va = a->v[i] < 0 ? -a->v[i] : a->v[i];
            int32_t vb = b->v[i] < 0 ? -b->v[i] : b->v[i];
            if (va > amax_a) amax_a = va;
            if (vb > amax_b) amax_b = vb;
        }
    }
    add_params(amax_a, a->scale, amax_b, b->scale, &st->out_scale, &st->ma, &st->sa, &st->mb, &st->sb);

    st->small = amax_a <= 16383 && amax_b <= 16383;
    /* the VADD job for the rows a tile needs, when the block has it */
    st->hw = st->wide && dav2_accel_vadd_ok() && st->ma >= 0 && st->mb >= 0
          && st->sa >= 0 && st->sa <= 63 && st->sb >= 0 && st->sb <= 63;
    if (st->hw)
        st->base.need = add_need;
    out->n = a->n;
    out->c = a->c;
    out->scale = st->out_scale;
    out->amax_q = -1;                  /* set by the last step */
}

void dav2_add(const dav2_tensor_t *a, const dav2_tensor_t *b, dav2_tensor_t *out)
{
    PROF_START();
    dav2_add_t st;
    dav2_add_begin(&st, a, b, out, 0);
    int32_t omax = 0;
    int done = 0;
    if (st.hw) {
        /* the block's VADD job, in chunks of whole words; the tail below */
        while (st.total - done >= 4) {
            const int nc = st.total - done > 2048 ? 2048 : (st.total - done) & ~3;
            if (!dav2_accel_vadd_async(a->v + done, b->v + done, out->v + done, nc,
                                       st.ma, st.sa, st.mb, st.sb, &omax))
                break;
            done += nc;
        }
        if (!dav2_accel_finish()) {
            done = 0;                   /* the job failed: all on the CPU */
            omax = 0;
        }
    }
    add_range(a, b, out, st.wide, st.small, st.ma, st.sa, st.mb, st.sb, done, st.total, &omax);
    out->amax_q = omax;
    PROF_STOP(DAV2_PROF_ADD_RELU);
    trace_tensor("add", out);
}

void dav2_relu(dav2_tensor_t *t)
{
    const int total = t->n * t->c;
    PROF_START();
    int32_t omax = 0;
    if (words_ok(t->v, t->v, t->v, total)) {
        uint32_t *w = (uint32_t *)t->v;
        #pragma GCC unroll 4
        for (int i = 0; i < total / 2; i++) {
            uint32_t x = w[i];
            /* clear each half whose sign bit is set; skip the store if nothing changed */
            uint32_t neg = ((x >> 15) & 1u) * 0xffffu | ((x >> 31) & 1u) * 0xffff0000u;
            if (neg) { x &= ~neg; w[i] = x; }
            int32_t v0 = (int32_t)(x & 0xffffu), v1 = (int32_t)(x >> 16);
            if (v0 > omax) omax = v0;
            if (v1 > omax) omax = v1;
        }
    } else {
        for (int i = 0; i < total; i++) {
            if (t->v[i] < 0) t->v[i] = 0;
            if (t->v[i] > omax) omax = t->v[i];
        }
    }
    t->amax_q = omax;
    PROF_STOP(DAV2_PROF_ADD_RELU);
}

void dav2_copy_relu(dav2_tensor_t *dst, const dav2_tensor_t *src)
{
    const int total = src->n * src->c;
    PROF_START();
    int32_t omax = 0;
    if (words_ok(dst->v, src->v, src->v, total)) {
        const uint32_t *sw = (const uint32_t *)src->v;
        uint32_t *dw = (uint32_t *)dst->v;
        #pragma GCC unroll 4
        for (int i = 0; i < total / 2; i++) {
            uint32_t x = sw[i];
            /* clear each half whose sign bit is set */
            x &= ~(((x >> 15) & 1u) * 0xffffu | ((x >> 31) & 1u) * 0xffff0000u);
            dw[i] = x;
            int32_t v0 = (int32_t)(x & 0xffffu), v1 = (int32_t)(x >> 16);
            if (v0 > omax) omax = v0;
            if (v1 > omax) omax = v1;
        }
    } else {
        for (int i = 0; i < total; i++) {
            int16_t v = src->v[i] < 0 ? 0 : src->v[i];
            dst->v[i] = v;
            if (v > omax) omax = v;
        }
    }
    dst->n = src->n;
    dst->c = src->c;
    dst->scale = src->scale;
    dst->amax_q = omax;
    PROF_STOP(DAV2_PROF_ADD_RELU);
}

/* Max pooling, k x k windows with the given stride and zero padding
 * treated as "no value" (PyTorch's -inf padding). The values are only
 * compared, so the scale is the input's and the result is exact. */
void dav2_maxpool(const dav2_tensor_t *in, int h, int w, int k, int stride, int pad,
                  dav2_tensor_t *out)
{
    const int oh = (h + 2 * pad - k) / stride + 1;
    const int ow = (w + 2 * pad - k) / stride + 1;
    const int c = in->c;
    if (k == 2 && stride == 2 && pad == 0
        && dav2_accel_maxpool2(in->v, h, w, c, out->v)) {
        /* on the block; the largest |out| is found when a consumer needs it */
        out->n = oh * ow;
        out->c = c;
        out->scale = in->scale;
        out->amax_q = -1;
        return;
    }
    int32_t omax = 0;
    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            int16_t *o = out->v + ((size_t)oy * ow + ox) * c;
            for (int ch = 0; ch < c; ch++) o[ch] = -32768;
            for (int ky = 0; ky < k; ky++) {
                const int y = oy * stride - pad + ky;
                if (y < 0 || y >= h) continue;
                for (int kx = 0; kx < k; kx++) {
                    const int x = ox * stride - pad + kx;
                    if (x < 0 || x >= w) continue;
                    const int16_t *r = in->v + ((size_t)y * w + x) * c;
                    for (int ch = 0; ch < c; ch++)
                        if (r[ch] > o[ch]) o[ch] = r[ch];
                }
            }
            for (int ch = 0; ch < c; ch++) {
                const int32_t a = o[ch] < 0 ? -o[ch] : o[ch];
                if (a > omax) omax = a;
            }
        }
    }
    out->n = oh * ow;
    out->c = c;
    out->scale = in->scale;
    out->amax_q = omax;
}

/* Global average pooling: the mean of each channel over all rows, rounded
 * half away from zero. The scale is the input's. */
void dav2_avgpool_global(const dav2_tensor_t *in, dav2_tensor_t *out)
{
    const int n = in->n, c = in->c;
    int32_t omax = 0;
    for (int ch = 0; ch < c; ch++) {
        int32_t sum = 0;                 /* n * 8191 < 2^31 for n < 262144 */
        for (int i = 0; i < n; i++)
            sum += in->v[(size_t)i * c + ch];
        const int32_t q = sum >= 0 ? (sum + n / 2) / n : -((-sum + n / 2) / n);
        out->v[ch] = (int16_t)q;
        const int32_t a = q < 0 ? -q : q;
        if (a > omax) omax = a;
    }
    out->n = 1;
    out->c = c;
    out->scale = in->scale;
    out->amax_q = omax;
}

/* GELU is an elementwise map on a 14-bit input, so a 257-entry table with
 * linear interpolation reproduces it to well below quantisation noise. The
 * table costs 257 float evaluations per call, versus 126k for direct
 * evaluation. */
/* gelu(x) = x * Phi(x), with Phi the normal distribution function, read
 * from the table dav2_gelu_phi (Q30, z = -8 + i/128, generated offline by
 * dav2_blob_int.py --phi-header) with linear interpolation. The
 * interpolation error is below 2e-6; torch.nn.GELU's default is this exact
 * erf form. */
#define gelu_phi dav2_gelu_phi

static dav2_xf_t gelu_xf(dav2_xf_t x)
{
    const dav2_xf_t eight = { 1 << 30, 27 };             /* 8.0 */
    if (xf_cmp_abs(x, eight) >= 0)
        return x.m > 0 ? x : XF_ZERO;                   /* Phi = 1 or 0 */
    int64_t u = xf_round(x, 20) + ((int64_t)-DAV2_PHI_Z0 << 20);  /* (z + 8) in Q20 */
    int32_t idx = (int32_t)(u >> (20 - DAV2_PHI_STEP_LOG2));
    int32_t frac = (int32_t)(u & ((1 << (20 - DAV2_PHI_STEP_LOG2)) - 1));
    int64_t lo = gelu_phi[idx], hi = gelu_phi[idx + 1];
    int64_t phi = lo + (((hi - lo) * frac) >> (20 - DAV2_PHI_STEP_LOG2));
    return xf_mul(x, xf_norm(phi, DAV2_PHI_Q));
}

/* The GELU table for inputs of scale in_scale: T[x + 8192] for x in
 * -8192..8191 (16384 int16 in the DDR3 arena, 4-byte aligned), and the
 * scale of its outputs. Used by the CPU pass (dav2_gelu) and, loaded into
 * the accelerator's lookup-table RAM, by fc1's requantisation job
 * (dav2_qgemm_gelu); the same table, so the same result. */
static int16_t *gelu_table(dav2_xf_t in_scale, dav2_xf_t *out_scale_ret, int packed)
{
    /* The result first (it stays in the arena), then the 257 points as
     * temporaries above it, released at the end: on the stack they were
     * 2.5 kB of the deepest call path. */
    void *res = dav2_arena_alloc(packed ? 256 * sizeof(uint32_t) : 16384 * sizeof(int16_t));
    if (!res)
        return 0;
    const size_t tmark = dav2_arena_mark();
    dav2_xf_t *g = (dav2_xf_t *)dav2_arena_alloc(257 * sizeof(dav2_xf_t));
    int16_t *lut = (int16_t *)dav2_arena_alloc(257 * sizeof(int16_t));
    if (!g || !lut) {
        dav2_arena_release(tmark);
        return 0;
    }
    dav2_xf_t amax = XF_ZERO;
    for (int i = 0; i < 257; i++) {
        g[i] = gelu_xf(xf_mul(xf_from_int(i * 64 - 8192), in_scale));
        if (xf_cmp_abs(g[i], amax) > 0) amax = xf_abs(g[i]);
    }
    dav2_xf_t out_scale = amax.m ? xf_div(amax, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    dav2_xf_t inv = xf_recip(out_scale);

    for (int i = 0; i < 257; i++)
        lut[i] = sat_act((int32_t)xf_round(xf_mul(g[i], inv), 0));

    if (packed) {
        /* the 257 points for the block's interpolating table (CTRL.lutint):
         * word i = {lut[i+1], lut[i]}; it computes the entries below */
        uint32_t *pw = (uint32_t *)res;
        for (int i = 0; i < 256; i++)
            pw[i] = pack16(lut[i], lut[i + 1]);
        dav2_arena_release(tmark);
        *out_scale_ret = out_scale;
        return (int16_t *)pw;
    }

    /* A direct table: one int16 output per input value, T[x + 8192] for
     * x in -8192..8191, each entry the linear interpolation between the
     * 257 points above,
     *
     *   lut[i] + ((lut[i+1] - lut[i]) * f >> 6),  i = u >> 6, f = u & 63,
     *
     * so the element loop is one load per element and no arithmetic. The
     * table is built interval by interval with a running product (one add
     * per entry) and costs about a tenth of the element loop. It lives in
     * the DDR3 arena (32 kB): the stack is in the on-chip RAM, where a load
     * takes about 4 cycles longer than a DDR3 cache hit. The activations
     * cluster near zero, so the part of the table in use stays mostly in
     * the cache. */
    int16_t *tab = (int16_t *)res;
    for (int i = 0; i < 256; i++) {
        const int32_t lo = lut[i], step = lut[i + 1] - lut[i];
        int16_t *t = tab + 64 * i;
        int32_t acc = 0;
        /* one halfword store per entry: cheaper than packing pairs */
        #pragma GCC unroll 8
        for (int f = 0; f < 64; f++) {
            t[f] = (int16_t)(lo + (acc >> 6));
            acc += step;
        }
    }
    dav2_arena_release(tmark);
    *out_scale_ret = out_scale;
    return tab;
}

void dav2_gelu(dav2_tensor_t *t)
{
    PROF_START();
    SUB_START();
    const size_t mark = dav2_arena_mark();
    dav2_xf_t out_scale;
    int16_t *tab = gelu_table(t->scale, &out_scale, 0);
    if (!tab) { dav2_arena_release(mark); PROF_STOP(DAV2_PROF_GELU); return; }
    const int16_t *T = tab + 8192;

    SUB_LAP(DAV2_SUB_GELU_TABLE);
    const int total = t->n * t->c;
    /* The output's largest |value| is not tracked (amax_q = -1): GELU's
     * output only feeds fc2's GEMM, which needs the scale alone. */
    if (words_ok(t->v, t->v, t->v, total)) {
        uint32_t *w = (uint32_t *)t->v;
        #pragma GCC unroll 4
        for (int i = 0; i < total / 2; i++) {
            uint32_t x = w[i];
            w[i] = pack16(T[lo16(x)], T[hi16(x)]);
        }
    } else {
        for (int i = 0; i < total; i++)
            t->v[i] = T[t->v[i]];
    }
    t->amax_q = -1;
    dav2_arena_release(mark);
    t->scale = out_scale;
    PROF_STOP(DAV2_PROF_GELU);
    trace_tensor("gelu", t);
}

/* ------------------------------------------------------------ resampling */

/* One source row, resampled horizontally: dst[j][ch] = (a (256 - wx) +
 * b wx) >> 8 with a, b the row's pixels x0[j], x1[j]. */
static void interp_row_h(const int16_t *src, int C, int ow, const int *x0a,
                         const int *x1a, const int *wxa, int16_t *dst, int wide)
{
    for (int j = 0; j < ow; j++) {
        const int16_t *a = src + (size_t)x0a[j] * C;
        const int16_t *b = src + (size_t)x1a[j] * C;
        const int wx = wxa[j];
        int16_t *o = dst + (size_t)j * C;
        if (wide && wx != 0 && j + 1 < ow && wxa[j + 1] != 0
            && x0a[j + 1] == x0a[j] && x1a[j + 1] == x1a[j]) {
            /* two output pixels between the same source pixels: shared
             * loads, a + ((d wx) >> 8) with d = b - a (see below) */
            const uint32_t *ap = (const uint32_t *)a, *bp = (const uint32_t *)b;
            const uint32_t *const aend = ap + C / 2;
            uint32_t *o1 = (uint32_t *)o, *o2 = (uint32_t *)(o + C);
            const int32_t w1 = wx, w2 = wxa[j + 1];
            while (ap < aend) {
                uint32_t x = *ap++, y = *bp++;
                int32_t xl = lo16(x), xh = hi16(x);
                int32_t dl = lo16(y) - xl, dh = hi16(y) - xh;
                *o1++ = pack16(xl + ((dl * w1) >> 8), xh + ((dh * w1) >> 8));
                *o2++ = pack16(xl + ((dl * w2) >> 8), xh + ((dh * w2) >> 8));
            }
            j++;
        } else if (wx == 0) {                   /* (a * 256) >> 8 == a */
            dav2_copy16(o, a, (size_t)C);
        } else if (wide) {
            const uint32_t *aw = (const uint32_t *)a, *bw = (const uint32_t *)b;
            uint32_t *ow32 = (uint32_t *)o;
            const int32_t wa = 256 - wx;
            #pragma GCC unroll 4
            for (int c = 0; c < C / 2; c++) {
                uint32_t x = aw[c], y = bw[c];
                ow32[c] = pack16((lo16(x) * wa + lo16(y) * wx) >> 8,
                                 (hi16(x) * wa + hi16(y) * wx) >> 8);
            }
        } else {
            for (int c = 0; c < C; c++)
                o[c] = (int16_t)((a[c] * (256 - wx) + b[c] * wx) >> 8);
        }
    }
}

/* The interpolation as a producer (dav2_producer_t): dav2_interp_begin
 * sets up the index arrays and row buffers (in the arena, released by the
 * caller), each step makes the next output row, or two that share their
 * source rows. Run to the end it is dav2_interpolate. */
static int interp_step(dav2_producer_t *pr)
{
    dav2_interp_t *s = (dav2_interp_t *)pr;
    if (s->i >= s->oh)
        return 0;
    const uint64_t t0 = dav2_cycles();
    const dav2_tensor_t *in = s->in;
    dav2_tensor_t *out = s->out;
    const int w = s->w, oh = s->oh, ow = s->ow, C = s->C, wide = s->wide;
    const int *y0a = s->y0a, *y1a = s->y1a, *wya = s->wya;
    const int *x0a = s->x0a, *x1a = s->x1a, *wxa = s->wxa;
    int16_t **hbuf = s->hbuf;
    int *hrow = s->hrow;
    const size_t rowlen = s->rowlen;
    const int i = s->i;
    const int need[2] = { y0a[i], y1a[i] };
    int16_t *hr[2];
    for (int k = 0; k < 2; k++) {
        int slot = hrow[0] == need[k] ? 0 : hrow[1] == need[k] ? 1 : -1;
        if (slot < 0) {
            /* compute into the slot the other needed row does not use */
            slot = (k == 1 && hrow[0] == need[0]) ? 1
                 : (k == 1 && hrow[1] == need[0]) ? 0
                 : (hrow[0] == need[1 - k]) ? 1 : 0;
            interp_row_h(in->v + (size_t)need[k] * w * C, C, ow, x0a, x1a, wxa,
                         hbuf[slot], wide);
            hrow[slot] = need[k];
        }
        hr[k] = hbuf[slot];
    }
    const int wy = wya[i];
    int16_t *orow = out->v + (size_t)i * rowlen;
    if (wide && wy != 0 && i + 1 < oh && wya[i + 1] != 0
        && y0a[i + 1] == need[0] && y1a[i + 1] == need[1]) {
        /* Two output rows between the same source rows (upsampling):
         * one load and one unpacking of top and bottom for both. With
         * d = bot - top, (top (256 - wy) + bot wy) >> 8 is
         * top + ((d wy) >> 8), since 256 top is a multiple of 256. */
        const uint32_t *tp = (const uint32_t *)hr[0], *bp = (const uint32_t *)hr[1];
        const uint32_t *const tend = tp + rowlen / 2;
        uint32_t *o1 = (uint32_t *)orow, *o2 = (uint32_t *)(orow + rowlen);
        const int32_t w1 = wy, w2 = wya[i + 1];
        while (tp < tend) {
            uint32_t t = *tp++, b = *bp++;
            int32_t tl = lo16(t), th = hi16(t);
            int32_t dl = lo16(b) - tl, dh = hi16(b) - th;
            *o1++ = pack16(tl + ((dl * w1) >> 8), th + ((dh * w1) >> 8));
            *o2++ = pack16(tl + ((dl * w2) >> 8), th + ((dh * w2) >> 8));
        }
        s->i++;
    } else if (wy == 0) {                   /* (top * 256) >> 8 == top */
        dav2_copy16(orow, hr[0], rowlen);
    } else if (wide) {
        const uint32_t *tw = (const uint32_t *)hr[0], *bw = (const uint32_t *)hr[1];
        uint32_t *ow32 = (uint32_t *)orow;
        const int32_t wt = 256 - wy;
        #pragma GCC unroll 4
        for (size_t e = 0; e < rowlen / 2; e++) {
            uint32_t t = tw[e], b = bw[e];
            ow32[e] = pack16((lo16(t) * wt + lo16(b) * wy) >> 8,
                             (hi16(t) * wt + hi16(b) * wy) >> 8);
        }
    } else {
        for (size_t e = 0; e < rowlen; e++)
            orow[e] = (int16_t)((hr[0][e] * (256 - wy) + hr[1][e] * wy) >> 8);
    }
    s->i++;
    pr->done_pix = s->i * ow;
    dav2_prof_add(DAV2_PROF_INTERP, dav2_cycles() - t0);
    dav2_producer_cycles += dav2_cycles() - t0;
    return s->i < oh;
}

/* ---- the interpolation with the LERP job (CTRL.lerp)
 *
 * The CPU makes the horizontal rows, all of them into H, in the waits
 * (interp_lerp_step); an output row i is the block's LERP of H[y0] and
 * the row after it with weight wy (interp_lerp_need, run where the driver
 * may start jobs: before a tile). The same numbers: the job computes
 * t + ((b - t) wy >> 8), which is (t (256 - wy) + b wy) >> 8. */
static int interp_lerp_step(dav2_producer_t *pr)
{
    dav2_interp_t *s = (dav2_interp_t *)pr;
    /* with the HLERP job the rows are the block's (interp_lerp_need): a
     * row on the CPU is longer than most jobs it would wait for */
    if (s->hs >= s->h || s->htab)
        return 0;
    const uint64_t t0 = dav2_cycles();
    interp_row_h(s->in->v + (size_t)s->hs * s->w * s->C, s->C, s->ow, s->x0a, s->x1a,
                 s->wxa, s->H + (size_t)s->hs * s->rowlen, s->wide);
    s->hs++;
    dav2_prof_add(DAV2_PROF_INTERP, dav2_cycles() - t0);
    dav2_producer_cycles += dav2_cycles() - t0;
    return 1;
}

static void interp_lerp_need(dav2_producer_t *pr, int npix)
{
    dav2_interp_t *s = (dav2_interp_t *)pr;
    int rows = (npix + s->ow - 1) / s->ow;
    if (rows > s->oh) rows = s->oh;
    const size_t rowlen = s->rowlen;
    while (s->i < rows) {
        const int i = s->i, y0 = s->y0a[i], y1 = s->y1a[i], wy = s->wya[i];
        while (s->hs <= y1 && s->hs < s->h) {
            /* the horizontal row on the block (HLERP job), or on the CPU;
             * claimed first, so the waits' steps go on with the next rows */
            const int r = s->hs++;
            if (s->htab && dav2_accel_hlerp_async(s->in->v + (size_t)r * s->w * s->C,
                                                  (uint32_t)s->C * 2u, s->w, s->C, s->htab,
                                                  s->ow, s->H + (size_t)r * rowlen,
                                                  (uint32_t)s->C * 2u)
                && dav2_accel_finish())
                continue;
            const uint64_t t0 = dav2_cycles();
            interp_row_h(s->in->v + (size_t)r * s->w * s->C, s->C, s->ow, s->x0a, s->x1a,
                         s->wxa, s->H + (size_t)r * rowlen, s->wide);
            dav2_prof_add(DAV2_PROF_INTERP, dav2_cycles() - t0);
            dav2_producer_cycles += dav2_cycles() - t0;
        }
        const int16_t *t = s->H + (size_t)y0 * rowlen;
        const int16_t *b = t + rowlen;              /* y0 + 1 (spare row if wy = 0) */
        int16_t *o = s->out->v + (size_t)i * rowlen;
        for (size_t off = 0; off < rowlen; off += (size_t)s->chunk) {
            const int n = rowlen - off < (size_t)s->chunk ? (int)(rowlen - off) : s->chunk;
            if (dav2_accel_lerp_async(t + off, (uint32_t)rowlen * 2u, o + off, n, wy)
                && dav2_accel_finish())
                continue;
            /* declined or failed: this chunk on the CPU */
            for (int e = 0; e < n; e++)
                o[off + e] = (int16_t)((t[off + e] * (256 - wy) + b[off + e] * wy) >> 8);
        }
        s->i++;
        pr->done_pix = s->i * s->ow;
    }
}

int dav2_interp_begin(dav2_interp_t *s, const dav2_tensor_t *in, int h, int w,
                      int oh, int ow, dav2_tensor_t *out)
{
    const int C = in->c;
    memset(s, 0, sizeof *s);
    s->base.step = interp_step;
    s->base.total_pix = oh * ow;
    s->in = in; s->out = out;
    s->h = h; s->w = w; s->oh = oh; s->ow = ow; s->C = C;
    out->n = oh * ow;
    out->c = C;
    out->scale = in->scale;
    out->amax_q = -1;
    out->rst = 0;
    out->rsum = 0;
    int *y0a = s->y0a = (int *)dav2_arena_alloc((size_t)oh * sizeof(int));
    int *y1a = s->y1a = (int *)dav2_arena_alloc((size_t)oh * sizeof(int));
    int *wya = s->wya = (int *)dav2_arena_alloc((size_t)oh * sizeof(int));
    int *x0a = s->x0a = (int *)dav2_arena_alloc((size_t)ow * sizeof(int));
    int *x1a = s->x1a = (int *)dav2_arena_alloc((size_t)ow * sizeof(int));
    int *wxa = s->wxa = (int *)dav2_arena_alloc((size_t)ow * sizeof(int));
    s->rowlen = (size_t)ow * C;
    s->hbuf[0] = (int16_t *)dav2_arena_alloc(s->rowlen * sizeof(int16_t));
    s->hbuf[1] = (int16_t *)dav2_arena_alloc(s->rowlen * sizeof(int16_t));
    s->hrow[0] = s->hrow[1] = -1;
    if (!y0a || !y1a || !wya || !x0a || !x1a || !wxa || !s->hbuf[0] || !s->hbuf[1]) {
        s->i = oh;                              /* nothing to make */
        s->base.done_pix = s->base.total_pix;
        return 0;
    }
    s->wide = (C & 1) == 0 && ((((uintptr_t)in->v | (uintptr_t)out->v) & 3u) == 0);
    /* align_corners=true, matching F.interpolate. Weights in Q8. The
     * source position of output row i is i*(h-1)/(oh-1): its integer part
     * and its fraction, as an exact ratio of integers, rounded to Q8.
     * With dav2_interp_half (align_corners=false) it is
     * ((2i + 1) h - oh) / (2 oh), clamped at 0. */
    const int half = dav2_interp_half;
    for (int i = 0; i < oh; i++) {
        int i0 = 0, wq = 0;
        if (half) {
            int num = (2 * i + 1) * h - oh, den = 2 * oh;
            if (num > 0) {
                i0 = num / den;
                wq = ((num % den) * 512 + den) / (2 * den);
            }
        } else if (oh > 1) {
            int num = i * (h - 1), den = oh - 1;
            i0 = num / den;
            wq = ((num % den) * 512 + den) / (2 * den);
        }
        if (i0 > h - 1) i0 = h - 1;
        y0a[i] = i0;
        y1a[i] = (i0 + 1 < h) ? i0 + 1 : h - 1;
        /* at the last row both sources are the same row: any weight gives
         * that row, and 0 keeps the LERP job from reading row i0 + 1 */
        wya[i] = (y1a[i] == i0) ? 0 : wq;
    }
    for (int j = 0; j < ow; j++) {
        int j0 = 0, wq = 0;
        if (half) {
            int num = (2 * j + 1) * w - ow, den = 2 * ow;
            if (num > 0) {
                j0 = num / den;
                wq = ((num % den) * 512 + den) / (2 * den);
            }
        } else if (ow > 1) {
            int num = j * (w - 1), den = ow - 1;
            j0 = num / den;
            wq = ((num % den) * 512 + den) / (2 * den);
        }
        if (j0 > w - 1) j0 = w - 1;
        x0a[j] = j0;
        x1a[j] = (j0 + 1 < w) ? j0 + 1 : w - 1;
        wxa[j] = (x1a[j] == j0) ? 0 : wq;
    }

    /* Separable, horizontal first:
     *   top = (a (256 - wx) + b wx) >> 8     on source row y0
     *   bot = (c (256 - wx) + d wx) >> 8     on source row y1
     *   out = (top (256 - wy) + bot wy) >> 8
     * A source row's horizontal pass is the same for every output row that
     * reads it (about oh / h of them), so it is computed once into one of
     * two row buffers and kept while it is needed. Same arithmetic, same
     * result as computing all four terms per output element; about half
     * the work for the 2x upsamplings of the DPT head. Two channels per
     * 32-bit word where C and the buffers allow it. */

    /* With the LERP job: all horizontal rows in H (one spare row), a row
     * in chunks of at most 2048 int16, multiples of 4 */
    if (dav2_accel_lerp_ok() && s->wide && (s->rowlen & 3u) == 0) {
        const size_t mark = dav2_arena_mark();
        s->H = (int16_t *)dav2_arena_alloc((size_t)(h + 1) * s->rowlen * sizeof(int16_t));
        if (s->H) {
            const int nch = (int)((s->rowlen + 2047) / 2048);
            s->chunk = (int)(((s->rowlen + nch - 1) / nch + 3) & ~(size_t)3);
            s->base.step = interp_lerp_step;
            s->base.need = interp_lerp_need;
            /* the HLERP job's table: x0 | x1 << 16, 0, wx per output pixel */
            if (dav2_accel_hlerp_ok() && w <= 128 && ow <= 1024) {
                s->htab = (int32_t *)dav2_arena_alloc((size_t)ow * 3 * sizeof(int32_t));
                for (int j = 0; s->htab && j < ow; j++) {
                    s->htab[3 * j] = x0a[j] | (x1a[j] << 16);
                    s->htab[3 * j + 1] = 0;
                    s->htab[3 * j + 2] = wxa[j];
                }
            }
        } else {
            dav2_arena_release(mark);
        }
    }
    return 1;
}

int dav2_interp_half = 0;   /* in .data: .bss may not be cleared at boot */

void dav2_interpolate(const dav2_tensor_t *in, int h, int w,
                      int oh, int ow, dav2_tensor_t *out)
{
    const size_t mark = dav2_arena_mark();
    dav2_interp_t s;
    if (dav2_interp_begin(&s, in, h, w, oh, ow, out)) {
        if (s.base.need)
            s.base.need(&s.base, s.base.total_pix);
        else
            while (interp_step(&s.base))
                ;
    }
    dav2_arena_release(mark);
}

/* --------------------------------------------------------- convolutions */

void dav2_im2col(const dav2_tensor_t *in, int h, int w,
                 int kh, int kw, int stride, int pad, dav2_tensor_t *cols)
{
    const int C = in->c;
    const int oh = (h + 2 * pad - kh) / stride + 1;
    const int ow = (w + 2 * pad - kw) / stride + 1;
    const int K = kh * kw * C;
    int16_t *dst = cols->v;
    PROF_START();

    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            for (int ky = 0; ky < kh; ky++) {
                int iy = oy * stride + ky - pad;
                for (int kx = 0; kx < kw; kx++) {
                    int ix = ox * stride + kx - pad;
                    if (iy < 0 || iy >= h || ix < 0 || ix >= w) {
                        dav2_zero16(dst, (size_t)C);
                    } else {
                        dav2_copy16(dst, in->v + ((size_t)iy * w + ix) * C, (size_t)C);
                    }
                    dst += C;
                }
            }
        }
    }
    cols->n = oh * ow;
    cols->c = K;
    cols->scale = in->scale;
    PROF_STOP(DAV2_PROF_IM2COL);
}

dav2_tensor_t dav2_conv2d(const dav2_tensor_t *in, int h, int w,
                          const dav2_qw_t *wt, int k, int stride, int pad,
                          int *oh_out, int *ow_out)
{
    return dav2_conv2d_ex(in, h, w, wt, k, stride, pad, 0, 0, oh_out, ow_out);
}

/* dav2_conv2d followed by dav2_add(res, result) and/or dav2_relu -- see
 * dav2_qgemm_ex. */
dav2_tensor_t dav2_conv2d_ex(const dav2_tensor_t *in, int h, int w,
                             const dav2_qw_t *wt, int k, int stride, int pad,
                             const dav2_tensor_t *res, int relu,
                             int *oh_out, int *ow_out)
{
    const int oh = (h + 2 * pad - k) / stride + 1;
    const int ow = (w + 2 * pad - k) / stride + 1;

    dav2_tensor_t out = dav2_tensor_new(oh * ow, wt->m);
    dav2_conv2d_into(in, h, w, wt, k, stride, pad, res, relu, 0, &out);
    if (oh_out) *oh_out = oh;
    if (ow_out) *ow_out = ow;
    return out;
}

void dav2_conv2d_into(const dav2_tensor_t *in, int h, int w,
                      const dav2_qw_t *wt, int k, int stride, int pad,
                      const dav2_tensor_t *res, int relu, int in_relu,
                      dav2_tensor_t *out)
{
    const size_t mark = dav2_arena_mark();
    if (k == 1 && stride == 1 && pad == 0 && !in_relu) {
        /* A 1x1 convolution is a GEMM over the pixels as they are; im2col
         * would only copy the tensor. */
        qgemm_impl(in, 0, wt, res, relu, 0, out);
    } else if (in->c & 3) {
        /* The gather job needs C to be a multiple of 4 (an RGB image has
         * 3): add zero channels to the image and zero weights to match.
         * The sums, and so the result, do not change. */
        const int c = in->c, c4 = (c + 3) & ~3, kk = k * k;
        dav2_tensor_t pin = *in;
        int16_t *v = (int16_t *)dav2_arena_alloc((size_t)in->n * c4 * sizeof(int16_t));
        int8_t *wv = (int8_t *)dav2_arena_alloc((size_t)wt->m * kk * c4);
        if (!v || !wv) {
            conv_desc_t cv = { h, w, k, stride, pad, in_relu };
            qgemm_impl(in, &cv, wt, res, relu, 0, out);
        } else {
            for (int i = 0; i < in->n; i++)
                for (int j = 0; j < c4; j++)
                    v[(size_t)i * c4 + j] = j < c ? in->v[(size_t)i * c + j] : 0;
            for (int m = 0; m < wt->m; m++)
                for (int p = 0; p < kk; p++)
                    for (int j = 0; j < c4; j++)
                        wv[((size_t)m * kk + p) * c4 + j]
                            = j < c ? wt->w[(size_t)m * wt->k + p * c + j] : 0;
            pin.v = v;
            pin.c = c4;
            pin.rst = 0;
            pin.rsum = 0;
            dav2_qw_t pw = *wt;
            pw.w = wv;
            pw.k = kk * c4;
            conv_desc_t cv = { h, w, k, stride, pad, in_relu };
            qgemm_impl(&pin, &cv, &pw, res, relu, 0, out);
        }
    } else {
        /* Gathered in hardware when the accelerator can (no patch matrix is
         * ever built); otherwise im2col in software, inside qgemm_impl. */
        conv_desc_t cv = { h, w, k, stride, pad, in_relu };
        qgemm_impl(in, &cv, wt, res, relu, 0, out);
    }
    dav2_arena_release(mark);
}

void dav2_dwconv_into(const dav2_tensor_t *in, int h, int w, const dav2_qw_t *wt,
                      int k, int stride, int pad, int relu, dav2_tensor_t *out)
{
    const size_t mark = dav2_arena_mark();
    conv_desc_t cv = { h, w, k, stride, pad, 0, 1 };
    qgemm_impl(in, &cv, wt, 0, relu, 0, out);
    dav2_arena_release(mark);
}

void dav2_conv2d_range(const dav2_tensor_t *in, int c0, int nc, int h, int w,
                       const dav2_qw_t *wt, int k, int stride, int pad,
                       const dav2_tensor_t *res, int relu, int in_relu,
                       dav2_tensor_t *out)
{
    if (c0 == 0 && nc == in->c) {
        dav2_conv2d_into(in, h, w, wt, k, stride, pad, res, relu, in_relu, out);
        return;
    }
    const size_t mark = dav2_arena_mark();
    dav2_tensor_t view = *in;
    view.v = in->v + c0;
    view.c = nc;
    view.amax_q = -1;
    view.rst = 0;
    view.rsum = 0;
    if (dav2_accel_gpitch_ok() && (nc & 3) == 0 && (c0 & 1) == 0 && (in->c & 1) == 0
        && (!in_relu || dav2_accel_grelu_ok())) {
        /* the block reads the channel range out of the whole tensor (G_PITCH) */
        conv_desc_t cv = { h, w, k, stride, pad, in_relu };
        conv_view_pitch = in->c;
        dav2_accel_conv_pitch(in->c);
        qgemm_impl(&view, &cv, wt, res, relu, 0, out);
        dav2_accel_conv_pitch(0);
        conv_view_pitch = 0;
    } else {
        /* the range as a tensor of its own */
        dav2_tensor_t part = dav2_tensor_new(in->n, nc);
        if (part.v) {
            for (int r = 0; r < in->n; r++)
                memcpy(part.v + (size_t)r * nc, in->v + (size_t)r * in->c + c0,
                       (size_t)nc * sizeof(int16_t));
            part.scale = in->scale;
            dav2_conv2d_into(&part, h, w, wt, k, stride, pad, res, relu, in_relu, out);
        }
    }
    dav2_arena_release(mark);
}

dav2_tensor_t dav2_conv_transpose(const dav2_tensor_t *in, int h, int w,
                                  const dav2_qw_t *wt, int stride,
                                  int *oh_out, int *ow_out)
{
    dav2_tensor_t out = dav2_tensor_new(h * stride * w * stride, wt->m / (stride * stride));
    dav2_conv_transpose_into(in, h, w, wt, stride, &out);
    if (oh_out) *oh_out = h * stride;
    if (ow_out) *ow_out = w * stride;
    return out;
}

void dav2_conv_transpose_into(const dav2_tensor_t *in, int h, int w,
                              const dav2_qw_t *wt, int stride, dav2_tensor_t *out_t)
{
    /* wt is (stride*stride*Cout) x Cin: each input pixel expands into a
     * contiguous (ky, kx, cout) run, which is then scattered into the NHWC
     * output image. */
    const int cout = wt->m / (stride * stride);
    const int ow = w * stride;
    dav2_tensor_t out = *out_t;

    const size_t mark = dav2_arena_mark();
    dav2_tensor_t flat = dav2_tensor_new(h * w, wt->m);
    dav2_qgemm(in, wt, &flat);

    PROF_START();
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const int16_t *src = flat.v + ((size_t)y * w + x) * wt->m;
            for (int ky = 0; ky < stride; ky++) {
                int16_t *dst = out.v + ((size_t)(y * stride + ky) * ow
                                        + (size_t)x * stride) * cout;
                dav2_copy16(dst, src + (size_t)ky * stride * cout,
                            (size_t)stride * cout);
            }
        }
    }
    PROF_STOP(DAV2_PROF_INTERP);
    out.scale = flat.scale;
    out.amax_q = flat.amax_q;
    dav2_arena_release(mark);
    *out_t = out;
}
