/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Kernels for general models, used by the graph interpreter (dav2_graph.c)
 * when a model needs more than Depth-Anything V2 does: elementwise
 * activations, grouped and depthwise convolution, slices, concatenation,
 * softmax, constant tensors and a general multi-head attention.
 *
 * They run on the CPU. Like the rest of the engine they use only integer
 * arithmetic, with every real factor as an (m, sh) pair (dav2_xf.h), so
 * every build (host, emulator, board) gives the same bits. Each output's
 * scale is chosen from its data or from a bound, as in dav2_ops.c.
 */

#include "dav2.h"
#include "dav2_accel.h"

#include <string.h>

/* ------------------------------------------------------------- helpers */

static inline int16_t sat14(int64_t v)
{
    if (v >  DAV2_ACT_QMAX) return (int16_t) DAV2_ACT_QMAX;
    if (v < -DAV2_ACT_QMAX) return (int16_t)-DAV2_ACT_QMAX;
    return (int16_t)v;
}

/* round(v * mult / 2^sh), ties away from zero; sh in 0..62 */
static inline int64_t mul_round(int64_t v, int32_t mult, int sh)
{
    int64_t p = v * (int64_t)mult;
    if (sh <= 0)
        return p;
    int64_t a = p < 0 ? -p : p;
    a = (a + ((int64_t)1 << (sh - 1))) >> sh;
    return p < 0 ? -a : a;
}

static int32_t amax_of(const dav2_tensor_t *t)
{
    if (t->amax_q >= 0)
        return t->amax_q;
    const int total = t->n * t->c;
    int32_t m = 0;
    for (int i = 0; i < total; i++) {
        const int32_t v = t->v[i] < 0 ? -t->v[i] : t->v[i];
        if (v > m) m = v;
    }
    return m;
}

/* 2^(-i/64) in Q30, i = 0..64 */
static const int32_t exp2_q30[65] = {
    1073741824, 1062175491, 1050733751, 1039415261, 1028218693, 1017142735,
    1006186087, 995347464, 984625594, 974019220, 963527098, 953147997,
    942880699, 932724001, 922676710, 912737649, 902905651, 893179563,
    883558244, 874040567, 864625413, 855311680, 846098274, 836984114,
    827968132, 819049271, 810226483, 801498734, 792865000, 784324269,
    775875538, 767517817, 759250125, 751071493, 742980960, 734977579,
    727060411, 719228525, 711481005, 703816941, 696235434, 688735596,
    681316545, 673977412, 666717336, 659535466, 652430958, 645402981,
    638450708, 631573326, 624770026, 618040012, 611382493, 604796689,
    598281827, 591837143, 585461881, 579155293, 572916640, 566745190,
    560640218, 554601009, 548626854, 542717053, 536870912
};

/* 2^-t in Q30 for t >= 0 in Q16: the table above, linear between its
 * points (error below 2e-5 relative), shifted by t's integer part. */
static int32_t exp2neg_q30(int64_t t_q16)
{
    if (t_q16 <= 0)
        return 1 << 30;
    if (t_q16 >= ((int64_t)31 << 16))
        return 0;
    const int32_t ip = (int32_t)(t_q16 >> 16);
    const int32_t f = (int32_t)(t_q16 & 0xffff);
    const int32_t i = f >> 10, fr = f & 1023;
    const int32_t lo = exp2_q30[i], hi = exp2_q30[i + 1];
    const int32_t v = lo + (int32_t)(((int64_t)(hi - lo) * fr) >> 10);
    return v >> ip;
}

static const dav2_xf_t LOG2E = { 1549082005, 30 };      /* log2(e) */

/* e^-|x| scaled as a probability: 2^(-|x| log2 e) in Q30 */
static int32_t expneg_abs_q30(dav2_xf_t x)
{
    const int64_t t = xf_round(xf_mul(xf_abs(x), LOG2E), 16);
    return exp2neg_q30(t);
}

/* ------------------------------------------------- elementwise functions */

static dav2_xf_t sigmoid_xf(dav2_xf_t x)
{
    /* sigma(|x|) = 1 / (1 + e^-|x|); sigma(-x) = 1 - sigma(x) */
    const int64_t e = expneg_abs_q30(x);
    const int64_t s = ((((int64_t)1 << 60) + (((int64_t)1 << 30) + e) / 2)
                       / (((int64_t)1 << 30) + e));           /* Q30 */
    return xf_norm(x.m >= 0 ? s : ((int64_t)1 << 30) - s, 30);
}

static dav2_xf_t unary_xf(int fn, dav2_xf_t x)
{
    static const dav2_xf_t SIXTH = { 1431655765, 33 };   /* 1/6 */
    static const dav2_xf_t HALF = { 1 << 30, 31 };
    switch (fn) {
    case DAV2_UN_SIGMOID:
        return sigmoid_xf(x);
    case DAV2_UN_SILU:
        return xf_mul(x, sigmoid_xf(x));
    case DAV2_UN_TANH: {
        /* tanh(x) = 2 sigma(2x) - 1 */
        dav2_xf_t x2 = x;
        if (x2.m) x2.sh -= 1;
        dav2_xf_t s = sigmoid_xf(x2);
        if (s.m) s.sh -= 1;
        return xf_add(s, xf_neg(XF_ONE));
    }
    case DAV2_UN_HSIGMOID:
    case DAV2_UN_HSWISH: {
        dav2_xf_t y = xf_add(xf_mul(x, SIXTH), HALF);      /* x/6 + 1/2 */
        if (y.m <= 0) y = XF_ZERO;
        else if (xf_cmp_abs(y, XF_ONE) > 0) y = XF_ONE;
        return fn == DAV2_UN_HSIGMOID ? y : xf_mul(x, y);
    }
    default:
        return XF_ZERO;
    }
}

/* out = f(in) through a table: 257 exact points of f at the input values
 * -8192 + 64 i, the output scale from their largest magnitude, and every
 * input value linear between its two points (as dav2_gelu does). */
static void unary_table(const dav2_tensor_t *in, int fn, dav2_tensor_t *out)
{
    dav2_xf_t g[257];
    dav2_xf_t amax = XF_ZERO;
    for (int i = 0; i < 257; i++) {
        g[i] = unary_xf(fn, xf_mul(xf_from_int(i * 64 - 8192), in->scale));
        if (xf_cmp_abs(g[i], amax) > 0) amax = xf_abs(g[i]);
    }
    const dav2_xf_t os = amax.m ? xf_div(amax, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    const dav2_xf_t inv = xf_recip(os);
    int16_t lut[257];
    for (int i = 0; i < 257; i++)
        lut[i] = sat14(xf_round(xf_mul(g[i], inv), 0));

    const int total = in->n * in->c;
    int32_t omax = 0;
    for (int k = 0; k < total; k++) {
        const int32_t u = in->v[k] + 8192;          /* 1 .. 16383 */
        const int32_t i = u >> 6, f = u & 63;
        const int32_t r = lut[i] + (((lut[i + 1] - lut[i]) * f) >> 6);
        out->v[k] = (int16_t)r;
        const int32_t a = r < 0 ? -r : r;
        if (a > omax) omax = a;
    }
    out->n = in->n;
    out->c = in->c;
    out->scale = os;
    out->amax_q = omax;
}

void dav2_unary(const dav2_tensor_t *in, int fn, dav2_tensor_t *out)
{
    const int total = in->n * in->c;
    switch (fn) {
    case DAV2_UN_RELU:
        dav2_copy_relu(out, in);
        return;
    case DAV2_UN_RELU6: {
        /* exact: min(max(v, 0), round(6 / scale)) */
        const int64_t q6 = xf_round(xf_div(xf_from_int(6), in->scale), 0);
        const int32_t top = q6 > DAV2_ACT_QMAX ? DAV2_ACT_QMAX : (int32_t)q6;
        int32_t omax = 0;
        for (int k = 0; k < total; k++) {
            int32_t v = in->v[k];
            if (v < 0) v = 0;
            if (v > top) v = top;
            out->v[k] = (int16_t)v;
            if (v > omax) omax = v;
        }
        out->n = in->n;
        out->c = in->c;
        out->scale = in->scale;
        out->amax_q = omax;
        return;
    }
    case DAV2_UN_GELU:
        if (out->v != in->v)
            memcpy(out->v, in->v, (size_t)total * sizeof(int16_t));
        out->n = in->n;
        out->c = in->c;
        out->scale = in->scale;
        out->amax_q = -1;
        dav2_gelu(out);
        return;
    default:
        unary_table(in, fn, out);
        return;
    }
}

/* -------------------------------------------- grouped convolution (CPU) */


/* out[p][o] = b[o] + s[o] * sum over (ky, kx, ci) of w[o][(ky k + kx) cin_g + ci]
 * * in[pixel][g cin_g + ci], g = o / cout_g, with zero padding. The int32
 * sums go to the arena first; the output scale is the bound
 * max over o of (largest |sum| * in_scale * s[o] + |b[o]|) / 8191. relu:
 * 1 max(out, 0) after the saturation, 2 also min(out, round(6 / scale))
 * (ReLU6); the scale is unchanged.
 *
 * A depthwise convolution (groups = channels) runs on the block: the MAC
 * job (CTRL.dw) gives acc[o][p] and each tile's per-channel {max, min},
 * and the requantisation job writes out[p][o] with the same arithmetic as
 * the loop below. Each step falls back to the CPU when it declines. */
void dav2_conv_grouped(const dav2_tensor_t *in, int h, int w, const dav2_qw_t *wt,
                       int k, int stride, int pad, int groups, int relu,
                       dav2_tensor_t *out)
{
    const int cin = in->c, cout = wt->m;
    if (groups == cin && cin == cout && wt->k == k * k) {
        /* depthwise: the GEMM path (on the block when it can) */
        dav2_dwconv_into(in, h, w, wt, k, stride, pad, relu, out);
        return;
    }
    const int oh = (h + 2 * pad - k) / stride + 1;
    const int ow = (w + 2 * pad - k) / stride + 1;
    const int cin_g = cin / groups, cout_g = cout / groups;
    const int np = oh * ow;
    const size_t mark = dav2_arena_mark();
    int32_t *acc = (int32_t *)dav2_arena_alloc((size_t)np * cout * sizeof(int32_t));
    int32_t *amx = (int32_t *)dav2_arena_alloc((size_t)cout * sizeof(int32_t));
    if (!acc || !amx) { dav2_arena_release(mark); return; }
    memset(amx, 0, (size_t)cout * sizeof(int32_t));

    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            int32_t *a = acc + ((size_t)oy * ow + ox) * cout;
            for (int o = 0; o < cout; o++) {
                const int g = o / cout_g;
                const int8_t *wr = wt->w + (size_t)o * wt->k;
                int32_t s = 0;
                for (int ky = 0; ky < k; ky++) {
                    const int y = oy * stride - pad + ky;
                    if (y < 0 || y >= h) continue;
                    for (int kx = 0; kx < k; kx++) {
                        const int x = ox * stride - pad + kx;
                        if (x < 0 || x >= w) continue;
                        const int16_t *ip = in->v + ((size_t)y * w + x) * cin + g * cin_g;
                        const int8_t *wp = wr + (ky * k + kx) * cin_g;
                        for (int ci = 0; ci < cin_g; ci++)
                            s += (int32_t)ip[ci] * wp[ci];
                    }
                }
                a[o] = s;
                const int32_t m = s < 0 ? -s : s;
                if (m > amx[o]) amx[o] = m;
            }
        }
    }

    /* the output scale from the per-channel bound */
    dav2_xf_t bound = XF_ZERO;
    for (int o = 0; o < cout; o++) {
        dav2_xf_t v = xf_mul(xf_from_int(amx[o]), xf_mul(in->scale, wt->s[o]));
        if (wt->b) v = xf_add(v, xf_abs(wt->b[o]));
        if (xf_cmp_abs(v, bound) > 0) bound = v;
    }
    const dav2_xf_t os = bound.m ? xf_div(bound, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    const dav2_xf_t inv = xf_recip(os);
    /* relu == 2 (ReLU6): the largest value, round(6 / scale), as DAV2_UN_RELU6 */
    const int64_t q6 = xf_round(xf_div(xf_from_int(6), os), 0);
    const int32_t top6 = q6 > DAV2_ACT_QMAX ? DAV2_ACT_QMAX : (int32_t)q6;
    int32_t omax = 0;
    for (int o = 0; o < cout; o++) {
        int32_t mult;
        int sh;
        xf_to_mult(xf_mul(xf_mul(in->scale, wt->s[o]), inv), &mult, &sh);
        const int64_t bq = wt->b ? xf_round(xf_mul(wt->b[o], inv), 0) : 0;
        for (int p = 0; p < np; p++) {
            int16_t q = sat14(mul_round(acc[(size_t)p * cout + o], mult, sh) + bq);
            if (relu && q < 0) q = 0;
            if (relu == 2 && q > top6) q = (int16_t)top6;
            out->v[(size_t)p * cout + o] = q;
            const int32_t a = q < 0 ? -q : q;
            if (a > omax) omax = a;
        }
    }
    out->n = np;
    out->c = cout;
    out->scale = os;
    out->amax_q = omax;
    dav2_arena_release(mark);
}

/* ------------------------------------------------- slices, concatenation */

void dav2_slice(const dav2_tensor_t *in, int axis, int start, int len, dav2_tensor_t *out)
{
    if (axis == 0) {
        memcpy(out->v, in->v + (size_t)start * in->c, (size_t)len * in->c * sizeof(int16_t));
        out->n = len;
        out->c = in->c;
    } else {
        for (int r = 0; r < in->n; r++)
            memcpy(out->v + (size_t)r * len, in->v + (size_t)r * in->c + start,
                   (size_t)len * sizeof(int16_t));
        out->n = in->n;
        out->c = len;
    }
    out->scale = in->scale;
    out->amax_q = -1;
}

/* round(v * mult / 2^sh) with ties rounded up: the block's rounding (VADD) */
static inline int16_t rescale_up(int32_t v, int32_t mult, int sh)
{
    int64_t p = (int64_t)v * mult;
    if (sh > 0) p += (int64_t)1 << (sh - 1);
    return sat14(p >> sh);
}

/* dst[i] = rescale_up(src[i]) for len values; *omax raised to the largest
 * |dst|. Whole chunks go to the block's VADD job (b = a, its factor 0). */
static void rescale_run(const int16_t *src, int16_t *dst, int len, int32_t mult, int sh,
                        int32_t *omax)
{
    int done = 0;
    if (dav2_accel_vadd_ok() && !((((uintptr_t)src) | ((uintptr_t)dst)) & 3u)) {
        while (len - done >= 4) {
            int nc = len - done > 2048 ? 2048 : (len - done) & ~3;
            if (!dav2_accel_vadd_async(src + done, src + done, dst + done, nc, mult, sh, 0, 0,
                                       omax))
                break;
            done += nc;
        }
        if (!dav2_accel_finish())
            done = 0;                       /* the job failed: all on the CPU */
    }
    for (int i = done; i < len; i++) {
        dst[i] = rescale_up(src[i], mult, sh);
        const int32_t v = dst[i] < 0 ? -dst[i] : dst[i];
        if (v > *omax) *omax = v;
    }
}

/* out = [a, b] along rows (axis 0) or channels (axis 1), both rescaled to
 * the scale of the larger range: max(amax_a s_a, amax_b s_b) / 8191. A row
 * concat rescales each part as one run, on the block when it can. */
void dav2_concat(const dav2_tensor_t *a, const dav2_tensor_t *b, int axis, dav2_tensor_t *out)
{
    const dav2_xf_t ra = xf_mul(xf_from_int(amax_of(a)), a->scale);
    const dav2_xf_t rb = xf_mul(xf_from_int(amax_of(b)), b->scale);
    const dav2_xf_t r = xf_cmp_abs(ra, rb) >= 0 ? ra : rb;
    const dav2_xf_t os = r.m ? xf_div(r, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    const dav2_xf_t inv = xf_recip(os);
    int32_t ma, mb;
    int sa, sb;
    xf_to_mult(xf_mul(a->scale, inv), &ma, &sa);
    xf_to_mult(xf_mul(b->scale, inv), &mb, &sb);
    const int ca = a->c, cb = b->c;
    const int n = axis == 0 ? a->n + b->n : a->n;
    const int c = axis == 0 ? ca : ca + cb;
    int32_t omax = 0;
    if (axis == 0) {
        const int la = a->n * ca;
        rescale_run(a->v, out->v, la, ma, sa, &omax);
        rescale_run(b->v, out->v + la, b->n * cb, mb, sb, &omax);
    } else {
        for (int r0 = 0; r0 < n; r0++) {
            int16_t *o = out->v + (size_t)r0 * c;
            for (int i = 0; i < ca; i++)
                o[i] = rescale_up(a->v[(size_t)r0 * ca + i], ma, sa);
            for (int i = 0; i < cb; i++)
                o[ca + i] = rescale_up(b->v[(size_t)r0 * cb + i], mb, sb);
            for (int i = 0; i < c; i++) {
                const int32_t v = o[i] < 0 ? -o[i] : o[i];
                if (v > omax) omax = v;
            }
        }
    }
    out->n = n;
    out->c = c;
    out->scale = os;
    out->amax_q = omax;
}

/* --------------------------------------------------------------- softmax */

/* Each row: p_i = 2^(-(max - x_i) s log2 e) / sum, output q = round(p 8191),
 * scale 1/8191. */
void dav2_softmax_rows(const dav2_tensor_t *in, dav2_tensor_t *out)
{
    const int n = in->n, c = in->c;
    const dav2_xf_t kf = xf_mul(in->scale, LOG2E);
    const size_t mark = dav2_arena_mark();
    int32_t *p = (int32_t *)dav2_arena_alloc((size_t)c * sizeof(int32_t));
    if (!p) return;
    int32_t omax = 0;
    for (int r = 0; r < n; r++) {
        const int16_t *x = in->v + (size_t)r * c;
        int32_t xm = -32768;
        for (int i = 0; i < c; i++) if (x[i] > xm) xm = x[i];
        int64_t sum = 0;
        for (int i = 0; i < c; i++) {
            p[i] = exp2neg_q30(xf_round(xf_mul(xf_from_int(xm - x[i]), kf), 16));
            sum += p[i];
        }
        int16_t *o = out->v + (size_t)r * c;
        for (int i = 0; i < c; i++) {
            const int64_t q = ((int64_t)p[i] * DAV2_ACT_QMAX + sum / 2) / sum;
            o[i] = (int16_t)q;
            if (q > omax) omax = (int32_t)q;
        }
    }
    out->n = n;
    out->c = c;
    out->scale = xf_recip(xf_from_int(DAV2_ACT_QMAX));
    out->amax_q = omax;
    dav2_arena_release(mark);
}

/* ------------------------------------------------------ constant tensors */

void dav2_const(const int16_t *q, const int32_t *scale, int n, int c, dav2_tensor_t *out)
{
    memcpy(out->v, q, (size_t)n * c * sizeof(int16_t));
    out->n = n;
    out->c = c;
    out->scale.m = scale[0];
    out->scale.sh = scale[1];
    out->amax_q = -1;
}

/* --------------------------------------------- multi-head attention (CPU) */

/* qkv: N x 3C with columns [q | k | v], each H heads of D = C / H
 * channels. Per head: S = q k^T scale, P = softmax(S) by rows in Q15
 * (exponent as in dav2_softmax_rows), out = P v, which stays within v's
 * range, so the output keeps v's scale (the tensor's). */
void dav2_attention_mh(const dav2_tensor_t *qkv, int heads, dav2_xf_t att_scale,
                       dav2_tensor_t *out)
{
    const int N = qkv->n, C = qkv->c / 3, D = C / heads, C3 = qkv->c;
    const dav2_xf_t kf = xf_mul(xf_mul(xf_mul(qkv->scale, qkv->scale), att_scale), LOG2E);
    const size_t mark = dav2_arena_mark();
    int64_t *s = (int64_t *)dav2_arena_alloc((size_t)N * sizeof(int64_t));
    int32_t *p = (int32_t *)dav2_arena_alloc((size_t)N * sizeof(int32_t));
    if (!s || !p) { dav2_arena_release(mark); return; }
    int32_t omax = 0;
    for (int hd = 0; hd < heads; hd++) {
        for (int i = 0; i < N; i++) {
            const int16_t *q = qkv->v + (size_t)i * C3 + hd * D;
            int64_t sm = INT64_MIN;
            for (int j = 0; j < N; j++) {
                const int16_t *kk = qkv->v + (size_t)j * C3 + C + hd * D;
                int64_t a = 0;
                for (int d = 0; d < D; d++) a += (int32_t)q[d] * kk[d];
                s[j] = a;
                if (a > sm) sm = a;
            }
            int64_t sum = 0;
            for (int j = 0; j < N; j++) {
                p[j] = exp2neg_q30(xf_round(xf_mul(xf_from_int(sm - s[j]), kf), 16));
                sum += p[j];
            }
            /* normalise to Q15 */
            for (int j = 0; j < N; j++)
                p[j] = (int32_t)((((int64_t)p[j] << 15) + sum / 2) / sum);
            int16_t *o = out->v + (size_t)i * C + hd * D;
            for (int d = 0; d < D; d++) {
                int64_t a = 0;
                for (int j = 0; j < N; j++)
                    a += (int64_t)p[j] * qkv->v[(size_t)j * C3 + 2 * C + hd * D + d];
                const int64_t r = a >= 0 ? (a + 16384) >> 15 : -((-a + 16384) >> 15);
                o[d] = sat14(r);
                const int32_t m = o[d] < 0 ? -o[d] : o[d];
                if (m > omax) omax = m;
            }
        }
    }
    out->n = N;
    out->c = C;
    out->scale = qkv->scale;
    out->amax_q = omax;
    dav2_arena_release(mark);
}

/* ------------------------------------------------- elementwise a op b */

/* out = a + b, a - b or a * b. b is a's shape (n x c), one row (1 x c,
 * the same for every row) or one column (n x 1, the same for every
 * channel). add and sub: out scale (amax_a s_a + amax_b s_b) / 8191 and
 * q = round((qa Ma +- qb Mb) / 2^30) with Ma, Mb the two rescale factors in
 * Q30 (both at most 1). mul: out scale amax_a s_a amax_b s_b / 8191 and
 * q = round(qa qb f). */
void dav2_binary(const dav2_tensor_t *a, const dav2_tensor_t *b, int op, dav2_tensor_t *out)
{
    const int n = a->n, c = a->c;
    const int bmode = (b->n == n && b->c == c) ? 0 : (b->n == 1 && b->c == c) ? 1 : 2;
    const dav2_xf_t ra = xf_mul(xf_from_int(amax_of(a)), a->scale);
    const dav2_xf_t rb = xf_mul(xf_from_int(amax_of(b)), b->scale);
    dav2_xf_t bound = op == DAV2_BIN_MUL ? xf_mul(ra, rb) : xf_add(ra, rb);
    const dav2_xf_t os = bound.m ? xf_div(bound, xf_from_int(DAV2_ACT_QMAX)) : XF_ONE;
    const dav2_xf_t inv = xf_recip(os);
    int64_t Ma = 0, Mb = 0;
    int32_t mm = 0;
    int msh = 0;
    if (op == DAV2_BIN_MUL) {
        xf_to_mult(xf_mul(xf_mul(a->scale, b->scale), inv), &mm, &msh);
    } else {
        Ma = xf_round(xf_mul(a->scale, inv), 30);
        Mb = xf_round(xf_mul(b->scale, inv), 30);
        if (op == DAV2_BIN_SUB) Mb = -Mb;
    }
    int32_t omax = 0;
    for (int r = 0; r < n; r++) {
        const int16_t *ar = a->v + (size_t)r * c;
        int16_t *o = out->v + (size_t)r * c;
        for (int i = 0; i < c; i++) {
            const int32_t qb = bmode == 0 ? b->v[(size_t)r * c + i]
                             : bmode == 1 ? b->v[i] : b->v[r];
            int64_t q;
            if (op == DAV2_BIN_MUL) {
                q = mul_round((int64_t)ar[i] * qb, mm, msh);
            } else {
                const int64_t s = (int64_t)ar[i] * Ma + (int64_t)qb * Mb;
                const int64_t m = s < 0 ? -s : s;
                q = (m + ((int64_t)1 << 29)) >> 30;
                if (s < 0) q = -q;
            }
            o[i] = sat14(q);
            const int32_t v = o[i] < 0 ? -o[i] : o[i];
            if (v > omax) omax = v;
        }
    }
    out->n = n;
    out->c = c;
    out->scale = os;
    out->amax_q = omax;
}
