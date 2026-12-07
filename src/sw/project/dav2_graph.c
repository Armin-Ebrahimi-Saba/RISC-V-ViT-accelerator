/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Graph interpreter. See dav2_graph.h for the file format.
 *
 * Each operation calls one kernel of dav2_ops.c (or the attention of
 * dav2_engine.c). The kernels choose between the accelerator and the CPU
 * themselves, so this file has no accelerator code.
 *
 * Producers and background work: an ADD or INTERP with the producer flag
 * makes its output in parts while the following operations run, and an
 * LN_TAP runs in the waits of later operations. A SYNC operation, or a
 * residual LINEAR for the background work, completes them. While one is
 * active, its state and scratch memory must stay, so the scratch memory is
 * released only when none is active.
 */

#include "dav2_graph.h"

#include <stdio.h>
#include <string.h>
#ifndef __riscv
#include <stdlib.h>
#endif

void dav2_attention(const dav2_tensor_t *qkv, const int16_t *cmax,
                    const int16_t *cmin, dav2_tensor_t *ctx);
int  dav2_frame_setup(void);
void dav2_frame_finish(void);
void dav2_image_tensor(dav2_tensor_t *t, int size);
void dav2_prof_report(uint64_t frame_cycles);

typedef struct {
    dav2_qw_t   qw;
    const void *raw;
} graph_ref_t;

static const dav2_graph_hdr_t    *g_hdr;
static const dav2_graph_tensor_t *g_tensors;
static const dav2_graph_op_t     *g_ops;
static graph_ref_t               *g_refs;    /* in the arena, from the load */

/* the active producer and background work; at most one of each */
static dav2_add_t     g_add;
static dav2_interp_t  g_interp;
static dav2_lnplain_t g_ln;

int dav2_graph_loaded(void)
{
    return g_hdr != 0;
}

int dav2_graph_output_count(void)
{
    if (!g_hdr)
        return 0;
    const dav2_graph_tensor_t *o = &g_tensors[g_hdr->output];
    return (int)(o->n * o->c);
}

int dav2_graph_input_size(void)
{
    return g_hdr ? (int)g_hdr->input_size : 0;
}

int dav2_graph_load(const void *addr)
{
    g_hdr = 0;
    const dav2_graph_hdr_t *h = (const dav2_graph_hdr_t *)addr;
    if (h->magic != DAV2_GRAPH_MAGIC)
        return -1;
    if (h->version != DAV2_GRAPH_VERSION) {
        printf("graph: version %lu, interpreter expects %lu\n",
               (unsigned long)h->version, (unsigned long)DAV2_GRAPH_VERSION);
        return -1;
    }
    const uint8_t *b = (const uint8_t *)addr;
    const dav2_graph_ref_t *refs = (const dav2_graph_ref_t *)(b + h->off_refs);
    const char *str = (const char *)(b + h->off_strings);

    graph_ref_t *r = (graph_ref_t *)dav2_arena_alloc(h->n_refs * sizeof(graph_ref_t));
    if (!r) {
        printf("graph: no arena space for %lu references\n", (unsigned long)h->n_refs);
        return -1;
    }
    int bad = 0;
    for (uint32_t i = 0; i < h->n_refs; i++) {
        const char *name = str + refs[i].name;
        r[i].raw = 0;
        memset(&r[i].qw, 0, sizeof(r[i].qw));
        if (refs[i].kind == DAV2_GR_QW) {
            dav2_qw(&r[i].qw, name, (int)refs[i].k);
            if (!r[i].qw.w || !r[i].qw.s) bad = 1;
        } else {
            r[i].raw = dav2_find(name, 0);
            if (!r[i].raw) bad = 1;
        }
        if (bad) {
            printf("graph: '%s' is not in the weight blob\n", name);
            return -1;
        }
    }
    g_tensors = (const dav2_graph_tensor_t *)(b + h->off_tensors);
    g_ops = (const dav2_graph_op_t *)(b + h->off_ops);
    g_refs = r;
    g_hdr = h;
    return 0;
}

#define T(i)  (&tens[(i)])
#define OPT(i) ((i) == DAV2_GRAPH_NONE ? (const dav2_tensor_t *)0 : &tens[(i)])

int dav2_graph_run(int16_t *out_q, dav2_xf_t *out_scale)
{
    if (!g_hdr)
        return -1;
    const dav2_graph_hdr_t *h = g_hdr;
    const size_t frame_mark = dav2_arena_mark();

    if (dav2_frame_setup()) {
        dav2_arena_release(frame_mark);
        return -1;
    }
    const uint64_t t_frame = dav2_cycles();
    dav2_progress("graph");

    /* the activation region and the tensors' headers */
    uint8_t *plan = (uint8_t *)dav2_arena_alloc(h->plan_bytes);
    dav2_tensor_t *tens = (dav2_tensor_t *)dav2_arena_alloc(h->n_tensors * sizeof(dav2_tensor_t));
    if (!plan || !tens) {
        printf("graph: no arena space for %lu bytes of activations\n",
               (unsigned long)h->plan_bytes);
        dav2_arena_release(frame_mark);
        return -1;
    }
    for (uint32_t i = 0; i < h->n_tensors; i++) {
        const dav2_graph_tensor_t *g = &g_tensors[i];
        dav2_tensor_t *t = &tens[i];
        if (g->flags & DAV2_GT_INPUT) {
            dav2_image_tensor(t, (int)h->input_size);
            continue;
        }
        t->v = (int16_t *)(plan + g->offset);
        t->n = (int)g->n;
        t->c = (int)g->c;
        t->scale = XF_ONE;
        t->amax_q = -1;
        t->rst = (g->flags & DAV2_GT_STATS) ? (uint32_t *)(plan + g->rst_off) : 0;
        t->rsum = (g->flags & DAV2_GT_STATS) ? (uint32_t *)(plan + g->rsum_off) : 0;
    }
    const size_t scratch_mark = dav2_arena_mark();
    int producer = 0, background = 0;
    /* cycles per operation code, printed after the frame */
    static uint64_t op_cyc[DAV2_OP_COUNT];
    static uint16_t op_cnt[DAV2_OP_COUNT];
    for (int i = 0; i < DAV2_OP_COUNT; i++) { op_cyc[i] = 0; op_cnt[i] = 0; }

    for (uint32_t k = 0; k < h->n_ops; k++) {
        const dav2_graph_op_t *op = &g_ops[k];
        const uint32_t *p = op->p;
        const dav2_qw_t *w0 = op->w0 != DAV2_GRAPH_NONE ? &g_refs[op->w0].qw : 0;
        const void *r0 = op->w0 != DAV2_GRAPH_NONE ? g_refs[op->w0].raw : 0;
        const void *r1 = op->w1 != DAV2_GRAPH_NONE ? g_refs[op->w1].raw : 0;

        if (!producer && !background)
            dav2_arena_release(scratch_mark);
        const uint64_t t_op = dav2_cycles();

        switch (op->code) {
        case DAV2_OP_CONV:
            if (p[7])                       /* a channel range: c0 | nc << 16 */
                dav2_conv2d_range(T(op->in0), (int)(p[7] & 0xffffu), (int)(p[7] >> 16),
                                  (int)p[0], (int)p[1], w0, (int)p[2], (int)p[3], (int)p[4],
                                  OPT(op->in1), (int)p[5], (int)p[6], T(op->out));
            else
                dav2_conv2d_into(T(op->in0), (int)p[0], (int)p[1], w0, (int)p[2], (int)p[3],
                                 (int)p[4], OPT(op->in1), (int)p[5], (int)p[6], T(op->out));
            break;
        case DAV2_OP_CONV_T:
            dav2_conv_transpose_into(T(op->in0), (int)p[0], (int)p[1], w0, (int)p[3],
                                     T(op->out));
            break;
        case DAV2_OP_LINEAR:
            switch (p[0]) {
            case DAV2_LIN_GELU:
                dav2_qgemm_gelu(T(op->in0), w0, T(op->out));
                break;
            case DAV2_LIN_COLEXT: {
                dav2_tensor_t *e = T(op->out2);
                dav2_qgemm_colext(T(op->in0), w0, T(op->out), e->v, e->v + T(op->out)->c);
                break;
            }
            case DAV2_LIN_RESIDUAL: {
                /* the background work may read the residual input */
                dav2_background_complete();
                background = 0;
                /* the output starts as a copy of the residual's header, as
                 * in dav2_engine.c's residual_update */
                dav2_tensor_t *o = T(op->out);
                int16_t *v = o->v;
                uint32_t *rst = o->rst, *rsum = o->rsum;
                *o = *T(op->in1);
                o->v = v;
                o->rst = rst;
                o->rsum = rsum;
                dav2_qgemm_ex(T(op->in0), w0, T(op->in1), 0, o);
                break;
            }
            case DAV2_LIN_RELU:
                dav2_qgemm_ex(T(op->in0), w0, 0, 1, T(op->out));
                break;
            default:
                dav2_qgemm(T(op->in0), w0, T(op->out));
                break;
            }
            break;
        case DAV2_OP_EMBED:
            dav2_embed_tokens(T(op->in0), (const int32_t *)r0, (const int32_t *)r1, T(op->out));
            break;
        case DAV2_OP_LAYERNORM:
            if (p[0])
                dav2_ln_eps_bits = p[0];
            dav2_layernorm(T(op->in0), (const int32_t *)r0, (const int32_t *)r1, T(op->out));
            dav2_ln_eps_bits = 0x358637bdu;
            break;
        case DAV2_OP_ATTENTION: {
            const dav2_tensor_t *e = OPT(op->in1);
            dav2_attention(T(op->in0), e ? e->v : 0, e ? e->v + T(op->in0)->c : 0,
                           T(op->out));
            break;
        }
        case DAV2_OP_LN_TAP:
            dav2_background_complete();
            g_ln.bg = 0;
            if (dav2_lnplain_begin(&g_ln, T(op->in0), T(op->out)->v, (int)p[0])) {
                g_ln.bg = 1;
                dav2_background_set(&g_ln.base);
                background = 1;
            }
            T(op->out)->scale = g_ln.out_scale;
            break;
        case DAV2_OP_ADD:
            if (p[0]) {
                dav2_add_begin(&g_add, T(op->in0), T(op->in1), T(op->out), (int)p[1]);
                dav2_producer_set(&g_add.base);
                producer = 1;
            } else {
                dav2_add(T(op->in0), T(op->in1), T(op->out));
            }
            break;
        case DAV2_OP_INTERP:
            dav2_interp_half = (int)p[5];
            if (p[4]) {
                dav2_interp_begin(&g_interp, T(op->in0), (int)p[0], (int)p[1],
                                  (int)p[2], (int)p[3], T(op->out));
                dav2_producer_set(&g_interp.base);
                producer = 1;
            } else {
                dav2_interpolate(T(op->in0), (int)p[0], (int)p[1], (int)p[2], (int)p[3],
                                 T(op->out));
            }
            dav2_interp_half = 0;
            break;
        case DAV2_OP_SYNC:
            if (p[0] & 1u) {
                dav2_producer_complete();
                dav2_producer_set(0);
                producer = 0;
            }
            if (p[0] & 2u) {
                dav2_background_complete();
                background = 0;
            }
            break;
        case DAV2_OP_POOL:
            if (p[0] == DAV2_POOL_MAX)
                dav2_maxpool(T(op->in0), (int)p[1], (int)p[2], (int)p[3], (int)p[4],
                             (int)p[5], T(op->out));
            else
                dav2_avgpool_global(T(op->in0), T(op->out));
            break;
        case DAV2_OP_UNARY:
            dav2_unary(T(op->in0), (int)p[0], T(op->out));
            break;
        case DAV2_OP_CONV_G:
            dav2_conv_grouped(T(op->in0), (int)p[0], (int)p[1], w0, (int)p[2], (int)p[3],
                              (int)p[4], (int)p[5], (int)p[6], T(op->out));
            break;
        case DAV2_OP_SLICE:
            dav2_slice(T(op->in0), (int)p[0], (int)p[1], (int)p[2], T(op->out));
            break;
        case DAV2_OP_CONCAT:
            dav2_concat(T(op->in0), T(op->in1), (int)p[0], T(op->out));
            break;
        case DAV2_OP_SOFTMAX:
            dav2_softmax_rows(T(op->in0), T(op->out));
            break;
        case DAV2_OP_CONST: {
            const dav2_graph_tensor_t *gt = &g_tensors[op->out];
            dav2_const((const int16_t *)r0, (const int32_t *)r1, (int)gt->n, (int)gt->c,
                       T(op->out));
            break;
        }
        case DAV2_OP_ATTN_MH: {
            const dav2_xf_t f = { (int32_t)p[1], (int32_t)p[2] };
            dav2_attention_mh(T(op->in0), (int)p[0], f, T(op->out));
            break;
        }
        case DAV2_OP_RESHAPE: {
            const dav2_tensor_t *a = T(op->in0);
            dav2_tensor_t *o = T(op->out);
            if (o->v != a->v)
                memcpy(o->v, a->v, (size_t)a->n * (size_t)a->c * sizeof(int16_t));
            o->scale = a->scale;
            o->amax_q = a->amax_q;
            break;
        }
        case DAV2_OP_GATHER: {
            const dav2_tensor_t *a = T(op->in0);
            dav2_tensor_t *o = T(op->out);
            const int32_t *idx = (const int32_t *)r0;
            const int total = o->n * o->c;
            for (int i = 0; i < total; i++)
                o->v[i] = a->v[idx[i]];
            o->scale = a->scale;
            o->amax_q = a->amax_q;
            break;
        }
        case DAV2_OP_BINARY:
            dav2_binary(T(op->in0), T(op->in1), (int)p[0], T(op->out));
            break;
        default:
            printf("graph: unknown operation %lu at %lu\n",
                   (unsigned long)op->code, (unsigned long)k);
            dav2_arena_release(frame_mark);
            return -1;
        }
        if (op->code < DAV2_OP_COUNT) {
            op_cyc[op->code] += dav2_cycles() - t_op;
            op_cnt[op->code]++;
        }
#ifndef __riscv
        /* host builds: DAV2_GRAPH_SUM=1 prints a checksum of every output,
         * to find the first operation where two builds part */
        if (getenv("DAV2_GRAPH_SUM") && op->out != DAV2_GRAPH_NONE) {
            const dav2_tensor_t *o = T(op->out);
            uint32_t h = 2166136261u;
            for (long i = 0; i < (long)o->n * o->c; i++)
                h = (h ^ (uint16_t)o->v[i]) * 16777619u;
            printf("op %lu code %lu: %dx%d sum %08lx scale %ld,%ld\n", (unsigned long)k,
                   (unsigned long)op->code, o->n, o->c, (unsigned long)h,
                   (long)o->scale.m, (long)o->scale.sh);
        }
#endif
        if (dav2_arena_failed) {
            printf("graph: arena exhausted at operation %lu\n", (unsigned long)k);
            dav2_arena_release(frame_mark);
            return -1;
        }
    }
    if (producer) {
        dav2_producer_complete();
        dav2_producer_set(0);
    }
    dav2_background_complete();

    const dav2_tensor_t *o = T(h->output);
    dav2_copy16(out_q, o->v, (size_t)o->n * (size_t)o->c);
    *out_scale = o->scale;

    dav2_frame_finish();
    dav2_arena_release(frame_mark);
    dav2_progress("done");
    dav2_prof_report(dav2_cycles() - t_frame);
    {
        extern uint64_t dav2_cv_prof[8];
        printf("gemm/conv: %lu calls, %lu result RAM, %lu dpar, %lu requant on the block, "
               "%lu k values through DDR3; kcycles: product and range %lu, requant %lu\n",
               (unsigned long)dav2_cv_prof[0], (unsigned long)dav2_cv_prof[1],
               (unsigned long)dav2_cv_prof[2], (unsigned long)dav2_cv_prof[3],
               (unsigned long)(dav2_cv_prof[4] / 1000u), (unsigned long)(dav2_cv_prof[5] / 1000u),
               (unsigned long)(dav2_cv_prof[6] / 1000u));
        for (int i = 0; i < 8; i++) dav2_cv_prof[i] = 0;
    }
    printf("graph operations (code: count, kcycles):");
    for (int i = 0; i < DAV2_OP_COUNT; i++)
        if (op_cnt[i])
            printf(" %d: %u, %lu;", i, (unsigned)op_cnt[i], (unsigned long)(op_cyc[i] / 1000u));
    printf("\n");
    return 0;
}
