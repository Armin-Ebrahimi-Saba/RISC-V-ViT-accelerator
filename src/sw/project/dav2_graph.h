/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Graph interpreter: runs a model described by a graph file instead of the
 * fixed sequence in dav2_engine.c.
 *
 * tools/dav2_graph.py writes the graph file. It lists the tensors, the
 * weights (by their names in the weight blob) and the operations in the
 * order they run. The interpreter calls one kernel of dav2_ops.c per
 * operation. Each kernel uses the accelerator when it can and the CPU
 * otherwise, with the same result.
 *
 * File layout, all fields 32-bit little endian:
 *
 *   header         dav2_graph_hdr_t
 *   tensors        n_tensors x dav2_graph_tensor_t
 *   refs           n_refs    x dav2_graph_ref_t
 *   ops            n_ops     x dav2_graph_op_t
 *   strings        NUL-terminated names, referenced by byte offset
 *
 * Memory: the compiler places every activation tensor at a fixed offset in
 * one region of plan_bytes. Tensors whose lifetimes do not overlap share
 * memory. A kernel's own scratch memory comes from the arena above that
 * region and is released after the operation.
 */

#ifndef DAV2_GRAPH_H
#define DAV2_GRAPH_H

#include <stdint.h>

#include "dav2.h"

#define DAV2_GRAPH_MAGIC   0x31474144u   /* 'DAG1' */
#define DAV2_GRAPH_VERSION 1u
#define DAV2_GRAPH_NONE    0xFFFFFFFFu   /* no tensor / no reference */

typedef struct {
    uint32_t magic, version;
    uint32_t n_tensors, n_refs, n_ops;
    uint32_t off_tensors, off_refs, off_ops, off_strings;
    uint32_t plan_bytes;         /* size of the activation region */
    uint32_t input, output;      /* tensor indices */
    uint32_t input_size;         /* the input image's side length */
    uint32_t total_bytes;
    uint32_t reserved[2];
} dav2_graph_hdr_t;

/* tensor flags */
#define DAV2_GT_INPUT  1u        /* the input image; no memory of its own */
#define DAV2_GT_STATS  2u        /* has row ranges (rst) and row sums (rsum) */

typedef struct {
    uint32_t n, c;               /* rows (pixels or tokens) x channels, int16 */
    uint32_t offset;             /* in the activation region */
    uint32_t flags;
    uint32_t rst_off, rsum_off;  /* in the activation region, with STATS */
    uint32_t reserved[2];
} dav2_graph_tensor_t;

/* reference kinds */
#define DAV2_GR_QW   0u          /* a quantised weight: <name>.w, .s, .b */
#define DAV2_GR_RAW  1u          /* a plain blob tensor: <name> */

typedef struct {
    uint32_t name;               /* string offset */
    uint32_t kind;
    uint32_t k;                  /* DAV2_GR_QW: the expected K, or 0 */
    uint32_t reserved;
} dav2_graph_ref_t;

/* operation codes */
enum {
    DAV2_OP_CONV = 1,     /* in0 (h x w), weight w0, k, stride, pad;
                             p[5] relu out (2: ReLU6), p[6] relu in, in1
                             residual; p[7] if not 0: only channels c0 ..
                             c0 + nc - 1 of in0, p[7] = c0 | nc << 16 */
    DAV2_OP_CONV_T,       /* transposed convolution, k = stride */
    DAV2_OP_LINEAR,       /* out = in0 W0^T, by p[0]: */
    DAV2_OP_EMBED,        /* tokens = [cls; patches] + pos: w0 cls, w1 pos */
    DAV2_OP_LAYERNORM,    /* w0 gamma (Q15), w1 beta (Q16); p[0] eps as
                             float32 bits, or 0 for 1e-6 */
    DAV2_OP_ATTENTION,    /* in0 qkv, in1 column extremes or NONE */
    DAV2_OP_LN_TAP,       /* LayerNorm without gamma and beta, skipping p[0]
                             leading rows, as background work */
    DAV2_OP_ADD,          /* out = in0 + in1; p[0] 1: as a producer for the
                             next operations, p[1] rows per step */
    DAV2_OP_INTERP,       /* bilinear in0 (h x w) -> out (oh x ow);
                             p[4] 1: as a producer;
                             p[5] 1: align_corners=false */
    DAV2_OP_SYNC,         /* p[0] bit 0: complete the producer,
                             bit 1: complete the background work */
    DAV2_OP_POOL,         /* p[0] DAV2_POOL_*; MAX: in0 (p[1] h x p[2] w),
                             k p[3], stride p[4], pad p[5] */
    DAV2_OP_UNARY,        /* out = f(in0), p[0] DAV2_UN_* (dav2.h) */
    DAV2_OP_CONV_G,       /* grouped convolution: in0 (p[0] h x p[1] w), w0,
                             k p[2], stride p[3], pad p[4], groups p[5],
                             p[6] 1: ReLU on the output */
    DAV2_OP_SLICE,        /* axis p[0] (0 rows, 1 channels), start p[1], len p[2] */
    DAV2_OP_CONCAT,       /* out = [in0, in1] along axis p[0] */
    DAV2_OP_SOFTMAX,      /* softmax of each row of in0 */
    DAV2_OP_CONST,        /* out = the constant w0 (int16 values), w1 (m, sh) */
    DAV2_OP_ATTN_MH,      /* multi-head attention on in0 (N x 3C): heads p[0],
                             score factor (p[1], p[2]) as (m, sh) */
    DAV2_OP_RESHAPE,      /* the same values as out's rows x channels */
    DAV2_OP_GATHER,       /* out[i] = in0[w0[i]], w0 int32 indices */
    DAV2_OP_BINARY,       /* out = in0 op in1, p[0] DAV2_BIN_* (dav2.h); in1
                             of in0's size, one row or one column */
    DAV2_OP_COUNT
};

/* DAV2_OP_LINEAR modes */
enum {
    DAV2_LIN_PLAIN = 0,
    DAV2_LIN_GELU,        /* GELU applied to the output */
    DAV2_LIN_COLEXT,      /* also each column's max and min into out2 */
    DAV2_LIN_RESIDUAL,    /* out = in1 + in0 W0^T, with row statistics */
    DAV2_LIN_RELU         /* ReLU applied to the output */
};

/* DAV2_OP_POOL kinds */
enum {
    DAV2_POOL_MAX = 0,
    DAV2_POOL_AVG_GLOBAL  /* one output row, the mean over all rows */
};

typedef struct {
    uint32_t code;
    uint32_t in0, in1, out, out2;   /* tensor indices or NONE */
    uint32_t w0, w1;                /* reference indices or NONE */
    uint32_t p[8];                  /* see the codes; CONV: h, w, k, stride, pad */
    uint32_t reserved;
} dav2_graph_op_t;

/* Checks the graph at addr and resolves its weight names in the blob.
 * Returns 0 if it can run. Call it again after a new graph is loaded. */
int dav2_graph_load(const void *addr);

/* 1 if dav2_graph_load accepted a graph. */
int dav2_graph_loaded(void);

/* The loaded graph's output: number of int16 values (rows x channels),
 * and the input image's side length. 0 without a graph. */
int dav2_graph_output_count(void);
int dav2_graph_input_size(void);

/* Runs one frame on the image set by dav2_set_image. The output tensor's
 * int16 values (dav2_graph_output_count of them, row by row) and its scale
 * are returned like dav2_infer's. */
int dav2_graph_run(int16_t *out_q, dav2_xf_t *out_scale);

#endif
