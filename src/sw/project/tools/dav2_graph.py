# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2026 RVLab Student Project
"""Compile a model into a graph file for the board's graph interpreter.

The interpreter (src/sw/project/dav2_graph.c) runs a list of operations.
Each operation calls one kernel, which uses the accelerator when it can and
the CPU otherwise. This script writes that list. The file format is
described in src/sw/project/dav2_graph.h.

Three parts:

  Graph       the builder: tensors, weight references and operations.
  plan()      places every activation tensor in one memory region. Tensors
              whose lifetimes do not overlap share memory.
  dav2()      the front end for Depth-Anything V2 Small. It builds the same
              sequence of kernel calls as dav2_infer in dav2_engine.c, so
              the result is bit-identical.

The weight blob gives every weight's dimensions. The builder checks each
weight's K against the shape of its input, and every name against the blob.

Usage:
    python3 dav2_graph.py build/dav2/dav2_weights.bin build/dav2/dav2_graph.bin
"""
import argparse
import struct
import sys

MAGIC = 0x31474144          # 'DAG1'
VERSION = 1
NONE = 0xFFFFFFFF
ALIGN = 64

# tensor flags
GT_INPUT, GT_STATS = 1, 2
# reference kinds
GR_QW, GR_RAW = 0, 1
# operation codes, as in dav2_graph.h
(OP_CONV, OP_CONV_T, OP_LINEAR, OP_EMBED, OP_LAYERNORM, OP_ATTENTION,
 OP_LN_TAP, OP_ADD, OP_INTERP, OP_SYNC, OP_POOL, OP_UNARY, OP_CONV_G, OP_SLICE,
 OP_CONCAT, OP_SOFTMAX, OP_CONST, OP_ATTN_MH, OP_RESHAPE, OP_GATHER, OP_BINARY) = range(1, 22)
OP_NAMES = {OP_CONV: "conv", OP_CONV_T: "conv_t", OP_LINEAR: "linear",
            OP_EMBED: "embed", OP_LAYERNORM: "layernorm", OP_ATTENTION: "attention",
            OP_LN_TAP: "ln_tap", OP_ADD: "add", OP_INTERP: "interp", OP_SYNC: "sync",
            OP_POOL: "pool", OP_UNARY: "unary", OP_CONV_G: "conv_g", OP_SLICE: "slice",
            OP_CONCAT: "concat", OP_SOFTMAX: "softmax", OP_CONST: "const",
            OP_ATTN_MH: "attn_mh", OP_RESHAPE: "reshape", OP_GATHER: "gather",
            OP_BINARY: "binary"}
BIN_ADD, BIN_SUB, BIN_MUL = range(3)
# DAV2_UN_* in dav2.h
(UN_RELU, UN_RELU6, UN_SIGMOID, UN_SILU, UN_TANH, UN_HSIGMOID, UN_HSWISH,
 UN_GELU) = range(8)
LIN_PLAIN, LIN_GELU, LIN_COLEXT, LIN_RESIDUAL, LIN_RELU = range(5)
POOL_MAX, POOL_AVG_GLOBAL = range(2)

HDR_FMT = "<16I"
TENSOR_FMT = "<8I"
REF_FMT = "<4I"
OP_FMT = "<16I"


def read_blob_dims(path):
    """name -> dims of every tensor in a DAV2 weight blob (directory only)."""
    with open(path, "rb") as f:
        raw = f.read()
    magic, _ver, n, dir_off = struct.unpack_from("<4I", raw, 0)
    if magic != 0x32564144:
        raise SystemExit(f"{path}: not a DAV2 blob")
    dims = {}
    for i in range(n):
        o = dir_off + i * 72
        name = raw[o:o + 40].split(b"\0")[0].decode()
        d = struct.unpack_from("<4I", raw, o + 40 + 12)
        dims[name] = [x for x in d if x]
    return dims


class Tensor:
    def __init__(self, idx, n, c, flags=0, name=""):
        self.idx, self.n, self.c, self.flags, self.name = idx, n, c, flags, name
        self.offset = self.rst_off = self.rsum_off = 0

    def nbytes(self):
        """bytes of the data and, with STATS, the row statistics"""
        b = _align(self.n * self.c * 2)
        if self.flags & GT_STATS:
            b += _align(self.n * 4) + _align(self.n * 12)
        return b


def _align(x):
    return (x + ALIGN - 1) // ALIGN * ALIGN


class Graph:
    def __init__(self, blob_dims):
        self.dims = blob_dims
        self.tensors = []
        self.refs = []                   # (name, kind, k)
        self.ref_idx = {}
        self.ops = []                    # dicts
        self.input = self.output = None
        self.input_size = 0

    # -- tensors and references ------------------------------------------
    def tensor(self, n, c, flags=0, name=""):
        t = Tensor(len(self.tensors), n, c, flags, name)
        self.tensors.append(t)
        return t

    def image(self, size):
        self.input = self.tensor(size * size, 3, GT_INPUT, "image")
        self.input_size = size
        return self.input

    def qw(self, name, k):
        """A quantised weight. Returns (index, M). Checks K against the blob."""
        if name + ".w" not in self.dims:
            raise SystemExit(f"weight '{name}' is not in the blob")
        m, kb = self.dims[name + ".w"][:2]
        if kb != k:
            raise SystemExit(f"weight '{name}': K is {kb} in the blob, the input gives {k}")
        return self._ref(name, GR_QW, k), m

    def raw(self, name):
        if name not in self.dims:
            raise SystemExit(f"tensor '{name}' is not in the blob")
        return self._ref(name, GR_RAW, 0)

    def _ref(self, name, kind, k):
        key = (name, kind)
        if key not in self.ref_idx:
            self.ref_idx[key] = len(self.refs)
            self.refs.append((name, kind, k))
        return self.ref_idx[key]

    def _op(self, code, ins=(), out=None, out2=None, w=(), p=()):
        ins = list(ins) + [None] * (2 - len(ins))
        w = list(w) + [None] * (2 - len(w))
        self.ops.append(dict(code=code, ins=ins, out=out, out2=out2, w=w,
                             p=list(p) + [0] * (8 - len(p))))

    # -- operations ------------------------------------------------------
    def conv(self, x, h, w, name, k, stride=1, pad=0, relu=0, relu_in=0, res=None,
             flags=0, chan=None):
        """chan = (c0, nc): only channels c0 .. c0 + nc - 1 of x"""
        nc = x.c if chan is None else chan[1]
        wi, m = self.qw(name, k * k * nc)
        oh, ow = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
        out = self.tensor(oh * ow, m, flags, name)
        if res is not None and (res.n, res.c) != (out.n, out.c):
            raise SystemExit(f"{name}: residual shape differs from the output")
        rng = 0 if chan is None or tuple(chan) == (0, x.c) else chan[0] | (chan[1] << 16)
        self._op(OP_CONV, [x, res], out, w=[wi], p=[h, w, k, stride, pad, relu, relu_in, rng])
        return out, oh, ow

    def conv_t(self, x, h, w, name, stride):
        wi, m = self.qw(name, x.c)
        out = self.tensor(h * stride * w * stride, m // (stride * stride), 0, name)
        self._op(OP_CONV_T, [x], out, w=[wi], p=[h, w, stride, stride])
        return out, h * stride, w * stride

    def maxpool(self, x, h, w, k, stride, pad, name="maxpool"):
        oh, ow = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
        out = self.tensor(oh * ow, x.c, 0, name)
        self._op(OP_POOL, [x], out, p=[POOL_MAX, h, w, k, stride, pad])
        return out, oh, ow

    def avgpool_global(self, x, name="avgpool"):
        out = self.tensor(1, x.c, 0, name)
        self._op(OP_POOL, [x], out, p=[POOL_AVG_GLOBAL])
        return out

    def linear(self, x, name, mode=LIN_PLAIN, res=None):
        wi, m = self.qw(name, x.c)
        flags = GT_STATS if mode == LIN_RESIDUAL else 0
        out = self.tensor(x.n, m, flags, name)
        ext = None
        if mode == LIN_COLEXT:
            ext = self.tensor(2, m, 0, name + ".colext")
        self._op(OP_LINEAR, [x, res], out, ext, w=[wi], p=[mode])
        return (out, ext) if mode == LIN_COLEXT else out

    def embed(self, patches, cls, pos):
        out = self.tensor(patches.n + 1, patches.c, GT_STATS, "tokens")
        self._op(OP_EMBED, [patches], out, w=[self.raw(cls), self.raw(pos)])
        return out

    def layernorm(self, x, gamma, beta, eps_bits=0):
        out = self.tensor(x.n, x.c, 0, gamma)
        self._op(OP_LAYERNORM, [x], out, w=[self.raw(gamma), self.raw(beta)], p=[eps_bits])
        return out

    # -- operations for general models (dav2_ops_ext.c) -------------------
    def unary(self, x, fn, name="unary"):
        out = self.tensor(x.n, x.c, 0, name)
        self._op(OP_UNARY, [x], out, p=[fn])
        return out

    def conv_g(self, x, h, w, name, k, stride, pad, groups, relu=0):
        if x.c % groups:
            raise SystemExit(f"{name}: {x.c} channels in {groups} groups")
        wi, m = self.qw(name, k * k * (x.c // groups))
        oh, ow = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
        out = self.tensor(oh * ow, m, 0, name)
        self._op(OP_CONV_G, [x], out, w=[wi], p=[h, w, k, stride, pad, groups, relu])
        return out, oh, ow

    def slice(self, x, axis, start, length, name="slice"):
        out = self.tensor(length if axis == 0 else x.n, x.c if axis == 0 else length, 0, name)
        self._op(OP_SLICE, [x], out, p=[axis, start, length])
        return out

    def concat(self, a, b, axis, name="concat"):
        if axis == 0:
            if a.c != b.c:
                raise SystemExit(f"{name}: row concat of {a.c} and {b.c} channels")
            out = self.tensor(a.n + b.n, a.c, 0, name)
        else:
            if a.n != b.n:
                raise SystemExit(f"{name}: channel concat of {a.n} and {b.n} rows")
            out = self.tensor(a.n, a.c + b.c, 0, name)
        self._op(OP_CONCAT, [a, b], out, p=[axis])
        return out

    def softmax(self, x, name="softmax"):
        out = self.tensor(x.n, x.c, 0, name)
        self._op(OP_SOFTMAX, [x], out)
        return out

    def const(self, values, scale, n, c, name="const"):
        out = self.tensor(n, c, 0, name)
        self._op(OP_CONST, [], out, w=[self.raw(values), self.raw(scale)])
        return out

    def attn_mh(self, qkv, heads, mult, shift, name="attn"):
        out = self.tensor(qkv.n, qkv.c // 3, 0, name)
        self._op(OP_ATTN_MH, [qkv], out, p=[heads, mult & 0xFFFFFFFF, shift & 0xFFFFFFFF])
        return out

    def reshape(self, x, n, c, name="reshape"):
        if n * c != x.n * x.c:
            raise SystemExit(f"{name}: reshape {x.n} x {x.c} to {n} x {c}")
        out = self.tensor(n, c, 0, name)
        self._op(OP_RESHAPE, [x], out)
        return out

    def binary(self, a, b, op, name="binary"):
        if not ((b.n, b.c) == (a.n, a.c) or (b.n == 1 and b.c == a.c)
                or (b.c == 1 and b.n == a.n)):
            raise SystemExit(f"{name}: operand sizes {a.n} x {a.c} and {b.n} x {b.c}")
        out = self.tensor(a.n, a.c, 0, name)
        self._op(OP_BINARY, [a, b], out, p=[op])
        return out

    def gather(self, x, idx_name, n, c, name="gather"):
        out = self.tensor(n, c, 0, name)
        self._op(OP_GATHER, [x], out, w=[self.raw(idx_name)])
        return out

    def attention(self, qkv, colext=None):
        out = self.tensor(qkv.n, qkv.c // 3, 0, "ctx")
        self._op(OP_ATTENTION, [qkv, colext], out)
        return out

    def ln_tap(self, x, skip):
        out = self.tensor(x.n - skip, x.c, 0, "tap")
        self._op(OP_LN_TAP, [x], out, p=[skip])
        return out

    def add(self, a, b, producer=False, step=0):
        out = self.tensor(a.n, a.c, 0, "add")
        self._op(OP_ADD, [a, b], out, p=[1 if producer else 0, step])
        return out

    def interp(self, x, h, w, oh, ow, producer=False, half=False):
        out = self.tensor(oh * ow, x.c, 0, "interp")
        self._op(OP_INTERP, [x], out, p=[h, w, oh, ow, 1 if producer else 0, 1 if half else 0])
        return out

    def sync(self, producer=False, background=False):
        self._op(OP_SYNC, p=[(1 if producer else 0) | (2 if background else 0)])

    # -- memory plan -----------------------------------------------------
    def lifetimes(self):
        """[first op, last op] of every tensor, both inclusive."""
        first, last = {}, {}
        n_ops = len(self.ops)
        open_producer, open_background = [], []
        for i, op in enumerate(self.ops):
            for t in op["ins"]:
                if t is not None:
                    last[t.idx] = max(last.get(t.idx, i), i)
            for t in (op["out"], op["out2"]):
                if t is not None:
                    first.setdefault(t.idx, i)
                    last[t.idx] = max(last.get(t.idx, i), i)
            code = op["code"]
            # a producer reads its inputs until it completes; background
            # work until a SYNC or a residual LINEAR completes it
            if code in (OP_ADD, OP_INTERP) and op["p"][{OP_ADD: 0, OP_INTERP: 4}[code]]:
                open_producer.append(op)
            if code == OP_LN_TAP:
                open_background.append(op)
            done_p = code == OP_SYNC and op["p"][0] & 1
            done_b = (code == OP_SYNC and op["p"][0] & 2) or \
                     (code == OP_LINEAR and op["p"][0] == LIN_RESIDUAL) or code == OP_LN_TAP
            if done_p:
                for o in open_producer:
                    for t in o["ins"] + [o["out"]]:
                        if t is not None:
                            last[t.idx] = max(last[t.idx], i)
                open_producer = []
            if done_b:
                for o in [o for o in open_background if o is not op]:
                    for t in o["ins"] + [o["out"]]:
                        if t is not None:
                            last[t.idx] = max(last[t.idx], i)
                open_background = [o for o in open_background if o is op]
        for o in open_producer + open_background:
            for t in o["ins"] + [o["out"]]:
                if t is not None:
                    last[t.idx] = n_ops
        last[self.output.idx] = n_ops
        return first, last

    def plan(self):
        """Greedy placement, largest tensor first, at the lowest free offset
        among the tensors whose lifetimes overlap. Returns the region size."""
        first, last = self.lifetimes()
        todo = [t for t in self.tensors if not (t.flags & GT_INPUT) and t.idx in first]
        unused = [t.name for t in self.tensors
                  if not (t.flags & GT_INPUT) and t.idx not in first]
        if unused:
            raise SystemExit(f"tensors never written: {unused}")
        todo.sort(key=lambda t: -t.nbytes())
        placed = []
        top = 0
        for t in todo:
            busy = sorted((p.offset, p.offset + p.nbytes()) for p in placed
                          if not (last[p.idx] < first[t.idx] or last[t.idx] < first[p.idx]))
            off = 0
            for a, b in busy:
                if off + t.nbytes() <= a:
                    break
                off = max(off, b)
            t.offset = off
            data = _align(t.n * t.c * 2)
            t.rst_off = off + data
            t.rsum_off = t.rst_off + _align(t.n * 4)
            placed.append(t)
            top = max(top, off + t.nbytes())
        return top

    # -- output ----------------------------------------------------------
    def serialize(self):
        plan_bytes = self.plan()
        strings = b""
        name_off = []
        for name, _kind, _k in self.refs:
            name_off.append(len(strings))
            strings += name.encode() + b"\0"

        hdr_size = struct.calcsize(HDR_FMT)
        off_tensors = hdr_size
        off_refs = off_tensors + len(self.tensors) * struct.calcsize(TENSOR_FMT)
        off_ops = off_refs + len(self.refs) * struct.calcsize(REF_FMT)
        off_strings = off_ops + len(self.ops) * struct.calcsize(OP_FMT)
        total = off_strings + len(strings)

        def idx(t):
            return NONE if t is None else t.idx

        def ridx(r):
            return NONE if r is None else r

        body = b""
        for t in self.tensors:
            body += struct.pack(TENSOR_FMT, t.n, t.c, t.offset, t.flags,
                                t.rst_off, t.rsum_off, 0, 0)
        for (name, kind, k), no in zip(self.refs, name_off):
            body += struct.pack(REF_FMT, no, kind, k, 0)
        for op in self.ops:
            body += struct.pack(OP_FMT, op["code"], idx(op["ins"][0]), idx(op["ins"][1]),
                                idx(op["out"]), idx(op["out2"]),
                                ridx(op["w"][0]), ridx(op["w"][1]), *op["p"], 0)
        hdr = struct.pack(HDR_FMT, MAGIC, VERSION, len(self.tensors), len(self.refs),
                          len(self.ops), off_tensors, off_refs, off_ops, off_strings,
                          plan_bytes, self.input.idx, self.output.idx, self.input_size,
                          total, 0, 0)
        return hdr + body + strings, plan_bytes


# ---------------------------------------------------------------- DAv2 front end

EMBED_DIM = 384
FEATURES = 64
PATCH = 14
N_BLOCKS = 12
INTERMEDIATE = [2, 5, 8, 11]


def dav2(g, size):
    """Depth-Anything V2 Small, in the order of dav2_infer (dav2_engine.c)."""
    grid = size // PATCH
    img = g.image(size)

    patches, _, _ = g.conv(img, size, size, "patch_embed", PATCH, stride=PATCH)
    x = g.embed(patches, "cls_token", "pos_embed")

    feats = []
    for i in range(N_BLOCKS):
        b = f"blk{i}."
        n1 = g.layernorm(x, b + "norm1.w", b + "norm1.b")
        qkv, ext = g.linear(n1, b + "qkv", LIN_COLEXT)
        ctx = g.attention(qkv, ext)
        x = g.linear(ctx, b + "proj", LIN_RESIDUAL, res=x)
        n2 = g.layernorm(x, b + "norm2.w", b + "norm2.b")
        h1 = g.linear(n2, b + "fc1", LIN_GELU)
        x = g.linear(h1, b + "fc2", LIN_RESIDUAL, res=x)
        if i in INTERMEDIATE:
            feats.append(g.ln_tap(x, 1))       # final norm, folded into proj0..3
    g.sync(background=True)

    rn, rh, rw = [], [], []
    for i in range(4):
        p, h, w = g.conv(feats[i], grid, grid, f"proj{i}", 1)
        if i == 0:
            r, h, w = g.conv_t(p, h, w, "resize0", 4)
        elif i == 1:
            r, h, w = g.conv_t(p, h, w, "resize1", 2)
        elif i == 3:
            r, h, w = g.conv(p, h, w, "resize3", 3, stride=2, pad=1)
        else:
            r = p
        t, h, w = g.conv(r, h, w, f"rn{i + 1}", 3, pad=1)
        rn.append(t), rh.append(h), rw.append(w)

    def rcu(x, h, w, prefix, unit):
        a, _, _ = g.conv(x, h, w, f"{prefix}u{unit}c1", 3, pad=1, relu=1, relu_in=1)
        out, _, _ = g.conv(a, h, w, f"{prefix}u{unit}c2", 3, pad=1, res=x)
        return out

    def fusion(idx, a, b, h, w, oh, ow):
        prefix = f"rf{idx}."
        u_in = a
        if b is not None:
            res = rcu(b, h, w, prefix, 1)
            u_in = g.add(a, res, producer=True, step=w)
        u2 = rcu(u_in, h, w, prefix, 2)
        if b is not None:
            g.sync(producer=True)
        up = g.interp(u2, h, w, oh, ow, producer=True)
        out, _, _ = g.conv(up, oh, ow, prefix + "out", 1)
        g.sync(producer=True)
        return out

    path4 = fusion(4, rn[3], None, rh[3], rw[3], rh[2], rw[2])
    path3 = fusion(3, path4, rn[2], rh[2], rw[2], rh[1], rw[1])
    path2 = fusion(2, path3, rn[1], rh[1], rw[1], rh[0], rw[0])
    path1 = fusion(1, path2, rn[0], rh[0], rw[0], rh[0] * 2, rw[0] * 2)

    h1, w1 = rh[0] * 2, rw[0] * 2
    c1, oh, ow = g.conv(path1, h1, w1, "out1", 3, pad=1)
    out_size = grid * PATCH
    up = g.interp(c1, oh, ow, out_size, out_size, producer=True)
    c2, _, _ = g.conv(up, out_size, out_size, "out2a", 3, pad=1, relu=1)
    g.sync(producer=True)
    c3, _, _ = g.conv(c2, out_size, out_size, "out2b", 1, relu=1)
    g.output = c3
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("blob", help="the weight blob (dav2_weights.bin)")
    ap.add_argument("out", help="the graph file to write")
    ap.add_argument("--size", type=int, default=126, help="input side length")
    ap.add_argument("--list", action="store_true", help="print the operations")
    args = ap.parse_args()

    g = dav2(Graph(read_blob_dims(args.blob)), args.size)
    raw, plan_bytes = g.serialize()
    with open(args.out, "wb") as f:
        f.write(raw)
    if args.list:
        for i, op in enumerate(g.ops):
            ins = ",".join(str(t.idx) for t in op["ins"] if t is not None)
            out = op["out"].idx if op["out"] is not None else "-"
            w = ",".join(g.refs[r][0] for r in op["w"] if r is not None)
            print(f"{i:4d} {OP_NAMES[op['code']]:10s} in {ins:9s} out {out!s:5s} {w}")
    print(f"wrote {args.out}: {len(g.ops)} operations, {len(g.tensors)} tensors, "
          f"{len(g.refs)} weight references, {len(raw)} bytes, "
          f"activation region {plan_bytes / 1e6:.2f} MB")


if __name__ == "__main__":
    sys.exit(main())
