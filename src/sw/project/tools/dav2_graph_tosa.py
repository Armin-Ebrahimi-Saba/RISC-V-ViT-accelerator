# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2026 RVLab Student Project
"""Compile a TOSA model into a weight blob and a graph file.

This is the front end of the graph compiler. The pipeline is

    PyTorch model --torch-mlir--> TOSA (MLIR text) --this file--> weights.bin + graph.bin
    ONNX model    --torch-mlir--> TOSA (MLIR text) --this file--> weights.bin + graph.bin

TOSA from another source can be given as text in the same way. The builder, the memory planner and the
file format are in dav2_graph.py; the interpreter is dav2_graph.c.

Requirements: the torch-mlir wheel (pip install torch-mlir), which brings
the MLIR Python bindings that parse the TOSA text, and numpy. torch is only
needed to export a PyTorch model.

How it works
------------
1. Read the TOSA module into a list of nodes. Constants come from
   tosa.const (inline values or dense_resource blobs).
2. Fold every operation whose inputs are all constants with numpy. After
   this, a BatchNorm is a per-channel mul and add on the convolution.
3. Raise the decomposed chains that TOSA produces back to the engine's
   kernels: GELU (the erf chain), SiLU, hard-swish, hard-sigmoid, ReLU6
   (maximum and minimum), softmax (reduce_max, exp, reduce_sum,
   reciprocal), LayerNorm (the mean and variance chains with rsqrt), mean
   over axes, and multi-head attention (two matmuls around a softmax).
4. Emit the graph from the output backwards: only what the output needs.
   Every activation carries an index map, an integer array of its logical
   shape that holds the storage offset of each element. Transpose, reshape
   and slice only change the map; a kernel that needs another layout gets
   a GATHER first. The output of a conv2d, depthwise_conv2d or matmul with
   constant weights stays "pending": following per-channel mul, add and sub
   fold into its weights and bias, a following residual add and then a
   ReLU fuse into the same kernel call. A per-channel affine on any other
   activation becomes a 1 x 1 depthwise convolution.

The arithmetic on the board is the engine's: int8 weights per output row,
int16 activations with one scale per tensor, integer requantisation. So
the CPU and the accelerator give the same bits.

A model with several outputs gets one output: each output flattened
(row-major, in its logical shape), joined in the order of the model's
outputs. All of them then share one scale.

Usage:
    python dav2_graph_tosa.py model.mlir OUT_DIR       # TOSA text in
    python dav2_graph_tosa.py model.onnx OUT_DIR [--size S]   # ONNX in
    from dav2_graph_tosa import compile_model          # a PyTorch module in
    compile_model(model, size, OUT_DIR)
"""
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dav2_blob_int  # noqa: E402
from dav2_graph import (Graph, LIN_PLAIN, LIN_RELU, LIN_GELU, UN_RELU6, UN_SIGMOID,  # noqa: E402
                        BIN_ADD, BIN_SUB, BIN_MUL,
                        UN_SILU, UN_TANH, UN_HSIGMOID, UN_HSWISH, UN_GELU)
from export_dav2 import Blob, DT_I16, DT_I32  # noqa: E402

K_MAX = 2064            # K 8191 127 < 2^31: the int32 accumulator cannot overflow
BIG = 1e30              # a clamp maximum above this is "no maximum"


class Unsupported(SystemExit):
    pass


# ======================================================================
# 1. reading TOSA
# ======================================================================

class Node:
    def __init__(self, name, op, ins, attrs, shape):
        self.name, self.op, self.ins, self.attrs, self.shape = name, op, ins, attrs, shape

    def __repr__(self):
        return f"{self.name} = {self.op}({', '.join(self.ins)}) {self.shape}"


def _resources(text):
    """dense_resource name -> raw bytes, from the module's resource section."""
    out = {}
    m = re.search(r"dialect_resources:\s*\{\s*builtin:\s*\{(.*?)\}\s*\}", text, re.S)
    if m:
        for name, hexs in re.findall(r"([\w.]+)\s*:\s*\"0x([0-9A-Fa-f]*)\"", m.group(1)):
            out[name] = bytes.fromhex(hexs)[4:]          # 4 bytes of alignment first
    return out


_DTYPES = {"f32": "<f4", "f64": "<f8", "f16": "<f2", "i8": "<i1", "i16": "<i2",
           "i32": "<i4", "i64": "<i8", "i1": "?", "index": "<i8"}


def read_tosa(text):
    """TOSA text -> (input names with shapes, nodes, constants, output names)."""
    from torch_mlir import ir

    res = _resources(text)
    with ir.Context():
        mod = ir.Module.parse(text)
        func = None
        for op in mod.body.operations:
            if op.operation.name == "func.func":
                func = op
        if func is None:
            raise Unsupported("no func.func in the module")
        blk = func.regions[0].blocks[0]
        inputs = [(a.get_name(), list(ir.RankedTensorType(a.type).shape)) for a in blk.arguments]
        nodes, consts, outputs = [], {}, []
        for op in blk.operations:
            o = op.operation
            if o.name == "func.return":
                outputs = [v.get_name() for v in o.operands]
                continue
            name = o.results[0].get_name() if len(o.results) else ""
            ins = [v.get_name() for v in o.operands]
            attrs = {}
            for an in o.attributes:
                if an in ("values", "value") and o.name in ("tosa.const", "tosa.const_shape",
                                                           "arith.constant"):
                    continue
                attrs[an] = _attr(ir, o.attributes[an])
            shape = None
            if len(o.results):
                try:
                    shape = list(ir.RankedTensorType(o.results[0].type).shape)
                except Exception:
                    shape = None
            if o.name in ("tosa.const", "tosa.const_shape"):
                consts[name] = _const(ir, o.attributes["values"], res)
                continue
            if o.name == "arith.constant":
                consts[name] = _const(ir, o.attributes["value"], res)
                continue
            if o.name == "tosa.cast" and len(o.results):
                attrs["_int"] = "xi" in str(o.results[0].type) or "xf" not in str(o.results[0].type)
            nodes.append(Node(name, o.name.replace("tosa.", ""), ins, attrs, shape))
    return inputs, nodes, consts, outputs


def _attr(ir, a):
    for cls in (ir.DenseI64ArrayAttr, ir.DenseI32ArrayAttr):
        try:
            return list(cls(a))
        except Exception:
            pass
    for cls in (ir.IntegerAttr, ir.FloatAttr, ir.BoolAttr):
        try:
            return cls(a).value
        except Exception:
            pass
    return str(a)


def _const(ir, a, res):
    s = str(a)
    m = re.match(r"dense_resource<([\w.]+)>\s*:\s*tensor<([0-9x]*)x?(\w+)>", s)
    if m:
        name, dims, et = m.group(1), m.group(2), m.group(3)
        shape = [int(d) for d in dims.split("x") if d] if dims else []
        if et not in _DTYPES:
            raise Unsupported(f"constant element type {et}")
        arr = np.frombuffer(res[name], dtype=_DTYPES[et]).reshape(shape)
        return arr.astype(np.float64) if et[0] == "f" else arr.astype(np.int64)
    d = ir.DenseElementsAttr(a)
    arr = np.array(d)
    if arr.dtype.kind == "f":
        return arr.astype(np.float64)
    if arr.dtype.kind == "b":
        return arr
    return arr.astype(np.int64)


def export_tosa(model, size):
    """A PyTorch module taking 1 x 3 x size x size -> TOSA text (torch-mlir)."""
    import torch
    from torch_mlir import fx

    from torch_mlir.extras.fx_decomp_util import get_decomposition_table

    # keep 2-D resizing whole: torch-mlir then writes one tosa.resize instead
    # of about 180 gather and arithmetic operations per resize
    tab = get_decomposition_table()
    for op in [k for k in tab if "upsample_bilinear2d" in str(k) or "upsample_nearest2d" in str(k)]:
        del tab[op]
    mod = fx.export_and_import(model.eval(), torch.zeros(1, 3, size, size), output_type="tosa",
                               decomposition_table=tab)
    return fix_nearest(str(mod))


def fix_nearest(text):
    """torch-mlir lowers a nearest resize only with floor rounding (PyTorch's
    "nearest", ONNX nearest_mode "floor"), but writes offset 0. TOSA rounds a
    fraction of one half up, so offset 0 gives round(o d / n), not
    floor(o d / n). Offset -n/2 gives the floor exactly. This sets it on
    every NEAREST_NEIGHBOR resize of torch-mlir's output."""
    shapes = dict(re.findall(r"(%[\w.]+) = tosa.const_shape\s+\{values = dense<([^>]*)>", text))
    pat = re.compile(r"^(\s*)(%[\w.]+) = tosa.resize (%[\w.]+), (%[\w.]+), (%[\w.]+), "
                     r"(%[\w.]+) \{mode = NEAREST_NEIGHBOR\}(.*)$", re.M)

    def vals(v, k):
        d = [int(t) for t in shapes[v].strip("[]").split(",")]
        return d * k if len(d) == 1 else d

    def shape_const(ind, name, d):
        return f"{ind}{name} = tosa.const_shape {{values = dense<{d}> : " \
               f"tensor<{len(d)}xindex>}} : () -> !tosa.shape<{len(d)}>\n"

    def sub(m):
        ind, res, x, sc, off, border, rest = m.groups()
        n, o, b = vals(sc, 4), vals(off, 2), vals(border, 2)
        pre = ""
        if n[0] % 2 or n[2] % 2:            # an odd n: the same ratio with 2n / 2d
            n, o, b = [2 * v for v in n], [2 * v for v in o], [2 * v for v in b]
            sc = f"%nn_sc_{res[1:]}"
            pre += shape_const(ind, sc, n)
        # the output size depends on border - offset: keep it
        o2 = [-n[0] // 2, -n[2] // 2]
        b2 = [b[0] + o2[0] - o[0], b[1] + o2[1] - o[1]]
        off, border = f"%nn_off_{res[1:]}", f"%nn_border_{res[1:]}"
        pre += shape_const(ind, off, o2) + shape_const(ind, border, b2)
        return f"{pre}{ind}{res} = tosa.resize {x}, {sc}, {off}, {border} " \
               f"{{mode = NEAREST_NEIGHBOR}}{rest}"

    return pat.sub(sub, text)


def onnx_to_tosa(path, size=None):
    """An ONNX file -> TOSA text (torch-mlir's ONNX importer). size: set the
    input to 1 x 3 x size x size (for fully convolutional models)."""
    import onnx
    from onnx import version_converter
    from torch_mlir import ir
    from torch_mlir.compiler_utils import run_pipeline_with_repro_report
    from torch_mlir.dialects import torch as torch_d
    from torch_mlir.extras import onnx_importer

    m = onnx.load(str(path))
    # torch-mlir's ONNX rules cover recent opsets only (MaxPool needs >= 12)
    if max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) < 17:
        m = version_converter.convert_version(m, 17)
    if size is not None:
        dims = m.graph.input[0].type.tensor_type.shape.dim
        dims[2].dim_value = dims[3].dim_value = size
        del m.graph.value_info[:]
        for o in m.graph.output:
            o.type.tensor_type.ClearField("shape")
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    ctx = ir.Context()
    torch_d.register_dialect(ctx)
    mi = onnx_importer.ModelInfo(m)
    mod = mi.create_module(context=ctx).operation
    onnx_importer.NodeImporter.define_function(mi.main_graph, mod).import_all()
    run_pipeline_with_repro_report(
        mod, "builtin.module(torch-onnx-to-torch-backend-pipeline)", "ONNX to torch")
    run_pipeline_with_repro_report(
        mod, "builtin.module(torch-backend-to-tosa-backend-pipeline)", "torch to TOSA")
    return fix_nearest(str(mod))


# ======================================================================
# 2. constant folding
# ======================================================================

def _np_op(n, a):
    op, at = n.op, n.attrs
    if op == "add":
        return a[0] + a[1]
    if op == "sub":
        return a[0] - a[1]
    if op == "mul":
        return a[0] * a[1]
    if op == "reciprocal":
        return 1.0 / a[0]
    if op == "rsqrt":
        return 1.0 / np.sqrt(a[0])
    if op == "exp":
        return np.exp(a[0])
    if op == "negate":
        return -a[0]
    if op == "maximum":
        return np.maximum(a[0], a[1])
    if op == "minimum":
        return np.minimum(a[0], a[1])
    if op == "reshape":
        return a[0].reshape([int(x) for x in a[1]])
    if op == "transpose":
        return a[0].transpose(at["perms"])
    if op == "cast":
        return a[0] if not n.attrs.get("_int") else np.trunc(a[0])
    if op == "clamp":
        return np.clip(a[0], at["min_val"], at["max_val"])
    if op == "reduce_sum":
        return a[0].sum(axis=at["axis"], keepdims=True)
    if op == "reduce_max":
        return a[0].max(axis=at["axis"], keepdims=True)
    if op == "tile":
        return np.tile(a[0], [int(x) for x in a[1]])
    if op == "concat":
        return np.concatenate(a, axis=at["axis"])
    if op == "slice":
        st, sz = [int(x) for x in a[1]], [int(x) for x in a[2]]
        return a[0][tuple(slice(s, s + z) for s, z in zip(st, sz))]
    if op == "floor":
        return np.floor(a[0])
    if op == "ceil":
        return np.ceil(a[0])
    if op == "abs":
        return np.abs(a[0])
    if op == "log":
        return np.log(a[0])
    if op == "cos":
        return np.cos(a[0])
    if op == "sin":
        return np.sin(a[0])
    if op == "pow":
        return np.power(a[0], a[1])
    if op == "greater":
        return a[0] > a[1]
    if op == "greater_equal":
        return a[0] >= a[1]
    if op == "equal":
        return a[0] == a[1]
    if op == "logical_and":
        return np.logical_and(a[0], a[1])
    if op == "logical_or":
        return np.logical_or(a[0], a[1])
    if op == "logical_not":
        return np.logical_not(a[0])
    if op == "select":
        return np.where(a[0], a[1], a[2])
    if op == "intdiv":
        return np.trunc(a[0] / a[1])
    if op == "reduce_all":
        return np.all(a[0], axis=at["axis"], keepdims=True)
    if op == "reduce_any":
        return np.any(a[0], axis=at["axis"], keepdims=True)
    if op == "reduce_min":
        return a[0].min(axis=at["axis"], keepdims=True)
    if op == "pad":
        pads = np.asarray(a[1], np.int64).reshape(-1, 2)
        return np.pad(a[0], pads, constant_values=float(np.ravel(a[2])[0]) if len(a) > 2 else 0)
    if op == "gather":
        vals, idx = a[0], np.asarray(a[1], np.int64)
        return np.stack([vals[i][idx[i]] for i in range(vals.shape[0])])
    return None


def fold_constants(nodes, consts):
    out = []
    for n in nodes:
        if n.ins and all(i in consts for i in n.ins):
            v = _np_op(n, [consts[i] for i in n.ins])
            if v is not None:
                consts[n.name] = np.asarray(v)
                continue
        out.append(n)
    return out


# ======================================================================
# 3. raising decomposed chains
# ======================================================================

class Raiser:
    def __init__(self, nodes, consts):
        self.nodes, self.consts = nodes, consts
        self.prod = {n.name: n for n in nodes}

    def p(self, v, op=None):
        """The producer node of value v (through casts), if it has op."""
        n = self.prod.get(v)
        while n is not None and n.op == "cast":
            n = self.prod.get(n.ins[0])
        if n is None or (op is not None and n.op != op):
            return None
        return n

    def src(self, v):
        """v through casts"""
        n = self.prod.get(v)
        while n is not None and n.op == "cast":
            v = n.ins[0]
            n = self.prod.get(v)
        return v

    def cval(self, v):
        """the scalar value of constant v, or None"""
        c = self.consts.get(v)
        if c is None or c.size == 0 or not np.all(c == c.ravel()[0]):
            return None
        return float(c.ravel()[0])

    def pair(self, n, test):
        """for a two-input node: (a, b) with test(a) true, either order"""
        a, b = n.ins[0], n.ins[1]
        if test(a):
            return a, b
        if test(b):
            return b, a
        return None

    def fold_pads(self):
        """conv2d([slice](transpose(pad(x, zeros)))) -> conv2d(transpose(x))
        with the padding in the convolution. A slice from the origin (the
        crop torch-mlir adds for strides) reduces the bottom and right pads."""
        new = []
        for n in self.nodes:
            if n.op in ("conv2d", "depthwise_conv2d"):
                v = n.ins[0]
                crop = None
                while True:
                    sl = self.p(v, "slice")
                    if sl is None or np.any(self.consts.get(sl.ins[1], [1])):
                        break
                    if crop is None:
                        crop = sl.shape
                    v = sl.ins[0]
                tr = self.p(v, "transpose")
                pd = self.p(tr.ins[0], "pad") if tr is not None else None
                zero = pd is not None and (len(pd.ins) < 3 or self.cval(pd.ins[2]) == 0.0)
                if zero:
                    pads = np.asarray(self.consts[pd.ins[1]], np.int64).reshape(-1, 2)
                    perm = tr.attrs["perms"]
                    hp, wp = pads[perm[1]].copy(), pads[perm[2]].copy()
                    if crop is not None:
                        hp[1] -= tr.shape[1] - crop[1]
                        wp[1] -= tr.shape[2] - crop[2]
                    if not pads[perm[0]].any() and not pads[perm[3]].any() \
                            and hp[1] >= 0 and wp[1] >= 0:
                        src = pd.ins[0]
                        shp = [self.shape(src)[i] for i in perm]
                        t2 = Node(tr.name + "_nopad", "transpose", [src], {"perms": perm}, shp)
                        self.prod[t2.name] = t2
                        new.append(t2)
                        pad = list(n.attrs["pad"])
                        n.attrs["pad"] = [pad[0] + int(hp[0]), pad[1] + int(hp[1]),
                                          pad[2] + int(wp[0]), pad[3] + int(wp[1])]
                        n.ins = [t2.name] + n.ins[1:]
            new.append(n)
        self.nodes[:] = new

    def run(self):
        self.fold_pads()
        # roots of larger chains first; mean last, because LayerNorm contains
        # mean chains of its own
        for n in self.nodes:
            for f in (self.relu6, self.clamp_relu, self.gelu, self.silu, self.hswish,
                      self.softmax, self.select_guard, self.layernorm, self.attention):
                if f(n):
                    break
        for n in self.nodes:
            self.mean(n)

    def _set(self, n, op, ins, **attrs):
        n.op, n.ins, n.attrs = op, ins, attrs

    def near(self, v, x, tol=1e-6):
        return v is not None and abs(v - x) <= tol * max(1.0, abs(x))

    # -- activations ---------------------------------------------------
    def relu6(self, n):
        if n.op != "minimum":
            return False
        pr = self.pair(n, lambda v: self.near(self.cval(v), 6.0))
        if not pr:
            return False
        mx = self.p(pr[1])
        if mx is None:
            return False
        if mx.op == "clamp" and mx.attrs.get("min_val") == 0.0 \
                and mx.attrs.get("max_val", 0) >= BIG:
            x = mx.ins[0]
        elif mx.op == "maximum":
            pr2 = self.pair(mx, lambda v: self.near(self.cval(v), 0.0))
            if not pr2:
                return False
            x = pr2[1]
        else:
            return False
        self._set(n, "clamp", [x], min_val=0.0, max_val=6.0)
        return True

    def clamp_relu(self, n):
        if n.op != "maximum":
            return False
        pr = self.pair(n, lambda v: self.near(self.cval(v), 0.0))
        if not pr:
            return False
        self._set(n, "clamp", [pr[1]], min_val=0.0, max_val=3.4e38)
        return True

    def gelu(self, n):
        # x * (0.5 * (1 + erf(x / sqrt 2))), in any order of the operands
        if n.op != "mul":
            return False
        for x, rest in ((n.ins[0], n.ins[1]), (n.ins[1], n.ins[0])):
            m = self.p(rest, "mul")
            if m is None:
                continue
            pr = self.pair(m, lambda v: self.near(self.cval(v), 0.5))
            if not pr:
                continue
            a = self.p(pr[1], "add")
            if a is None:
                continue
            pr2 = self.pair(a, lambda v: self.near(self.cval(v), 1.0))
            if not pr2:
                continue
            e = self.p(pr2[1], "erf")
            if e is None:
                continue
            s = self.p(e.ins[0], "mul")
            if s is None:
                continue
            pr3 = self.pair(s, lambda v: self.near(self.cval(v), 2 ** -0.5, 1e-5))
            if not pr3 or self.src(pr3[1]) != self.src(x):
                continue
            self._set(n, "x.unary", [x], fn=UN_GELU)
            return True
        return False

    def silu(self, n):
        if n.op != "mul":
            return False
        for x, s in ((n.ins[0], n.ins[1]), (n.ins[1], n.ins[0])):
            sg = self.p(s, "sigmoid")
            if sg is not None and self.src(sg.ins[0]) == self.src(x):
                self._set(n, "x.unary", [x], fn=UN_SILU)
                return True
        return False

    def _hsig_core(self, v):
        """v = clamp(x + 3, 0, 6) -> x"""
        c = self.p(v, "clamp")
        if c is None or not self.near(c.attrs.get("min_val"), 0.0) \
                or not self.near(c.attrs.get("max_val"), 6.0):
            return None
        a = self.p(c.ins[0], "add")
        if a is None:
            return None
        pr = self.pair(a, lambda w: self.near(self.cval(w), 3.0))
        return pr[1] if pr else None

    def hswish(self, n):
        # x * clamp(x + 3, 0, 6) / 6, and clamp(x + 3, 0, 6) / 6
        if n.op != "mul":
            return False
        pr = self.pair(n, lambda v: self.near(self.cval(v), 1 / 6, 1e-5))
        if not pr:
            return False
        inner = pr[1]
        x = self._hsig_core(inner)
        if x is not None:
            self._set(n, "x.unary", [x], fn=UN_HSIGMOID)
            return True
        m = self.p(inner, "mul")
        if m is None:
            return False
        for a, b in ((m.ins[0], m.ins[1]), (m.ins[1], m.ins[0])):
            x = self._hsig_core(b)
            if x is not None and self.src(x) == self.src(a):
                self._set(n, "x.unary", [a], fn=UN_HSWISH)
                return True
        return False

    # -- softmax -------------------------------------------------------
    def softmax(self, n):
        # e * reciprocal(reduce_sum(e)), e = exp(x - reduce_max(x))
        if n.op != "mul":
            return False
        for e, r in ((n.ins[0], n.ins[1]), (n.ins[1], n.ins[0])):
            rc = self.p(r, "reciprocal")
            if rc is None:
                continue
            rs = self.p(rc.ins[0], "reduce_sum")
            if rs is None or self.src(rs.ins[0]) != self.src(e):
                continue
            ex = self.p(e, "exp")
            if ex is None:
                continue
            sb = self.p(ex.ins[0], "sub")
            if sb is None:
                continue
            rm = self.p(sb.ins[1], "reduce_max")
            if rm is None or self.src(rm.ins[0]) != self.src(sb.ins[0]) \
                    or rm.attrs["axis"] != rs.attrs["axis"]:
                continue
            self._set(n, "x.softmax", [sb.ins[0]], axis=rs.attrs["axis"])
            return True
        return False

    def select_guard(self, n):
        # select(reduce_all(equal(S, -inf)), 0, P) -> P: torch's guard for
        # rows that are all -inf, which a finite model never has
        if n.op != "select":
            return False
        p = self.p(n.ins[2])
        if p is None or p.op != "x.softmax":
            return False
        self._set(n, "x.alias", [n.ins[2]])
        return True

    # -- LayerNorm and mean --------------------------------------------
    def _mean_of(self, v):
        """v = reduce_sum(x, ax) * (1 / dim) -> (x, ax)"""
        m = self.p(v, "mul")
        if m is None:
            return None
        for a, c in ((m.ins[0], m.ins[1]), (m.ins[1], m.ins[0])):
            cv = self.cval(c)
            rs = self.p(a, "reduce_sum")
            if cv is None or rs is None:
                continue
            x = rs.ins[0]
            shp = self.shape(x)
            if shp and self.near(cv, 1.0 / shp[rs.attrs["axis"]], 1e-5):
                return self.src(x), rs.attrs["axis"]
        return None

    def shape(self, v):
        n = self.prod.get(v)
        if n is not None:
            return n.shape
        c = self.consts.get(v)
        if c is not None:
            return list(c.shape)
        return self.input_shapes.get(v)

    def layernorm(self, n):
        # (x - mean(x)) * rsqrt(var(x) + eps)
        if n.op != "mul":
            return False
        for d, r in ((n.ins[0], n.ins[1]), (n.ins[1], n.ins[0])):
            rq = self.p(r, "rsqrt")
            sb = self.p(d, "sub")
            if rq is None or sb is None:
                continue
            mx = self._mean_of(sb.ins[1])
            if mx is None or mx[0] != self.src(sb.ins[0]):
                continue
            ad = self.p(rq.ins[0], "add")
            if ad is None:
                continue
            pr = self.pair(ad, lambda v: self.cval(v) is not None)
            if not pr:
                continue
            eps = self.cval(pr[0])
            var = self._mean_of(pr[1])
            if var is None:
                continue
            sq = self.p(var[0], "mul")
            if sq is None or self.src(sq.ins[0]) != self.src(sq.ins[1]):
                continue
            d2 = self.p(sq.ins[0], "sub")
            if d2 is None:
                continue
            mx2 = self._mean_of(d2.ins[1])
            if mx2 is None or mx2[0] != self.src(d2.ins[0]) or mx2[0] != mx[0]:
                continue
            ax = mx[1]
            if ax != len(self.shape(mx[0])) - 1:
                raise Unsupported(f"{n.name}: LayerNorm over axis {ax}, not the last")
            self._set(n, "x.layernorm", [mx[0]], eps=eps)
            return True
        return False

    def mean(self, n):
        # reduce_sum over some axes (in a chain, maybe through a reshape),
        # times 1 / (their element count)
        if n.op != "mul":
            return False
        pr = self.pair(n, lambda v: self.cval(v) is not None)
        if not pr:
            return False
        c, v = self.cval(pr[0]), pr[1]
        rs_node = self.p(v)
        if rs_node is not None and rs_node.op == "reshape":
            v = rs_node.ins[0]
        axes, cnt = [], 1
        while True:
            rs = self.p(v, "reduce_sum")
            if rs is None:
                break
            axes.append(rs.attrs["axis"])
            cnt *= self.shape(rs.ins[0])[rs.attrs["axis"]]
            v = rs.ins[0]
        if not axes or not self.near(c, 1.0 / cnt, 1e-5):
            return False
        self._set(n, "x.mean", [self.src(v)], axes=sorted(axes))
        return True

    # -- attention -----------------------------------------------------
    def _scaled(self, v):
        """v = s * x with s a scalar constant, through reshapes -> (x, s)"""
        s = 1.0
        while True:
            nd = self.p(v)
            if nd is None:
                return v, s
            if nd.op == "mul":
                pr = self.pair(nd, lambda w: self.cval(w) is not None)
                if pr:
                    s *= self.cval(pr[0])
                    v = pr[1]
                    continue
            if nd.op == "reshape":
                v = nd.ins[0]
                continue
            return v, s

    def attention(self, n):
        # matmul(softmax(matmul(a q, b k^T)), v) -> attention(q, k, v, a b)
        if n.op != "matmul" or n.ins[1] in self.consts:
            return False
        pv, v = n.ins[0], n.ins[1]
        while self.p(pv) is not None and self.p(pv).op in ("reshape", "x.alias"):
            pv = self.p(pv).ins[0]
        sm = self.p(pv, "x.softmax")
        if sm is None:
            return False
        s = sm.ins[0]
        while self.p(s) is not None and self.p(s).op == "reshape":
            s = self.p(s).ins[0]
        mm = self.p(s, "matmul")
        if mm is None:
            return False
        q, sq = self._scaled(mm.ins[0])
        kt, sk = self._scaled(mm.ins[1])
        tr = self.p(kt, "transpose")
        if tr is None:
            return False
        perm = tr.attrs["perms"]
        r = len(perm)
        if list(perm) != list(range(r - 2)) + [r - 1, r - 2]:
            return False
        k, sk2 = self._scaled(tr.ins[0])
        self._set(n, "x.attention", [q, k, v], scale=sq * sk * sk2)
        return True


# ======================================================================
# 4. emission
# ======================================================================

class Weights:
    """Collects the blob's records; dims is shared with the graph builder."""

    def __init__(self):
        self.blob = Blob()
        self.dims = {}
        self.k = 0

    def name(self, kind):
        self.k += 1
        return f"{kind}{self.k}"

    def qw(self, w2d, bias):
        """an (M, K) float matrix and an optional bias -> quantised weight name"""
        name = self.name("w")
        m, k = w2d.shape
        self.blob.add_quant_weight(name, np.asarray(w2d, np.float32),
                                   None if bias is None else np.asarray(bias, np.float32))
        self.dims[name + ".w"] = [m, k]
        return name

    def ln(self, gamma, beta):
        base = self.name("ln")
        g, b = base + ".norm.w", base + ".norm.b"     # "norm": converted to Q15 / Q16
        self.blob.add(g, np.asarray(gamma, np.float32), 0)
        self.blob.add(b, np.asarray(beta, np.float32), 0)
        self.dims[g] = [len(gamma)]
        self.dims[b] = [len(beta)]
        return g, b

    def const(self, storage, n, c):
        """values in storage order -> (values name, scale name), int16 and (m, sh)"""
        base = self.name("c")
        amax = float(np.abs(storage).max())
        sc = np.array([amax / 8191.0 if amax > 0 else 1.0], np.float32)
        ms = dav2_blob_int.mant_shift(sc)[0]
        exact = float(ms[0]) * 2.0 ** -float(ms[1])
        q = np.clip(np.rint(storage / exact), -8191, 8191).astype(np.int16).reshape(n, c)
        self.blob.add(base + ".cq", q, DT_I16)
        self.blob.add(base + ".cs", np.asarray(ms, np.int32), DT_I32)
        self.dims[base + ".cq"] = [n, c]
        self.dims[base + ".cs"] = [2]
        return base + ".cq", base + ".cs"

    def index(self, idx):
        name = self.name("g") + ".idx"
        self.blob.add(name, np.asarray(idx, np.int32), DT_I32)
        self.dims[name] = [len(idx)]
        return name

    def serialize(self):
        recs = [[n, dt, list(d), raw] for n, dt, d, raw in self.blob.records]
        return dav2_blob_int.write_blob(dav2_blob_int.convert(recs),
                                        dav2_blob_int.VERSION_INT)


class Act:
    """an activation: a graph tensor and its index map (logical shape ->
    storage offset in the tensor, row-major rows x channels)"""

    def __init__(self, t, imap):
        self.t, self.imap = t, imap

    @property
    def shape(self):
        return list(self.imap.shape)


class ReluIn:
    """a ReLU whose only use is a convolution: the convolution applies it to
    its input while gathering (relu_in, CTRL.grelu); any other use makes
    the ReLU an operation of its own"""

    def __init__(self, x):
        self.x = x

    @property
    def shape(self):
        return self.x.shape


class _Core:
    """the state of one kernel call that is not emitted yet"""


class Pending:
    """a value computed by a kernel with constant weights that is not emitted
    yet. Several values (views: transpose, reshape, slice) may share one
    kernel call, the core; every attribute other than imap and exclusive is
    the core's. a, b: the per-output-channel affine folded so far.
    exclusive: no other value uses the core, so the core may be changed."""

    def __init__(self, kind, x, n, c, imap, **kw):
        object.__setattr__(self, "core", _Core())
        object.__setattr__(self, "imap", imap)
        object.__setattr__(self, "exclusive", True)
        core = self.core
        core.kind, core.x, core.n, core.c = kind, x, n, c
        core.a = np.ones(c)
        core.b = np.zeros(c)
        core.res = None
        core.done = None
        core.relu = False
        core.relu6 = False
        core.gelu = False
        core.__dict__.update(kw)

    @classmethod
    def view_of(cls, p, imap, exclusive):
        v = cls.__new__(cls)
        object.__setattr__(v, "core", p.core)
        object.__setattr__(v, "imap", imap)
        object.__setattr__(v, "exclusive", exclusive)
        return v

    def __getattr__(self, k):
        return getattr(object.__getattribute__(self, "core"), k)

    def __setattr__(self, k, v):
        if k in ("imap", "exclusive"):
            object.__setattr__(self, k, v)
        else:
            setattr(self.core, k, v)

    @property
    def shape(self):
        return list(self.imap.shape)


def canon(shape):
    """the row-major index map of a shape"""
    return np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)


class Emitter:
    def __init__(self, nodes, consts, inputs, outputs, uses):
        self.nodes, self.consts = nodes, consts
        self.inputs, self.outputs, self.uses = inputs, outputs, uses
        self.W = Weights()
        self.g = Graph(self.W.dims)
        self.vals = {}
        self.prod = {n.name: n for n in nodes}

    # -- layout helpers -------------------------------------------------
    def gather_to(self, x, imap, n, c):
        """x's values placed by the index map imap (same logical shape) in a
        new n x c tensor"""
        idx = np.empty(n * c, np.int64)
        idx[imap.ravel()] = x.imap.ravel()
        t = self.g.gather(x.t, self.W.index(idx), n, c)
        return Act(t, imap)

    def as_rows(self, x, c):
        """x with logical shape (..., c) in canonical storage: rows x c"""
        x = self.act(x, dense=False)
        shp = x.shape
        n = int(np.prod(shp[:-1]))
        cm = canon(shp)
        if x.t.c == c and x.t.n == n and np.array_equal(x.imap, cm):
            return x
        flat = x.imap.reshape(n, c)
        # a block of whole rows: a row slice
        if x.t.c == c and flat[0, 0] % c == 0 \
                and np.array_equal(flat, cm.reshape(n, c) + flat[0, 0]):
            return Act(self.g.slice(x.t, 0, int(flat[0, 0]) // c, n), cm)
        # the same channels c0 .. c0 + c - 1 of every row: a channel slice
        c0 = int(flat[0, 0])
        if x.t.n == n and c0 < x.t.c and np.array_equal(
                flat, np.arange(n)[:, None] * x.t.c + c0 + np.arange(c)[None, :]):
            return Act(self.g.slice(x.t, 1, c0, c), cm)
        return self.gather_to(x, cm, n, c)

    def same_layout(self, x, like):
        """x (an Act) in the storage layout of like (an Act or a Pending)"""
        if list(x.imap.shape) != list(like.imap.shape):
            raise Unsupported("operands of different shapes")
        n, c = (like.t.n, like.t.c) if isinstance(like, Act) else (like.n, like.c)
        if x.t.n == n and x.t.c == c and np.array_equal(x.imap, like.imap):
            return x
        return self.gather_to(x, like.imap, n, c)

    def uncrop(self, x, k, s, p, out_hw):
        """x (logical 1 x H x W x C) is often a crop of a canonical H' x W'
        map at its top left (torch-mlir crops so that the sizes divide
        exactly). The kernel never reads the cropped part when the output
        size is the same, so the whole map is used without a copy.
        Returns (Act, H, W)."""
        _, H, Wd, C = x.shape
        t = x.t
        if t.c == C and x.imap.size and x.imap[0, 0, 0, 0] == 0 and Wd > 1 and H > 1:
            wp = (int(x.imap[0, 1, 0, 0]) - int(x.imap[0, 0, 0, 0])) // C
            if wp > 0 and t.n % wp == 0:
                hp = t.n // wp
                full = canon([1, hp, wp, C])
                if hp >= H and wp >= Wd and np.array_equal(full[:, :H, :Wd, :], x.imap) \
                        and [(hp + 2 * p - k) // s + 1, (wp + 2 * p - k) // s + 1] == out_hw:
                    return Act(t, full), hp, wp
        return x, H, Wd

    def chan_vec(self, const, v):
        """the constant as one value per storage channel of v, or None"""
        c = v.t.c if isinstance(v, Act) else v.c
        full = np.broadcast_to(const, v.imap.shape)
        ch = (v.imap % c).ravel()
        vec = np.full(c, np.nan)
        vals = full.ravel()
        vec[ch] = vals
        if not np.allclose(vec[ch], vals, rtol=0, atol=0):
            return None
        vec[np.isnan(vec)] = 0.0
        return vec

    # -- values -----------------------------------------------------------
    def val(self, v):
        if v in self.consts:
            return self.consts[v]
        if v not in self.vals:
            self.emit(self.prod[v])
        return self.vals[v]

    def act(self, v, dense=True):
        """v as an emitted activation. dense: its index map covers its whole
        tensor exactly once (otherwise it is gathered into a new tensor);
        False for operations that read through any index map themselves."""
        x = self.val(v) if isinstance(v, str) else v
        if isinstance(x, ReluIn):
            b = self.act(x.x)
            x = Act(self.g.unary(b.t, 0), b.imap)
        if isinstance(x, Pending):
            x = self.materialize(x)
        elif isinstance(x, np.ndarray):
            return self.const_act(x)
        if dense and not self.is_dense(x):
            shp = x.shape
            c = shp[-1] if shp else 1
            x = self.gather_to(x, canon(shp), int(np.prod(shp)) // c, c)
        return x

    @staticmethod
    def is_dense(x):
        if x.imap.size != x.t.n * x.t.c:
            return False
        return np.array_equal(np.sort(x.imap.ravel()), np.arange(x.imap.size))

    def const_act(self, arr):
        shp = list(arr.shape) if arr.ndim else [1]
        arr = np.asarray(arr, np.float64).reshape(shp)
        c = shp[-1]
        n = int(np.prod(shp[:-1]))
        q, s = self.W.const(arr.ravel(), n, c)
        return Act(self.g.const(q, s, n, c), canon(shp))

    def single_use(self, v):
        return self.uses.get(v, 0) == 1

    # -- pending kernels ----------------------------------------------------
    def materialize(self, p):
        if p.done is not None:
            return Act(p.done.t, p.imap)
        g, W = self.g, self.W
        res = p.res.t if p.res is not None else None
        relu6_done = False
        if p.kind == "conv":
            w = p.w * p.a[:, None, None, None]                 # (O, kh, kw, I)
            b = p.bias * p.a + p.b
            # ReLU6 in the same call (relu 2), unless GELU follows
            relu = 2 if (p.relu6 and not p.gelu) else p.relu
            relu6_done = relu == 2
            t = self._conv_split(p.x, p.h, p.wd, w, b, p.k, p.stride, p.pad, res, relu,
                                 getattr(p, "relu_in", False))
            if p.gelu:
                t = g.unary(t, UN_GELU)
        elif p.kind == "linear":
            w = p.w * p.a[:, None]                               # (M, K)
            b = p.bias * p.a + p.b
            if res is not None or w.shape[1] > K_MAX:
                t = self._conv_split(p.x, p.x.t.n, 1, w[:, None, None, :], b, 1, 1, 0,
                                     res, p.relu)
                if p.gelu:
                    t = g.unary(t, UN_GELU)
            else:
                name = W.qw(w, b)
                mode = LIN_GELU if p.gelu else LIN_RELU if p.relu else LIN_PLAIN
                t = g.linear(p.x.t, name, mode)
        elif p.kind in ("dw", "affine"):
            if p.kind == "dw":
                w = p.w * p.a[:, None]                           # (O, k k)
                b = p.bias * p.a + p.b
                k, stride, pad, groups = p.k, p.stride, p.pad, p.x.t.c
                h, wd = p.h, p.wd
            else:
                w = p.a[:, None]
                b = p.b
                k, stride, pad, groups = 1, 1, 0, p.x.t.c
                h, wd = p.x.t.n, 1
            name = W.qw(w, b)
            fuse = (bool(p.relu) or p.relu6) and res is None   # ReLU(6) in the same call
            relu6_done = fuse and p.relu6
            t, _, _ = g.conv_g(p.x.t, h, wd, name, k, stride, pad, groups,
                               (2 if p.relu6 else 1) if fuse else 0)
            if res is not None:
                t = g.add(t, res)
            if p.relu and not fuse:
                t = g.unary(t, 0)
        elif p.kind == "convt":
            O, k = p.c, p.k
            w = p.w * p.a[:, None, None, None]                   # (O, k, k, I)
            b = p.bias * p.a + p.b
            w2 = w.transpose(1, 2, 0, 3).reshape(k * k * O, -1)   # rows (ky, kx, o)
            name = W.qw(w2, np.tile(b, k * k))
            t, _, _ = g.conv_t(p.x.t, p.h, p.wd, name, k)
            if res is not None:
                t = g.add(t, res)
            if p.relu:
                t = g.unary(t, 0)
        elif p.kind == "ln":
            gn, bn = W.ln(p.a, p.b)
            eps = struct.unpack("<I", struct.pack("<f", p.eps))[0]
            t = g.layernorm(p.x.t, gn, bn, eps)
            if res is not None:
                t = g.add(t, res)
            if p.relu:
                t = g.unary(t, 0)
        else:
            raise Unsupported(f"pending {p.kind}")
        if p.relu6 and not relu6_done:
            t = g.unary(t, UN_RELU6)
        p.done = Act(t, p.imap)
        return Act(t, p.imap)

    def _conv_split(self, x, h, wd, w, b, k, stride, pad, res, relu, relu_in=False):
        """a convolution, cut into input-channel chunks when K is too large:
        chunk 0 has the bias, each later chunk adds the previous result as its
        residual; the ReLU on the last"""
        g, W = self.g, self.W
        cin = w.shape[3]
        # per chunk: K within K_MAX and within one gather job (2048), a
        # multiple of 4 channels so the block can read the range in place
        per = max(1, min(K_MAX, 2048) // (k * k))
        if per >= 4:
            per &= ~3
        if cin <= per:
            name = W.qw(w.reshape(w.shape[0], -1), b)
            t, _, _ = g.conv(x.t, h, wd, name, k, stride=stride, pad=pad,
                             relu=relu, relu_in=int(relu_in), res=res)
            return t
        t = res
        for c0 in range(0, cin, per):
            c1 = min(cin, c0 + per)
            name = W.qw(w[:, :, :, c0:c1].reshape(w.shape[0], -1), b if c0 == 0 else None)
            last = c1 == cin
            # the channel range of x, read in place (no slice copy)
            t, _, _ = g.conv(x.t, h, wd, name, k, stride=stride, pad=pad,
                             relu=relu if last else 0, relu_in=int(relu_in), res=t,
                             chan=(c0, c1 - c0))
        return t

    # -- one node -----------------------------------------------------------
    def emit(self, n):
        op, ins, at = n.op, n.ins, n.attrs
        f = getattr(self, "op_" + op.replace(".", "_"), None)
        if f is None:
            raise Unsupported(f"TOSA operation '{op}' ({n.name}) is not supported")
        self.vals[n.name] = f(n, ins, at)

    def view(self, x, imap, src=None):
        if isinstance(x, Pending):
            if x.done is not None:
                return Act(x.done.t, imap)
            return Pending.view_of(x, imap, x.exclusive and self.single_use(src))
        return Act(x.t, imap)

    def can_fold(self, x, v):
        """x, the value named v, is a pending kernel that this operation may change"""
        return isinstance(x, Pending) and x.exclusive and self.single_use(v) \
            and x.done is None

    def op_transpose(self, n, ins, at):
        x = self.val(ins[0])
        return self.view(x, x.imap.transpose(at["perms"]), ins[0])

    def op_reshape(self, n, ins, at):
        x = self.val(ins[0])
        return self.view(x, x.imap.reshape(n.shape), ins[0])

    def op_resize(self, n, ins, at):
        """nearest-neighbour resizing: an index map, no kernel. TOSA's rule:
        y = o * scale_d + offset, i = floor(y / scale_n), plus 1 when the
        fraction is at least one half, clamped to the input.
        Bilinear resizing with align_corners (y = o (ih - 1) / (oh - 1),
        offset 0) is the engine's interpolation (OP_INTERP, Q8 weights)."""
        x = self.val(ins[0])
        sc = [int(v) for v in self.consts[ins[1]]]
        off = [int(v) for v in self.consts[ins[2]]]
        _, ih, iw, C = x.imap.shape
        _, oh, ow, _ = n.shape
        if "BILINEAR" in str(at.get("mode")):
            corners = (off == [0, 0] and oh > 1 and ow > 1 and ih > 1 and iw > 1
                       and sc[0] * (ih - 1) == sc[1] * (oh - 1)
                       and sc[2] * (iw - 1) == sc[3] * (ow - 1))
            # half-pixel centres: y / n = (o + 1/2) ih / oh - 1/2
            half = (sc[0] * ih == sc[1] * oh and sc[2] * iw == sc[3] * ow
                    and 2 * off[0] == sc[1] - sc[0] and 2 * off[1] == sc[3] - sc[2])
            if not corners and not half:
                raise Unsupported(f"{n.name}: bilinear resize (scale {sc}, offset {off})")
            x = self.as_rows(self.act(ins[0], dense=False), C)
            return Act(self.g.interp(x.t, ih, iw, oh, ow, half=not corners), canon(n.shape))
        if "NEAREST" not in str(at.get("mode")):
            raise Unsupported(f"{n.name}: resize mode {at.get('mode')}")

        def src(o, i, sn, sd, of):
            y = np.arange(o) * sd + of
            i0 = y // sn
            return np.clip(np.where(2 * (y - i0 * sn) >= sn, i0 + 1, i0), 0, i - 1)

        iy = src(oh, ih, sc[0], sc[1], off[0])
        ix = src(ow, iw, sc[2], sc[3], off[1])
        return self.view(x, x.imap[:, iy][:, :, ix], ins[0])

    def op_cast(self, n, ins, at):
        return self.val(ins[0])

    def op_x_alias(self, n, ins, at):
        return self.val(ins[0])

    def op_slice(self, n, ins, at):
        x = self.val(ins[0])
        st = [int(v) for v in self.consts[ins[1]]]
        sz = [int(v) for v in self.consts[ins[2]]]
        return self.view(x, x.imap[tuple(slice(s, s + z) for s, z in zip(st, sz))], ins[0])

    def _conv_common(self, n, ins, at, kind):
        v = self.val(ins[0])
        relu_in = isinstance(v, ReluIn) and kind == "conv"
        x = self.act(v.x if relu_in else ins[0], dense=False)
        pad = at["pad"]
        stride = at["stride"]
        if at.get("dilation", [1, 1]) != [1, 1]:
            raise Unsupported(f"{n.name}: dilation")
        if stride[0] != stride[1]:
            raise Unsupported(f"{n.name}: stride {stride}")
        _, H, Wd, C = x.shape
        w = self.consts[ins[1]]
        k = w.shape[1] if kind == "conv" else w.shape[0]
        if (w.shape[1] if kind == "conv" else w.shape[0]) != (w.shape[2] if kind == "conv" else w.shape[1]):
            raise Unsupported(f"{n.name}: kernel is not square")
        p, s = pad[0], stride[0]
        if pad[2] != p or pad[1] > p or pad[3] > p:
            # Asymmetric padding (TensorFlow's "same" for stride 2: 0 before,
            # 1 after) as symmetric padding p = max(pad) with a larger
            # kernel k' = k + 2p - before - after; the original taps sit at
            # offset p - before, the others are zero. Output row y reads
            # rows s y - p + j, so the same rows as before, and the output
            # size is the same.
            pt, pb, pl, pr = pad
            p = max(pad)
            ky, kx = k + 2 * p - pt - pb, k + 2 * p - pl - pr
            if ky != kx:
                raise Unsupported(f"{n.name}: padding {pad}")
            oy, ox = p - pt, p - pl
            if kind == "conv":                                  # (O, kh, kw, I)
                w2 = np.zeros((w.shape[0], ky, ky, w.shape[3]))
                w2[:, oy:oy + k, ox:ox + k, :] = w
            else:                                               # (kh, kw, C, M)
                w2 = np.zeros((ky, ky, w.shape[2], w.shape[3]))
                w2[oy:oy + k, ox:ox + k] = w
            w, k = w2, ky
        x, H, Wd = self.uncrop(x, k, s, p, n.shape[1:3])
        oh, ow = (H + 2 * p - k) // s + 1, (Wd + 2 * p - k) // s + 1
        if [oh, ow] != n.shape[1:3]:
            raise Unsupported(f"{n.name}: padding {pad} gives {n.shape[1:3]}, not {[oh, ow]}")
        x = self.as_rows(x, C)
        bias = self.consts[ins[2]] if ins[2] in self.consts else None
        if kind == "conv":
            O = w.shape[0]
            bias = np.zeros(O) if bias is None else np.broadcast_to(bias, (O,)).astype(np.float64)
            return Pending("conv", x, oh * ow, O, canon(n.shape), w=w.astype(np.float64),
                           bias=bias, k=k, stride=s, pad=p, h=H, wd=Wd, relu_in=relu_in)
        # depthwise: weight (kh, kw, C, M), output channel c M + m
        M = w.shape[3]
        O = C * M
        wr = w.transpose(2, 3, 0, 1).reshape(O, k * k)
        bias = np.zeros(O) if bias is None else np.broadcast_to(bias, (O,)).astype(np.float64)
        if M != 1:
            raise Unsupported(f"{n.name}: depthwise channel multiplier {M}")
        return Pending("dw", x, oh * ow, O, canon(n.shape), w=wr.astype(np.float64),
                       bias=bias, k=k, stride=s, pad=p, h=H, wd=Wd)

    def op_conv2d(self, n, ins, at):
        return self._conv_common(n, ins, at, "conv")

    def op_depthwise_conv2d(self, n, ins, at):
        return self._conv_common(n, ins, at, "dw")

    def op_matmul(self, n, ins, at):
        a, b = ins[0], ins[1]
        if b not in self.consts:
            raise Unsupported(f"{n.name}: matmul of two activations outside an attention")
        B = self.consts[b]
        if B.shape[0] != 1:
            raise Unsupported(f"{n.name}: batched matmul")
        K, M = B.shape[1], B.shape[2]
        x = self.as_rows(self.act(a, dense=False), K)
        return Pending("linear", x, x.t.n, M, canon(n.shape), w=B[0].T.astype(np.float64),
                       bias=np.zeros(M))

    def _affine(self, n, ins, kind):
        """add, sub, mul with one constant operand"""
        ca = ins[0] in self.consts
        cb = ins[1] in self.consts
        if ca == cb:
            return None
        cv, xv = (ins[0], ins[1]) if ca else (ins[1], ins[0])
        x = self.val(xv)
        const = self.consts[cv]
        if isinstance(x, Pending) and (x.res is not None or x.relu or x.relu6
                                       or not self.can_fold(x, xv)):
            x = self.materialize(x)
        if isinstance(x, Act):
            vec = self.chan_vec(const, x)
            if vec is None and kind in ("mul", "sub"):
                return self._mixed(n, [xv, cv] if cb else [cv, xv],
                                   BIN_MUL if kind == "mul" else BIN_SUB)
            if vec is None:
                # a full constant tensor: CONST and ADD
                cstore = np.zeros(x.t.n * x.t.c)
                cstore[x.imap.ravel()] = np.broadcast_to(const, x.imap.shape).ravel() \
                    * (-1.0 if (kind == "sub" and cb) else 1.0)
                q, s = self.W.const(cstore, x.t.n, x.t.c)
                ct = self.g.const(q, s, x.t.n, x.t.c)
                xt = x.t
                if kind == "sub" and ca:          # c - x
                    raise Unsupported(f"{n.name}: constant minus tensor")
                return Act(self.g.add(xt, ct), x.imap)
            x = Pending("affine", x, x.t.n, x.t.c, x.imap)
        else:
            vec = self.chan_vec(const, x)
            if vec is None:
                self.vals[xv] = self.materialize(x)
                if kind in ("mul", "sub"):
                    return self._mixed(n, [xv, cv] if cb else [cv, xv],
                                       BIN_MUL if kind == "mul" else BIN_SUB)
                return self._affine_act_full(n, self.vals[xv], const, kind, ca, cb)
        if kind == "mul":
            x.a, x.b = x.a * vec, x.b * vec
        elif kind == "add":
            x.b = x.b + vec
        elif kind == "sub" and cb:
            x.b = x.b - vec
        else:                                 # c - x
            x.a, x.b = -x.a, vec - x.b
        return x

    def _affine_act_full(self, n, x, const, kind, ca, cb):
        if kind != "add":
            raise Unsupported(f"{n.name}: {kind} with a constant tensor")
        cstore = np.zeros(x.t.n * x.t.c)
        cstore[x.imap.ravel()] = np.broadcast_to(const, x.imap.shape).ravel()
        q, s = self.W.const(cstore, x.t.n, x.t.c)
        return Act(self.g.add(x.t, self.g.const(q, s, x.t.n, x.t.c)), x.imap)

    def broadcast_to(self, b, a):
        """b (an Act whose logical shape broadcasts to a's) as a tensor for
        dav2_binary next to a: a's layout, one row (per channel) or one column
        (per row)"""
        fb = np.broadcast_to(b.imap, a.imap.shape)
        n, c = a.t.n, a.t.c
        row, ch = (a.imap // c).ravel(), (a.imap % c).ravel()
        vals = fb.ravel()
        if list(b.imap.shape) == list(a.imap.shape):
            return self.same_layout(b, a).t
        per_ch = np.full(c, -1, np.int64)
        per_ch[ch] = vals
        if np.array_equal(per_ch[ch], vals) and (per_ch >= 0).all():
            if b.t.n == 1 and b.t.c == c and np.array_equal(per_ch, np.arange(c)):
                return b.t
            return self.g.gather(b.t, self.W.index(per_ch), 1, c)
        per_row = np.full(n, -1, np.int64)
        per_row[row] = vals
        if np.array_equal(per_row[row], vals) and (per_row >= 0).all():
            return self.g.gather(b.t, self.W.index(per_row), n, 1)
        idx = np.empty(n * c, np.int64)
        idx[a.imap.ravel()] = vals
        return self.g.gather(b.t, self.W.index(idx), n, c)

    def binary(self, n, ins, op):
        a, b = self.act(ins[0]), self.act(ins[1])
        if a.imap.size >= b.imap.size:
            return Act(self.g.binary(a.t, self.broadcast_to(b, a), op), a.imap)
        if op == BIN_SUB:
            # expand a to b's shape first, so that the order stays a - b
            full = Act(a.t, np.broadcast_to(a.imap, b.imap.shape))
            af = self.gather_to(full, b.imap, b.t.n, b.t.c) if not (
                b.imap.size == full.imap.size) else self.same_layout(full, b)
            return Act(self.g.binary(af.t, b.t, op), b.imap)
        return Act(self.g.binary(b.t, self.broadcast_to(a, b), op), b.imap)

    def _mixed(self, n, ins, op):
        """an operation of an activation and a constant tensor that is not
        per channel: the constant as a CONST tensor, then BINARY"""
        c_first = ins[0] in self.consts
        cv = self.consts[ins[0] if c_first else ins[1]]
        x = self.act(ins[1] if c_first else ins[0])
        shp = np.broadcast_shapes(cv.shape, tuple(x.imap.shape))
        if list(shp) != list(x.imap.shape):
            raise Unsupported(f"{n.name}: a constant larger than the activation")
        cstore = np.zeros(x.t.n * x.t.c)
        cstore[x.imap.ravel()] = np.broadcast_to(cv, x.imap.shape).ravel()
        q, s = self.W.const(cstore, x.t.n, x.t.c)
        ct = self.g.const(q, s, x.t.n, x.t.c)
        if c_first and op == BIN_SUB:
            return Act(self.g.binary(ct, x.t, op), x.imap)
        return Act(self.g.binary(x.t, ct, op), x.imap)

    def op_mul(self, n, ins, at):
        r = self._affine(n, ins, "mul")
        if r is None:
            return self.binary(n, ins, BIN_MUL)
        return r

    def op_sub(self, n, ins, at):
        r = self._affine(n, ins, "sub")
        if r is None:
            return self.binary(n, ins, BIN_SUB)
        return r

    def op_gather(self, n, ins, at):
        """gather with constant indices: a view"""
        x = self.val(ins[0])
        if ins[1] not in self.consts:
            raise Unsupported(f"{n.name}: gather with computed indices")
        idx = np.asarray(self.consts[ins[1]], np.int64)
        m = x.imap
        out = np.stack([m[i][idx[i]] for i in range(m.shape[0])])
        return self.view(x, out, ins[0])

    def op_transpose_conv2d(self, n, ins, at):
        x = self.act(ins[0], dense=False)
        w = self.consts[ins[1]]                     # (O, kh, kw, I)
        O, kh, kw, I = w.shape
        s = at["stride"]
        if kh != kw or s[0] != s[1] or s[0] != kh or any(at.get("out_pad", [0])):
            raise Unsupported(f"{n.name}: transposed convolution with kernel {kh} x {kw}, "
                              f"stride {s}; only kernel = stride without padding")
        _, H, Wd, C = x.shape
        x = self.as_rows(x, C)
        bias = self.consts[ins[2]] if ins[2] in self.consts else np.zeros(O)
        return Pending("convt", x, H * Wd * kh * kh, O, canon(n.shape),
                       w=w.astype(np.float64), bias=np.broadcast_to(bias, (O,)).astype(np.float64),
                       k=kh, h=H, wd=Wd)

    def op_add(self, n, ins, at):
        r = self._affine(n, ins, "add")
        if r is not None:
            return r
        a, b = self.val(ins[0]), self.val(ins[1])
        # a residual add fused into a convolution or linear layer
        for p, pv, o in ((a, ins[0], b), (b, ins[1], a)):
            if self.can_fold(p, pv) and p.kind in ("conv", "linear") and p.res is None \
                    and not p.relu and not p.relu6:
                p.res = self.same_layout(self.act(o), p)
                return p
        a, b = self.act(a), self.act(b)
        if list(a.imap.shape) != list(b.imap.shape):
            return self.binary(n, ins, BIN_ADD)
        b = self.same_layout(b, a)
        return Act(self.g.add(a.t, b.t), a.imap)

    def op_clamp(self, n, ins, at):
        lo, hi = float(at["min_val"]), float(at["max_val"])
        if lo != 0.0 or not (hi >= BIG or abs(hi - 6.0) < 1e-6):
            raise Unsupported(f"{n.name}: clamp({lo}, {hi})")
        x = self.val(ins[0])
        if self.can_fold(x, ins[0]) and not x.relu and not x.relu6:
            if hi >= BIG:
                x.relu = True
            else:
                x.relu6 = True
            return x
        if hi >= BIG and self.single_use(n.name):
            users = [m for m in self.nodes if n.name in m.ins]
            if len(users) == 1 and users[0].op == "conv2d" and users[0].ins[0] == n.name:
                return ReluIn(self.act(x))
        x = self.act(x)
        return Act(self.g.unary(x.t, 0 if hi >= BIG else UN_RELU6), x.imap)

    def _unary(self, x, fn):
        x = self.act(x)
        return Act(self.g.unary(x.t, fn), x.imap)

    def op_sigmoid(self, n, ins, at):
        return self._unary(ins[0], UN_SIGMOID)

    def op_tanh(self, n, ins, at):
        return self._unary(ins[0], UN_TANH)

    def op_x_unary(self, n, ins, at):
        x = self.val(ins[0])
        if at["fn"] == UN_GELU and self.can_fold(x, ins[0]) and x.kind in ("linear", "conv") \
                and x.res is None and not x.relu and not x.relu6 and not x.gelu:
            x.gelu = True                 # LINEAR with GELU: the table in the job
            return x
        return self._unary(ins[0], at["fn"])

    def op_x_softmax(self, n, ins, at):
        x = self.act(ins[0], dense=False)
        shp = x.shape
        ax = at["axis"]
        if ax != len(shp) - 1:
            perm = [i for i in range(len(shp)) if i != ax] + [ax]
            xv = Act(x.t, x.imap.transpose(perm))
            xr = self.as_rows(xv, shp[ax])
            t = self.g.softmax(xr.t)
            inv = np.argsort(perm)
            return Act(t, xr.imap.transpose(inv))
        xr = self.as_rows(x, shp[-1])
        return Act(self.g.softmax(xr.t), xr.imap)

    def op_x_layernorm(self, n, ins, at):
        x = self.act(ins[0], dense=False)
        xr = self.as_rows(x, x.shape[-1])
        return Pending("ln", xr, xr.t.n, xr.t.c, xr.imap, eps=float(at["eps"]))

    def op_x_mean(self, n, ins, at):
        x = self.act(ins[0], dense=False)
        shp = x.shape
        axes = [a % len(shp) for a in at["axes"]]
        keep = [i for i in range(len(shp)) if i not in axes]
        perm = axes + keep
        nr = int(np.prod([shp[a] for a in axes]))
        c = int(np.prod([shp[a] for a in keep])) if keep else 1
        xv = Act(x.t, x.imap.transpose(perm).reshape(nr, c))
        cm = canon([nr, c])
        if not (x.t.n == nr and x.t.c == c and np.array_equal(xv.imap, cm)):
            xv = self.gather_to(xv, cm, nr, c)
        t = self.g.avgpool_global(xv.t)
        return Act(t, canon(n.shape))

    def op_reduce_sum(self, n, ins, at):
        raise Unsupported(f"{n.name}: reduce_sum outside a mean, softmax or LayerNorm")

    def op_max_pool2d(self, n, ins, at):
        x = self.act(ins[0], dense=False)
        _, H, Wd, C = x.shape
        k, s, pad = at["kernel"], at["stride"], at["pad"]
        if k[0] != k[1] or s[0] != s[1]:
            raise Unsupported(f"{n.name}: kernel {k}, stride {s}")
        p = pad[0]
        if pad[2] != p or pad[1] > p or pad[3] > p:
            raise Unsupported(f"{n.name}: padding {pad}")
        x, H, Wd = self.uncrop(x, k[0], s[0], p, n.shape[1:3])
        oh, ow = (H + 2 * p - k[0]) // s[0] + 1, (Wd + 2 * p - k[0]) // s[0] + 1
        if [oh, ow] != n.shape[1:3]:
            raise Unsupported(f"{n.name}: padding {pad}")
        x = self.as_rows(x, C)
        t, _, _ = self.g.maxpool(x.t, H, Wd, k[0], s[0], p)
        return Act(t, canon(n.shape))

    def op_avg_pool2d(self, n, ins, at):
        x = self.act(ins[0], dense=False)
        _, H, Wd, C = x.shape
        k, s, pad = at["kernel"], at["stride"], at["pad"]
        if any(pad):
            raise Unsupported(f"{n.name}: average pooling with padding")
        if [k[0], k[1]] == [H, Wd]:
            x = self.as_rows(x, C)
            return Act(self.g.avgpool_global(x.t), canon(n.shape))
        if k[0] != k[1] or s[0] != s[1]:
            raise Unsupported(f"{n.name}: kernel {k}, stride {s}")
        # a k x k average as a depthwise convolution with weights 1 / k^2
        x = self.as_rows(x, C)
        w = np.full((C, k[0] * k[0]), 1.0 / (k[0] * k[0]))
        name = self.W.qw(w, None)
        t, oh, ow = self.g.conv_g(x.t, H, Wd, name, k[0], s[0], 0, C)
        return Act(t, canon(n.shape))

    def op_concat(self, n, ins, at):
        parts = [self.act(v) for v in ins]
        ax = at["axis"]
        cur = parts[0]
        for nxt in parts[1:]:
            a, b = cur, nxt
            if a.t.n == b.t.n:
                C = a.t.c + b.t.c
                am = (a.imap // a.t.c) * C + a.imap % a.t.c
                bm = (b.imap // b.t.c) * C + a.t.c + b.imap % b.t.c
                t = self.g.concat(a.t, b.t, 1)
            elif a.t.c == b.t.c:
                am = a.imap
                bm = b.imap + a.t.n * a.t.c
                t = self.g.concat(a.t, b.t, 0)
            else:
                b = self.as_rows(b, b.shape[-1])
                a = self.as_rows(a, a.shape[-1])
                if a.t.c != b.t.c:
                    raise Unsupported(f"{n.name}: concat of incompatible layouts")
                am, bm = a.imap, b.imap + a.t.n * a.t.c
                t = self.g.concat(a.t, b.t, 0)
            cur = Act(t, np.concatenate([am, bm], axis=ax))
        return cur

    def op_x_attention(self, n, ins, at):
        q, k, v = (self.act(x, dense=False) for x in ins)

        def hnd(x):
            s = [d for d in x.shape]
            while len(s) > 3 and s[0] == 1:
                s = s[1:]
            if len(s) != 3:
                raise Unsupported(f"{n.name}: attention operand of shape {x.shape}")
            return x.imap.reshape(s)

        qm, km, vm = hnd(q), hnd(k), hnd(v)
        H, N, D = qm.shape
        C = H * D
        t = q.t
        exp = (np.arange(N)[None, :, None] * 3 * C + np.arange(H)[:, None, None] * D
               + np.arange(D)[None, None, :])
        ok = (k.t is t and v.t is t and t.c == 3 * C and t.n == N
              and np.array_equal(qm, exp) and np.array_equal(km, exp + C)
              and np.array_equal(vm, exp + 2 * C))
        if not ok:
            raise Unsupported(f"{n.name}: q, k and v are not one N x 3C tensor "
                              f"in [q | k | v] x heads layout")
        ms = dav2_blob_int.mant_shift(np.array([at["scale"]], np.float32))[0]
        out = self.g.attn_mh(t, H, int(ms[0]), int(ms[1]))
        omap = (np.arange(H)[:, None, None] * D + np.arange(N)[None, :, None] * C
                + np.arange(D)[None, None, :])
        return Act(out, omap.reshape(n.shape))


def compile_tosa(text, out_dir, verbose=True):
    """TOSA text -> out_dir/weights.bin, out_dir/graph.bin. Returns the Graph."""
    inputs, nodes, consts, outputs = read_tosa(text)
    if len(inputs) != 1:
        raise Unsupported(f"the model has {len(inputs)} inputs; one image is supported")
    nodes = fold_constants(nodes, consts)
    rz = Raiser(nodes, consts)
    rz.input_shapes = {nm: s for nm, s in inputs}
    rz.run()

    # uses, counted over the nodes the output needs
    prod = {n.name: n for n in nodes}
    live, stack = set(), list(outputs)
    while stack:
        v = stack.pop()
        if v in live or v not in prod:
            continue
        live.add(v)
        stack.extend(prod[v].ins)
    uses = {}
    for n in nodes:
        if n.name in live:
            for i in set(n.ins):
                uses[i] = uses.get(i, 0) + 1
    for o in outputs:
        uses[o] = uses.get(o, 0) + 1

    em = Emitter(nodes, consts, inputs, outputs, uses)
    in_name, in_shape = inputs[0]
    if len(in_shape) != 4 or in_shape[0] != 1 or in_shape[1] != 3 or in_shape[2] != in_shape[3]:
        raise Unsupported(f"input shape {in_shape}; expected 1 x 3 x S x S")
    size = in_shape[2]
    img = em.g.image(size)
    # the image is stored channel-last (S S rows x 3): NCHW logical
    em.vals[in_name] = Act(img, canon([1, size, size, 3]).transpose(0, 3, 1, 2))

    # the live nodes in program order (TOSA's order is topological): each
    # input then exists already, so the recursion in val() stays shallow
    for n in nodes:
        if n.name in live and n.name not in em.vals and n.name not in consts:
            em.val(n.name)
    if len(outputs) == 1:
        out = em.act(outputs[0])
        shp = out.shape
        c = shp[-1] if shp else 1
        if not np.array_equal(out.imap.ravel(), np.arange(out.t.n * out.t.c)):
            out = em.as_rows(out, c)
        # else: the storage is already in the output's order; the runner
        # reads the values as one vector, so the row length does not matter
    else:
        # several outputs: each flattened, joined in order as one column
        out = None
        for o in outputs:
            a = em.act(o, dense=False)
            a = em.as_rows(Act(a.t, a.imap.reshape(-1, 1)), 1)
            out = a if out is None else Act(em.g.concat(out.t, a.t, 0), None)
        shp = [out.t.n]
    em.g.output = out.t

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = em.W.serialize()
    (out_dir / "weights.bin").write_bytes(blob)
    raw, plan_bytes = em.g.serialize()
    (out_dir / "graph.bin").write_bytes(raw)
    if verbose:
        from dav2_graph import OP_NAMES
        counts = {}
        for o in em.g.ops:
            counts[OP_NAMES[o["code"]]] = counts.get(OP_NAMES[o["code"]], 0) + 1
        print(f"wrote {out_dir}/weights.bin ({len(blob) / 1e6:.2f} MB) and graph.bin: "
              f"{len(em.g.ops)} operations {counts}, activation region "
              f"{plan_bytes / 1e6:.2f} MB, output {list(shp)}")
    return em.g


def compile_model(model, size, out_dir, verbose=True):
    """PyTorch module (1 x 3 x size x size input) -> TOSA -> weights.bin, graph.bin"""
    text = export_tosa(model, size)
    (Path(out_dir)).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "model.tosa.mlir").write_text(text)
    return compile_tosa(text, out_dir, verbose)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="TOSA MLIR text file, or an ONNX file")
    ap.add_argument("out_dir")
    ap.add_argument("--size", type=int, help="ONNX: input size S (1 x 3 x S x S)")
    args = ap.parse_args()
    if args.model.endswith(".onnx"):
        text = onnx_to_tosa(args.model, args.size)
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.out_dir) / "model.tosa.mlir").write_text(text)
    else:
        text = Path(args.model).read_text()
    compile_tosa(text, args.out_dir)


if __name__ == "__main__":
    sys.exit(main())
