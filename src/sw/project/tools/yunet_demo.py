# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2026 RVLab Student Project
"""YuNet face detection (OpenCV Zoo) through the graph compiler.

The model: face_detection_yunet_2023mar.onnx from
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

Steps:
  compile   ONNX -> TOSA -> build/yunet/weights.bin, graph.bin
            (dav2_graph_tosa.py, input fixed to S x S)
  input     a photograph -> S x S BGR, values 0..255 as OpenCV gives them,
            the image scaled to fit and padded at the right and bottom
            -> build/yunet/<name>.dav2img
  reference onnxruntime on the same S x S input
  run       dav2_host and dav2_host_emu on the graph (or --result: a .npy or
            .bin written by the board, dav2_run_fpga.py --graph)
  decode    scores, boxes and landmarks as OpenCV's FaceDetectorYN does,
            score threshold and non-maximum suppression
  show      the reference and the engine's faces side by side (a .png)

The graph's single output is the model's 12 outputs flattened and joined:
cls 8/16/32, obj 8/16/32, bbox 8/16/32, kps 8/16/32.

Usage (torch-mlir, onnx, onnxruntime and opencv-python needed):
    python src/sw/project/tools/yunet_demo.py --onnx yunet.onnx --image face.jpg
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
import dav2_image  # noqa: E402

STRIDES = (8, 16, 32)
Q_SCALE = 1.0 / 32      # 255 * 32 = 8160 <= 8191: every pixel value is exact


def prepare(path, size):
    """photo -> (S x S x 3 float BGR 0..255, factor from S-pixels to photo pixels, photo)"""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    f = size / max(img.shape[:2])
    h, w = round(img.shape[0] * f), round(img.shape[1] * f)
    x = np.zeros((size, size, 3), np.float32)
    x[:h, :w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return x, 1.0 / f, img


def split(flat, size):
    """the joined output -> {name: array (anchors x k)}"""
    out, pos = {}, 0
    for name, k in (("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)):
        for s in STRIDES:
            n = (size // s) ** 2
            out[f"{name}_{s}"] = flat[pos:pos + n * k].reshape(n, k)
            pos += n * k
    if pos != flat.size:
        raise SystemExit(f"output has {flat.size} values, expected {pos}")
    return out


def decode(o, size, score_thr, nms_thr):
    """OpenCV FaceDetectorYN (2023mar): rows of x, y, w, h, 5 landmarks (x, y), score"""
    import cv2
    faces = []
    for s in STRIDES:
        cols = size // s
        idx = np.arange(cols * cols)
        r, c = idx // cols, idx % cols
        cls = np.clip(o[f"cls_{s}"][:, 0], 0, 1)
        obj = np.clip(o[f"obj_{s}"][:, 0], 0, 1)
        score = np.sqrt(cls * obj)
        b, k = o[f"bbox_{s}"], o[f"kps_{s}"]
        cx, cy = (c + b[:, 0]) * s, (r + b[:, 1]) * s
        w, h = np.exp(b[:, 2]) * s, np.exp(b[:, 3]) * s
        lm = np.empty((idx.size, 10))
        lm[:, 0::2] = (k[:, 0::2] + c[:, None]) * s
        lm[:, 1::2] = (k[:, 1::2] + r[:, None]) * s
        faces.append(np.column_stack([cx - w / 2, cy - h / 2, w, h, lm, score]))
    faces = np.concatenate(faces)
    faces = faces[faces[:, -1] >= score_thr]
    if not len(faces):
        return faces
    keep = cv2.dnn.NMSBoxes(faces[:, :4].tolist(), faces[:, -1].tolist(), score_thr, nms_thr)
    return faces[np.array(keep).ravel()]


def draw(img, faces, factor, title):
    import cv2
    out = img.copy()
    for f in faces:
        x, y, w, h = (f[:4] * factor).round().astype(int)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        for j in range(5):
            cv2.circle(out, tuple((f[4 + 2 * j:6 + 2 * j] * factor).round().astype(int)), 2,
                       (0, 0, 255), -1)
        cv2.putText(out, f"{f[-1]:.2f}", (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1)
    cv2.putText(out, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--onnx", required=True, help="face_detection_yunet_2023mar.onnx")
    ap.add_argument("--image", required=True)
    ap.add_argument("--size", type=int, default=320, help="input S x S, a multiple of 32")
    ap.add_argument("--out", default="build/yunet")
    ap.add_argument("--result", help="the engine's output from the board (.npy or .bin "
                    "of float32) instead of running the host builds")
    ap.add_argument("--score", type=float, default=0.6,
                    help="score threshold (OpenCV's default 0.9 is for larger inputs)")
    ap.add_argument("--nms", type=float, default=0.3)
    ap.add_argument("--no-compile", action="store_true", help="reuse weights.bin, graph.bin")
    args = ap.parse_args()
    if args.size % 32:
        raise SystemExit("--size must be a multiple of 32")
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    S = args.size

    if not args.no_compile:
        from dav2_graph_tosa import compile_tosa, onnx_to_tosa
        text = onnx_to_tosa(args.onnx, S)
        (out / "model.tosa.mlir").write_text(text)
        compile_tosa(text, out)

    x, factor, img = prepare(args.image, S)
    q = np.rint(x / Q_SCALE).astype(np.int16)
    stem = Path(args.image).stem
    inp = out / f"{stem}.dav2img"
    inp.write_bytes(dav2_image.pack(q, Q_SCALE))

    import onnxruntime as ort
    import onnx
    m = onnx.load(args.onnx)
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value = dims[3].dim_value = S
    del m.graph.value_info[:]
    for o in m.graph.output:
        o.type.tensor_type.ClearField("shape")
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    res = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})
    ref = dict(zip(names, res))
    order = [f"{n}_{s}" for n in ("cls", "obj", "bbox", "kps") for s in STRIDES]
    ref_flat = np.concatenate([ref[n].ravel() for n in order]).astype(np.float64)

    runs = {}
    if args.result:
        p = Path(args.result)
        runs["FPGA"] = np.load(p).ravel() if p.suffix == ".npy" else np.fromfile(p, np.float32)
    else:
        for build in ("dav2_host", "dav2_host_emu"):
            o = out / f"{stem}_{build}.bin"
            r = subprocess.run([str(REPO / "src/sw/project/host" / build), str(out / "weights.bin"),
                                str(inp), str(o)],
                               env={"DAV2_GRAPH": str(out / "graph.bin"), "PATH": "/usr/bin:/bin"},
                               capture_output=True, text=True)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-2000:])
                raise SystemExit(f"{build} failed")
            runs[build] = np.fromfile(o, np.float32)
        same = np.array_equal(runs["dav2_host"], runs["dav2_host_emu"])
        print(f"CPU vs emulator: {'bit-identical' if same else 'DIFFERENT'}")

    import cv2
    ref_faces = decode(split(ref_flat, S), S, args.score, args.nms)
    panels = [draw(img, ref_faces, factor, "onnxruntime")]
    print(f"onnxruntime: {len(ref_faces)} faces")
    for name, a in runs.items():
        a = a.astype(np.float64)
        o = split(a, S)
        for n in order:
            rr = ref[n].ravel()
            cor = f"correlation {np.corrcoef(o[n].ravel(), rr)[0, 1]:.5f}" if rr.std() > 1e-6 \
                else "reference constant"
            print(f"  {n:8s} {cor}, largest error {np.abs(o[n].ravel() - rr).max():.4f}")
        faces = decode(o, S, args.score, args.nms)
        print(f"{name}: {len(faces)} faces")
        for f in faces:
            d = np.abs(ref_faces[:, :4] - f[:4]).sum(1) if len(ref_faces) else [np.inf]
            j = int(np.argmin(d))
            near = f"nearest reference face: box difference {d[j]:.1f} px, score " \
                   f"{ref_faces[j, -1]:.3f}" if len(ref_faces) else ""
            print(f"  box {np.round(f[:4] * factor).astype(int).tolist()} score {f[-1]:.3f}; {near}")
        panels.append(draw(img, faces, factor, name))
        if name == "dav2_host":
            break       # the emulator's output is the same, or reported above
    png = out / f"{stem}_faces.png"
    cv2.imwrite(str(png), np.concatenate(panels, axis=1))
    print(f"wrote {png}")


if __name__ == "__main__":
    sys.exit(main())
