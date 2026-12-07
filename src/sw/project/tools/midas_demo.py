# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2026 RVLab Student Project
"""MiDaS v2.1 Small (intel-isl/MiDaS, torch.hub) through the graph compiler.

Steps:
  compile   PyTorch -> TOSA -> build/midas/weights.bin, graph.bin (256 x 256)
  input     a photograph -> 256 x 256, ImageNet normalisation, as MiDaS's
            own small transform (dav2_image.py) -> build/midas/<name>.dav2img
  reference PyTorch on exactly the quantised input, in float64
  run       dav2_host and dav2_host_emu on the graph (or --result: the
            board's .npy from dav2_run_fpga.py --graph)
  show      the PyTorch and the engine's inverse depth side by side (.png)

Usage (torch, torch-mlir, timm and the network for torch.hub):
    python src/sw/project/tools/midas_demo.py --image photo.jpg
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

SIZE = 256


def load_model():
    import torch
    return torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).eval()


def to_png(a):
    a = (a - a.min()) / max(float(a.max() - a.min()), 1e-12)
    return (a * 255.0 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="build/midas")
    ap.add_argument("--result", help="the board's output (.npy) instead of the host builds")
    ap.add_argument("--no-compile", action="store_true", help="reuse weights.bin, graph.bin")
    args = ap.parse_args()
    import torch
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    model = load_model()
    if not args.no_compile:
        from dav2_graph_tosa import compile_model
        compile_model(model, SIZE, out)

    q, scale = dav2_image.from_file(args.image, SIZE)
    stem = Path(args.image).stem
    inp = out / f"{stem}.dav2img"
    inp.write_bytes(dav2_image.pack(q, scale))
    x = torch.from_numpy((q.astype(np.float64) * np.float32(scale)).transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        ref = model.double()(x).numpy().reshape(SIZE, SIZE)

    runs = {}
    if args.result:
        runs["FPGA"] = np.load(args.result).reshape(SIZE, SIZE)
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
            runs[build] = np.fromfile(o, np.float32).reshape(SIZE, SIZE)
        same = np.array_equal(runs["dav2_host"], runs["dav2_host_emu"])
        print(f"CPU vs emulator: {'bit-identical' if same else 'DIFFERENT'}")
        del runs["dav2_host_emu"]

    from PIL import Image
    panels = [to_png(ref)]
    for name, a in runs.items():
        r = float(np.corrcoef(a.ravel(), ref.ravel())[0, 1])
        err = float(np.abs(a - ref).max() / np.abs(ref).max())
        print(f"{name}: correlation with PyTorch {r:.6f}, largest error {err:.4f} of the largest value")
        panels.append(to_png(a))
    png = out / f"{stem}_depth.png"
    Image.fromarray(np.concatenate(panels, axis=1)).save(png)
    print(f"wrote {png} (left PyTorch, right {', '.join(runs)})")


if __name__ == "__main__":
    sys.exit(main())
