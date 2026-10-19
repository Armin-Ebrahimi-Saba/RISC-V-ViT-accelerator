# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2026 RVLab Student Project
"""Test the general graph compiler on models that are not DAv2.

Three small models with random weights (fixed seeds, so the test needs no
download):
  resnet     convolution, BatchNorm, ReLU, max pooling, residual blocks
             with a strided 1 x 1 shortcut, global average pooling, linear
  mobilenet  depthwise convolutions, ReLU6, hard-swish, SiLU, sigmoid,
             tanh, a channel concat, 2 x 2 average pooling, a linear layer
             whose K is split
  vit        patch convolution, class token, position embedding,
             LayerNorm, multi-head attention, GELU MLP, softmax output
  unet       explicit padding, transposed convolution, bilinear resizing,
             a sigmoid gate, a difference of two activations
mobilenet also has a squeeze-and-excite block (a per-channel product of
two activations).

Steps:
  1. compile it with dav2_graph_tosa.compile_model (torch-mlir to TOSA)
  2. make the input from a photograph (dav2_image.py's preprocessing)
  3. run PyTorch on exactly the dequantised input, in float64
  4. run the host build (CPU kernels) and the emulator build (accelerator
     model) on the graph
  5. check: both builds bit-identical, and close to PyTorch

Usage (from the repository root, with make -C src/sw/project/host
dav2_host dav2_host_emu done; needs torch-mlir):
    python src/sw/project/tools/dav2_graph_test.py [--size 64] [--out DIR]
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


def tiny_resnet(n_classes=100, seed=1):
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(cout)
            self.down = None
            if stride != 1 or cin != cout:
                self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                          nn.BatchNorm2d(cout))

        def forward(self, x):
            o = torch.relu(self.bn1(self.conv1(x)))
            o = self.bn2(self.conv2(o))
            i = x if self.down is None else self.down(x)
            return torch.relu(o + i)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False),
                                      nn.BatchNorm2d(32), nn.ReLU())
            self.pool = nn.MaxPool2d(3, 2, 1)
            self.layer1 = Block(32, 32, 1)
            self.layer2 = Block(32, 64, 2)
            self.layer3 = Block(64, 128, 2)
            self.avg = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(128, n_classes)

        def forward(self, x):
            x = self.pool(self.stem(x))
            x = self.layer3(self.layer2(self.layer1(x)))
            return self.fc(torch.flatten(self.avg(x), 1))

    torch.manual_seed(seed)
    m = Net()
    _random_bn(m)
    return m.eval()


def mobile_net(n_classes=10, seed=2):
    """depthwise convolutions, ReLU6, hard-swish, SiLU, sigmoid, a channel
    concat, 2 x 2 average pooling and a linear layer with K = 2560 (split)"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False),
                                      nn.BatchNorm2d(16), nn.ReLU6())
            self.dw = nn.Sequential(nn.Conv2d(16, 16, 3, 1, 1, groups=16, bias=False),
                                    nn.BatchNorm2d(16), nn.Hardswish())
            self.pw = nn.Sequential(nn.Conv2d(16, 24, 1, bias=False), nn.BatchNorm2d(24))
            self.branch = nn.Conv2d(16, 8, 3, 1, 1)
            self.dw2 = nn.Sequential(nn.Conv2d(32, 32, 3, 2, 1, groups=32, bias=False),
                                     nn.BatchNorm2d(32), nn.SiLU())
            self.se1 = nn.Conv2d(32, 8, 1)
            self.se2 = nn.Conv2d(8, 32, 1)
            self.pool = nn.AvgPool2d(2)
            self.fc1 = nn.Linear(32 * 8 * 8 // 4 * 5, 64)
            self.fc2 = nn.Linear(64, n_classes)

        def forward(self, x):
            x = self.stem(x)
            y = self.dw(x)
            z = torch.cat([self.pw(y), torch.sigmoid(self.branch(x))], 1)
            z = self.dw2(z)
            # squeeze and excite: a per-channel product of two activations
            z = z * torch.sigmoid(self.se2(F.relu(self.se1(z.mean((2, 3), keepdim=True)))))
            z = self.pool(z)                                 # 32 x 8 x 8
            z = torch.cat([z, z, z, z, z], 1)                # 160 x 8 x 8 -> K = 2560
            z = F.relu(self.fc1(torch.flatten(z.permute(0, 2, 3, 1), 1)[:, :2560]))
            return self.fc2(torch.tanh(z))

    torch.manual_seed(seed)
    m = Net()
    _random_bn(m)
    return m.eval()


def tiny_vit(n_classes=10, seed=3, dim=64, heads=4, depth=2, patch=8):
    """patch convolution, class token, position embedding, LayerNorm,
    multi-head attention, GELU MLP, residuals, the class token output"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-6)
            self.qkv = nn.Linear(dim, 3 * dim)
            self.proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim, eps=1e-6)
            self.fc1 = nn.Linear(dim, 4 * dim)
            self.fc2 = nn.Linear(4 * dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, heads, C // heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            a = F.scaled_dot_product_attention(q, k, v)
            x = x + self.proj(a.transpose(1, 2).reshape(B, N, C))
            return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))

    class Net(nn.Module):
        def __init__(self, size):
            super().__init__()
            self.patch = nn.Conv2d(3, dim, patch, patch)
            n = (size // patch) ** 2
            self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.5)
            self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.2)
            self.blocks = nn.Sequential(*[Block() for _ in range(depth)])
            self.norm = nn.LayerNorm(dim, eps=1e-6)
            self.head = nn.Linear(dim, n_classes)

        def forward(self, x):
            x = self.patch(x).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos
            x = self.norm(self.blocks(x))
            return torch.softmax(self.head(x[:, 0]), -1)

    torch.manual_seed(seed)
    return Net


def tiny_unet(seed=4):
    """explicit zero padding, transposed convolution (kernel = stride),
    bilinear resizing (align_corners True and False), a gate (sigmoid times
    the features) and a difference of two activations"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Conv2d(3, 16, 3, 2, 0)
            self.mid = nn.Conv2d(16, 32, 3, 2, 1)
            self.up = nn.ConvTranspose2d(32, 16, 2, 2)
            self.gate = nn.Conv2d(16, 16, 1)
            self.out = nn.Conv2d(16, 4, 3, 1, 1)

        def forward(self, x):
            e = F.relu(self.enc(F.pad(x, (1, 1, 1, 1))))           # 16 x 32 x 32
            m = F.relu(self.mid(e))                                 # 32 x 16 x 16
            u = self.up(m)                                          # 16 x 32 x 32
            g = torch.sigmoid(self.gate(e))
            y = u * g - e                                           # gating, difference
            y = F.interpolate(y, size=(20, 20), mode="bilinear", align_corners=True)
            y = F.interpolate(y, size=(24, 24), mode="bilinear", align_corners=False)
            return self.out(y)

    torch.manual_seed(seed)
    return Net().eval()


def _random_bn(m):
    import torch
    import torch.nn as nn
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.2, 0.2)
                mod.running_mean.uniform_(-0.2, 0.2)
                mod.running_var.uniform_(0.5, 2.0)


MODELS = ("resnet", "mobilenet", "vit", "unet")


def run_one(name, args, compile_model):
    import torch
    size = args.size
    if name == "resnet":
        model = tiny_resnet()
    elif name == "mobilenet":
        model = mobile_net()
    elif name == "unet":
        model = tiny_unet()
    else:
        model = tiny_vit()(size).eval()
    out = REPO / args.out / name
    compile_model(model, size, out)

    q, scale = dav2_image.from_file(REPO / args.image, size)
    (out / "input.dav2img").write_bytes(dav2_image.pack(q, scale))
    x = torch.from_numpy((q.astype(np.float64) * np.float32(scale)).transpose(2, 0, 1)[None].copy())
    with torch.no_grad():
        ref = model.double()(x).numpy().ravel()
    np.save(out / "ref.npy", ref)

    res = {}
    for build in ("dav2_host", "dav2_host_emu"):
        o = out / f"{build}.bin"
        r = subprocess.run([str(REPO / "src/sw/project/host" / build), str(out / "weights.bin"),
                            str(out / "input.dav2img"), str(o)],
                           env={"DAV2_GRAPH": str(out / "graph.bin"), "PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit(f"{name}: {build} failed")
        res[build] = np.fromfile(o, dtype=np.float32)

    a, b = res["dav2_host"], res["dav2_host_emu"]
    same = np.array_equal(a, b)
    r = float(np.corrcoef(a, ref)[0, 1])
    err = float(np.abs(a - ref).max() / np.abs(ref).max())
    top_same = int(np.argmax(a)) == int(np.argmax(ref))
    print(f"{name}: {a.size} outputs; CPU vs emulator {'bit-identical' if same else 'DIFFERENT'}; "
          f"vs PyTorch: correlation {r:.6f}, largest error {err:.4f} of the largest |output|, "
          f"top-1 {'same' if top_same else 'different'}")
    return same and r > 0.999


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--out", default="build/graph_test")
    ap.add_argument("--image", default="build/dav2_examples/demo01.jpg")
    ap.add_argument("--model", choices=MODELS + ("all",), default="all")
    args = ap.parse_args()
    from dav2_graph_tosa import compile_model
    names = MODELS if args.model == "all" else (args.model,)
    ok = True
    for name in names:
        ok = run_one(name, args, compile_model) and ok
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
