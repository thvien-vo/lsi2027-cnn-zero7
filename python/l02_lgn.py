"""L02 - Convolutional differentiable logic gate network (no int8, no MAC) for the 4-class task.

Method: Petersen et al., "Convolutional Differentiable Logic Gate Networks", NeurIPS 2024
(arXiv 2411.04732): logic gate tree kernels, logical OR pooling, residual initialization,
group-sum head. Node relaxation: Petersen et al., NeurIPS 2022 (arXiv 2210.08277), Table 1.

Network (no padding, so the stream sizes are the ones of the M04 CNN and rtl/window3x3.v
can be reused):
  input 32x32x3 uint8 -> thermometer, T thresholds per colour -> 32x32x(3T) bits
  block 1: K1 trees (depth 3, 8 leaves from a 3x3 window of 2 channels) -> 30x30xK1 -> OR pool -> 15x15
  block 2: K2 trees -> 13x13xK2 -> OR pool (last row/column dropped) -> 6x6
  block 3: K3 trees -> 4x4xK3 -> OR pool -> 2x2xK3 -> flatten (pixel-major: p*K3 + k)
  head   : random 2-input gate layers -> 4 groups of G bits -> popcount per class -> argmax

Training uses the relaxed (probabilistic) gates; evaluation and export use the hard network
(argmax gate per node, Boolean values). python/l02_golden.py evaluates the exported hard
network with NumPy and is the bit-exact reference for the RTL.

Usage:
  python python/l02_lgn.py train [--epochs 40] [--device cpu|cuda] [--k 64 128 256] ...
  python python/l02_lgn.py export  (checkpoint -> rtl/mem/l02/lgn.json)
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "python", "out")
CKPT = os.path.join(OUT, "l02_lgn.pt")
EXPORT = os.path.join(ROOT, "rtl", "mem", "l02", "lgn.json")

# 16 two-input functions in difflogic order (i = 0..15), written as c0 + c1*a + c2*b + c3*a*b.
# Same order as GATE_EXPR in python/gen_logic_tree.py (L01) and python/l02_golden.py.
GATE_COEF = torch.tensor([
    [0, 0, 0, 0],    # 0  false
    [0, 0, 0, 1],    # 1  a & b
    [0, 1, 0, -1],   # 2  a & ~b
    [0, 1, 0, 0],    # 3  a
    [0, 0, 1, -1],   # 4  ~a & b
    [0, 0, 1, 0],    # 5  b
    [0, 1, 1, -2],   # 6  a ^ b
    [0, 1, 1, -1],   # 7  a | b
    [1, -1, -1, 1],  # 8  ~(a | b)
    [1, -1, -1, 2],  # 9  ~(a ^ b)
    [1, 0, -1, 0],   # 10 ~b
    [1, 0, -1, 1],   # 11 a | ~b
    [1, -1, 0, 0],   # 12 ~a
    [1, -1, 0, 1],   # 13 ~a | b
    [1, 0, 0, -1],   # 14 ~(a & b)
    [1, 0, 0, 0],    # 15 true
], dtype=torch.float32)
OP_A = 3          # residual initialization: gate "a" (pass-through)
RES_Z = 5.0       # z_A = 5, other z = 0 -> p(a) ~ 0.9 (arXiv 2411.04732 sec. 3.2)


def gate(a, b, z, hard):
    """Mixture of the 16 gates. z: (..., 16) logits broadcastable to a/b with a trailing 16."""
    if hard:
        w = GATE_COEF.to(z.device)[z.argmax(-1)]                 # (..., 4) one gate
    else:
        w = torch.softmax(z, -1) @ GATE_COEF.to(z.device)        # (..., 4) expected gate
    return w[..., 0] + w[..., 1] * a + w[..., 2] * b + w[..., 3] * a * b


def thresholds(t):
    """T equally spaced thresholds on uint8: bit = x >= round(256 * i / (T + 1)), i = 1..T."""
    return [int(round(256 * i / (t + 1))) for i in range(1, t + 1)]


def encode(x_u8, thr):
    """uint8 (N,3,H,W) -> float bits (N, 3*T, H, W); channel c*T + i = (x_c >= thr[i])."""
    th = torch.tensor(thr, dtype=torch.int16, device=x_u8.device).view(1, 1, -1, 1, 1)
    bits = (x_u8.to(torch.int16).unsqueeze(2) >= th)              # N,3,T,H,W
    return bits.flatten(1, 2).float()


class TreeConv(nn.Module):
    """K depth-3 logic trees on a 3x3 window, no padding. Leaves of tree k come from 2 channels.

    leaf j of tree k reads channel ch[k, j] at window position pos[k, j] = ky * 3 + kx.
    Gates: 0..3 combine leaves (0,1) (2,3) (4,5) (6,7); 4 = (g0, g1); 5 = (g2, g3); 6 = (g4, g5).
    """

    def __init__(self, c_in, k, rng):
        super().__init__()
        ch = np.zeros((k, 8), dtype=np.int64)
        pos = np.zeros((k, 8), dtype=np.int64)
        for t in range(k):
            two = rng.choice(c_in, size=2, replace=False)
            for j in range(8):
                ch[t, j] = two[rng.integers(2)]
                pos[t, j] = rng.integers(9)
        self.c_in, self.k = c_in, k
        self.register_buffer("ch", torch.from_numpy(ch))
        self.register_buffer("pos", torch.from_numpy(pos))
        z = torch.zeros(k, 7, 16)
        z[:, :, OP_A] = RES_Z
        self.z = nn.Parameter(z)

    def forward(self, x, hard=False):
        n, c, h, w = x.shape
        ho, wo = h - 2, w - 2
        win = torch.stack([x[:, :, ky:ky + ho, kx:kx + wo] for ky in range(3) for kx in range(3)], 1)
        win = win.reshape(n, 9 * c, ho, wo)                       # index pos * C + ch
        idx = (self.pos * c + self.ch).reshape(-1)
        leaf = win.index_select(1, idx).reshape(n, self.k, 8, ho, wo)
        z = self.z.view(1, self.k, 7, 1, 1, 16)
        g1 = gate(leaf[:, :, 0::2], leaf[:, :, 1::2], z[:, :, 0:4], hard)   # N,K,4,ho,wo
        g2 = gate(g1[:, :, 0::2], g1[:, :, 1::2], z[:, :, 4:6], hard)       # N,K,2
        g3 = gate(g2[:, :, 0:1], g2[:, :, 1:2], z[:, :, 6:7], hard)         # N,K,1
        return g3[:, :, 0]


class GateLayer(nn.Module):
    """n_out random 2-input gates on n_in inputs (fixed connections, every input used)."""

    def __init__(self, n_in, n_out, rng):
        super().__init__()
        perm = np.concatenate([rng.permutation(n_in) for _ in range(math.ceil(2 * n_out / n_in))])
        self.register_buffer("ia", torch.from_numpy(perm[:n_out].copy()))
        self.register_buffer("ib", torch.from_numpy(perm[n_out:2 * n_out].copy()))
        z = torch.zeros(n_out, 16)
        z[:, OP_A] = RES_Z
        self.z = nn.Parameter(z)

    def forward(self, x, hard=False):
        return gate(x[:, self.ia], x[:, self.ib], self.z, hard)


class LGN(nn.Module):
    def __init__(self, t=7, ks=(64, 128, 256), head=(2048, 1024), tau=10.0, seed=2027):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.thr = thresholds(t)
        self.cfg = {"t": t, "ks": list(ks), "head": list(head), "tau": tau, "seed": seed}
        c = 3 * t
        self.convs = nn.ModuleList()
        for k in ks:
            self.convs.append(TreeConv(c, k, rng))
            c = k
        n = 4 * ks[-1]                                            # 2x2 pixels after pool 3
        self.head = nn.ModuleList()
        for m in head:
            self.head.append(GateLayer(n, m, rng))
            n = m
        assert n % 4 == 0
        self.g = n // 4
        self.tau = tau

    def forward(self, x_u8, hard=False):
        x = encode(x_u8, self.thr)
        for conv in self.convs:
            x = F.max_pool2d(conv(x, hard), 2)                   # OR pool = max t-conorm
        x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)       # pixel-major: p * K3 + k
        for layer in self.head:
            x = layer(x, hard)
        return x.view(-1, 4, self.g).sum(-1)                     # class counts (popcount)


def augment(x):
    """Random horizontal flip and random 32x32 crop of the 4-pixel reflect-padded image."""
    n = x.shape[0]
    flip = torch.rand(n) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    p = F.pad(x.float(), (4, 4, 4, 4), mode="reflect").to(torch.uint8)
    dy, dx = np.random.randint(0, 9, 2)
    return p[:, :, dy:dy + 32, dx:dx + 32].contiguous()


@torch.no_grad()
def accuracy(model, x, y, device, bs=500):
    model.eval()
    ok = 0
    for i in range(0, len(x), bs):
        cnt = model(x[i:i + bs].to(device), hard=True)
        ok += (cnt.argmax(1).cpu() == y[i:i + bs]).sum().item()  # first max = smallest index
    return ok / len(x)


def train(args):
    from data import load_splits
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    s = load_splits()
    (xtr, ytr), (xva, yva), (xte, yte) = s["train"], s["val"], s["test"]
    model = LGN(args.t, args.k, args.head, args.tau, args.seed).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    print(f"L02 config {model.cfg}, gates: conv {sum(7 * k for k in args.k)} per pixel, "
          f"head {sum(args.head)}, device {args.device}")
    best, hist = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr))
        loss_sum = 0.0
        for i in range(0, len(xtr), args.bs):
            b = perm[i:i + args.bs]
            xb = augment(xtr[b]) if args.aug else xtr[b]
            cnt = model(xb.to(args.device))
            loss = F.cross_entropy(cnt / model.tau, ytr[b].to(args.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(b)
        va = accuracy(model, xva, yva, args.device)
        hist.append({"epoch": ep, "loss": loss_sum / len(xtr), "val_hard": va, "s": time.time() - t0})
        tag = ""
        if va > best:
            best = va
            torch.save({"cfg": model.cfg, "state": model.state_dict(), "epoch": ep, "val": va}, args.ckpt)
            tag = " *"
        print(f"epoch {ep:3d} loss {hist[-1]['loss']:.4f} val(hard) {va * 100:.2f}% "
              f"{hist[-1]['s']:.0f}s{tag}", flush=True)
    ck = torch.load(args.ckpt, map_location=args.device)
    model.load_state_dict(ck["state"])
    te = accuracy(model, xte, yte, args.device)
    print(f"best epoch {ck['epoch']}: val(hard) {ck['val'] * 100:.2f}%, test(hard) {te * 100:.2f}%")
    with open(args.ckpt.replace(".pt", "_hist.json"), "w") as f:
        json.dump({"cfg": model.cfg, "hist": hist, "best_epoch": ck["epoch"], "test_hard": te}, f, indent=1)
    print("L02_TRAIN_DONE")


def export(args):
    """Hard network -> JSON (thresholds, tree leaves and gates, head connections and gates)."""
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    model = LGN(cfg["t"], cfg["ks"], cfg["head"], cfg["tau"], cfg["seed"])
    model.load_state_dict(ck["state"])
    d = {"cfg": cfg, "thr": model.thr, "g": model.g, "convs": [], "head": [],
         "note": "gate order = difflogic (0 false, 1 and, ..., 15 true); see python/l02_golden.py"}
    for conv in model.convs:
        d["convs"].append({"c_in": conv.c_in, "k": conv.k, "ch": conv.ch.tolist(),
                           "pos": conv.pos.tolist(), "op": conv.z.argmax(-1).tolist()})
    for layer in model.head:
        d["head"].append({"a": layer.ia.tolist(), "b": layer.ib.tolist(), "op": layer.z.argmax(-1).tolist()})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(d, f, separators=(",", ":"))
    print(f"exported epoch {ck['epoch']} (val {ck['val'] * 100:.2f}%) to {args.out}")
    print("L02_EXPORT_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--wd", type=float, default=0.002)
    ap.add_argument("--t", type=int, default=7, help="thresholds per colour channel")
    ap.add_argument("--k", type=int, nargs=3, default=[64, 128, 256], help="trees per conv block")
    ap.add_argument("--head", type=int, nargs="+", default=[2048, 1024], help="gate layer widths")
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", default=EXPORT)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else export(args)


if __name__ == "__main__":
    main()
