"""ResNet-8 (width 16) with the M02 integer scheme: float training, QAT, integer golden.

Direction 3 study, step 1 (Python only, no RTL): does the ~89% of python/r3_small_resnet.py
survive the integer arithmetic of spec section 3?

Network (He et al. 2016, CIFAR ResNet with n = 1): stem conv 3x3 3->16 + ReLU; block 1
16->16 (identity shortcut); block 2 16->32 stride 2 (1x1 conv shortcut); block 3 32->64 stride 2
(1x1 conv shortcut); global average pool 8x8; fc 64->4. All 3x3 convs zero-padded by 1.

Integer scheme (same conventions as python/export.py / python/golden.py):
  input       uint8 pixel, scale 1/255 (no mean/std: a folded mean is wrong at the zero padding)
  conv        acc = sum(w_int8 * x) + b_int32; BatchNorm folded; per-channel int8 weights
  ReLU out    y = clamp((acc*M + 2^(n-1)) >> n, 0, 255)                      (uint8, per tensor)
  residual    each block has one signed scale s_add shared by both branches:
              u = clamp((acc_conv2*M2 + r) >> n2, -128, 127)
              v = clamp((x_or_acc_sc*Ms + r) >> ns, -128, 127)   (identity: x is the uint8 input)
              y = clamp(u + v, 0, 255)          (uint8 at scale s_add: two int8 sum to <= 254)
  pool + fc   S = sum of the 8x8 uint8 map per channel (<= 16,320); logits = W_int8 . S + b_int32
              (1/64 folded into the fc scale); label = first argmax.
QAT (Brevitas) mirrors this: one QuantIdentity (Int8ActPerTensorFloat) instance per block is
applied to both branches, so they share s_add.

Usage (GPU):
  python python/r8_qat.py float --epochs 150            # -> python/out/r8/r8_float.pt
  python python/r8_qat.py qat --epochs 40               # -> python/out/r8/r8_qat.pt
  python python/r8_qat.py golden                        # export + integer golden on the 4,000 test images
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
OUT = os.path.join(ROOT, "python", "out", "r8")
CNN_TEST = 83.40          # int8 CNN with the long schedule (results/M02), integer golden
W = 16                    # base width


# ------------------------------------------------------------------ float model
class FBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None if (stride == 1 and cin == cout) else nn.Conv2d(cin, cout, 1, stride, bias=False)
        self.sb = None if self.sc is None else nn.BatchNorm2d(cout)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sb(self.sc(x))))


class R8Float(nn.Module):
    """Input: float [0,1] (pixel / 255), N,3,32,32."""

    def __init__(self, w=W):
        super().__init__()
        self.stem = nn.Conv2d(3, w, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(w)
        self.blocks = nn.ModuleList([FBlock(w, w, 1), FBlock(w, 2 * w, 2), FBlock(2 * w, 4 * w, 2)])
        self.fc = nn.Linear(4 * w, 4)

    def forward(self, x):
        x = F.relu(self.bn(self.stem(x)))
        for b in self.blocks:
            x = b(x)
        return self.fc(x.mean((2, 3)))


# ------------------------------------------------------------------ QAT model
def qat_modules():
    from brevitas.nn import QuantConv2d, QuantIdentity, QuantLinear, QuantReLU
    from brevitas.quant import (Int8ActPerTensorFloat, Int8WeightPerChannelFloat,
                                Int8WeightPerTensorFloat, Uint8ActPerTensorFloat)
    return (QuantConv2d, QuantIdentity, QuantLinear, QuantReLU, Int8ActPerTensorFloat,
            Int8WeightPerChannelFloat, Int8WeightPerTensorFloat, Uint8ActPerTensorFloat)


class QBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        (QConv, QId, _, QReLU, I8A, I8WC, _, U8A) = qat_modules()
        self.c1 = QConv(cin, cout, 3, stride, 1, bias=True, weight_quant=I8WC)
        self.a1 = QReLU(act_quant=U8A, return_quant_tensor=False)
        self.c2 = QConv(cout, cout, 3, 1, 1, bias=True, weight_quant=I8WC)
        self.sc = None if (stride == 1 and cin == cout) else QConv(cin, cout, 1, stride, bias=True,
                                                                   weight_quant=I8WC)
        self.qadd = QId(act_quant=I8A, return_quant_tensor=False)     # shared by both branches

    def forward(self, x):
        u = self.qadd(self.c2(self.a1(self.c1(x))))
        v = self.qadd(x if self.sc is None else self.sc(x))
        return F.relu(u + v)                    # on the s_add grid, 0..254: uint8 at scale s_add


class R8Quant(nn.Module):
    def __init__(self, w=W):
        super().__init__()
        (QConv, _, QLin, QReLU, _, I8WC, I8WT, U8A) = qat_modules()
        self.stem = QConv(3, w, 3, 1, 1, bias=True, weight_quant=I8WC)
        self.a0 = QReLU(act_quant=U8A, return_quant_tensor=False)
        self.blocks = nn.ModuleList([QBlock(w, w, 1), QBlock(w, 2 * w, 2), QBlock(2 * w, 4 * w, 2)])
        self.fc = QLin(4 * w, 4, bias=True, weight_quant=I8WT)

    def forward(self, x):
        x = self.a0(self.stem(x))
        for b in self.blocks:
            x = b(x)
        return self.fc(x.mean((2, 3)))


def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight * s.view(-1, 1, 1, 1), bn.bias - bn.running_mean * s


def build_qat(fm):
    q = R8Quant(fm.fc.in_features // 4)
    with torch.no_grad():
        w, b = fold(fm.stem, fm.bn)
        q.stem.weight.copy_(w); q.stem.bias.copy_(b)
        for qb, fb in zip(q.blocks, fm.blocks):
            for qc, fc_, bn in ((qb.c1, fb.c1, fb.b1), (qb.c2, fb.c2, fb.b2)):
                w, b = fold(fc_, bn)
                qc.weight.copy_(w); qc.bias.copy_(b)
            if fb.sc is not None:
                w, b = fold(fb.sc, fb.sb)
                qb.sc.weight.copy_(w); qb.sc.bias.copy_(b)
        q.fc.weight.copy_(fm.fc.weight); q.fc.bias.copy_(fm.fc.bias)
    return q


# ------------------------------------------------------------------ training
def augment(x):
    from l02_lgn import augment as aug_u8
    return aug_u8(x)


@torch.no_grad()
def accuracy(m, x, y, dev, bs=500):
    m.eval()
    ok = 0
    for i in range(0, len(x), bs):
        ok += (m(x[i:i + bs].to(dev).float() / 255).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return ok / len(x)


def train_loop(m, args, data, dev, teacher, path, extra, lr, opt_name):
    (xtr, ytr), (xva, yva), (xte, yte) = data
    if opt_name == "sgd":
        opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
        steps = args.epochs * math.ceil(len(xtr) / args.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    else:
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        steps = args.epochs * math.ceil(len(xtr) / args.bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xd, yd = xtr.to(dev), ytr.to(dev)
    best = -1.0
    for ep in range(1, args.epochs + 1):
        m.train()
        t0 = time.time()
        perm = torch.randperm(len(xd), device=dev)
        for i in range(0, len(xd), args.bs):
            b = perm[i:i + args.bs]
            xb = augment(xd[b]).float() / 255
            out = m(xb)
            loss = F.cross_entropy(out, yd[b])
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(xb)
                kd = F.kl_div(F.log_softmax(out / args.kd_t, 1), F.softmax(tl / args.kd_t, 1),
                              reduction="batchmean") * args.kd_t ** 2
                loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        va = accuracy(m, xva, yva, dev)
        if va > best:
            best = va
            torch.save({"state_dict": m.state_dict(), "val": va, "epoch": ep, "w": W, **extra}, path)
        if ep % 10 == 0 or ep == args.epochs:
            print(f"epoch {ep:3d} loss {loss.item():.3f} val {va * 100:.2f}% best {best * 100:.2f}% "
                  f"{time.time() - t0:.1f}s/epoch", flush=True)
    ck = torch.load(path, map_location=dev)
    m.load_state_dict(ck["state_dict"])
    return ck, accuracy(m, xte, yte, dev)


# ------------------------------------------------------------------ export + integer golden
def choose_mn(r, mbits=16):
    """As python/export.py: largest n in 0..31 with M = round(r * 2^n) < 2^16."""
    assert 0.0 < r < 65535.0, r
    n = 31
    while n > 0 and round(r * 2 ** n) > (1 << mbits) - 1:
        n -= 1
    return round(r * 2 ** n), n


def wq(layer):
    qw = layer.quant_weight()
    w = qw.int().detach().cpu().numpy().astype(np.int64)
    s = qw.scale.detach().reshape(-1).double().cpu().numpy()
    if s.size == 1:
        s = np.repeat(s, w.shape[0])
    return w, s


def actscale(mod):
    return float(mod.act_quant.scale())


def export(q):
    """Integer parameters of the QAT network (python lists, JSON-friendly)."""
    q.eval()
    P = {"input_scale": 1.0 / 255, "layers": {}}
    acc_max = 0

    def conv_entry(name, layer, s_in, s_out):
        nonlocal acc_max
        w, s_w = wq(layer)
        b = np.round(layer.bias.detach().double().cpu().numpy() / (s_in * s_w)).astype(np.int64)
        mn = [choose_mn(float(r)) for r in s_in * s_w / s_out]
        bound = int((np.abs(w.reshape(w.shape[0], -1)).sum(1) * 255 + np.abs(b)).max())
        acc_max = max(acc_max, bound)
        P["layers"][name] = {"w": w.tolist(), "b": b.tolist(), "M": [m for m, _ in mn],
                             "n": [n for _, n in mn], "stride": layer.stride[0], "pad": layer.padding[0],
                             "acc_bound": bound}

    with torch.no_grad():
        s = 1.0 / 255
        s0 = actscale(q.a0)
        conv_entry("stem", q.stem, s, s0)
        s = s0
        for i, blk in enumerate(q.blocks, 1):
            s1, sa = actscale(blk.a1), actscale(blk.qadd)
            assert float(blk.qadd.act_quant.zero_point()) == 0.0
            conv_entry(f"b{i}c1", blk.c1, s, s1)
            conv_entry(f"b{i}c2", blk.c2, s1, sa)
            if blk.sc is not None:
                conv_entry(f"b{i}sc", blk.sc, s, sa)
            else:
                m, n = choose_mn(s / sa)
                P["layers"][f"b{i}id"] = {"M": m, "n": n}
            s = sa
        w, s_w = wq(q.fc)
        assert s_w.max() == s_w.min()
        s_fc_in = s / 64.0                                          # mean = sum / 64
        b = np.round(q.fc.bias.detach().double().cpu().numpy() / (s_fc_in * s_w)).astype(np.int64)
        P["layers"]["fc"] = {"w": w.tolist(), "b": b.tolist()}
    P["acc_bound_max"] = acc_max
    return P


def rq(acc, M, n, lo, hi):
    """(acc*M + 2^(n-1)) >> n, clamped; M, n per output channel (axis 1)."""
    M = np.asarray(M, dtype=np.int64).reshape(1, -1, 1, 1) if np.ndim(M) else np.int64(M)
    n = np.asarray(n, dtype=np.int64).reshape(1, -1, 1, 1) if np.ndim(n) else np.int64(n)
    r = np.where(n > 0, np.left_shift(np.int64(1), np.maximum(n - 1, 0)), 0)
    return np.clip((acc * M + r) >> n, lo, hi)


def conv_int(x, L):
    """x: int64 N,C,H,W; integer conv with zero padding and stride; returns int64 acc."""
    w = np.asarray(L["w"], dtype=np.int64)
    k, st, pd = w.shape[2], L["stride"], L["pad"]
    if pd:
        x = np.pad(x, ((0, 0), (0, 0), (pd, pd), (pd, pd)))
    n, c, h, wd = x.shape
    ho, wo = (h - k) // st + 1, (wd - k) // st + 1
    cols = np.empty((n, c, k, k, ho, wo), dtype=np.int64)
    for ky in range(k):
        for kx in range(k):
            cols[:, :, ky, kx] = x[:, :, ky:ky + st * ho:st, kx:kx + st * wo:st]
    acc = np.einsum("nckluv,ockl->nouv", cols, w, optimize=True)
    return acc + np.asarray(L["b"], dtype=np.int64).reshape(1, -1, 1, 1)


def golden(P, x_u8):
    """Integer inference. x_u8: N,3,32,32 uint8. Returns (labels, logits int64)."""
    Ls = P["layers"]
    x = x_u8.astype(np.int64)
    x = rq(conv_int(x, Ls["stem"]), Ls["stem"]["M"], Ls["stem"]["n"], 0, 255)
    for i in (1, 2, 3):
        c1, c2 = Ls[f"b{i}c1"], Ls[f"b{i}c2"]
        h = rq(conv_int(x, c1), c1["M"], c1["n"], 0, 255)
        u = rq(conv_int(h, c2), c2["M"], c2["n"], -128, 127)
        if f"b{i}sc" in Ls:
            sc = Ls[f"b{i}sc"]
            v = rq(conv_int(x, sc), sc["M"], sc["n"], -128, 127)
        else:
            idm = Ls[f"b{i}id"]
            v = rq(x, idm["M"], idm["n"], -128, 127)
        x = np.clip(u + v, 0, 255)
    S = x.sum((2, 3))                                                # N, 64
    logits = S @ np.asarray(Ls["fc"]["w"], dtype=np.int64).T + np.asarray(Ls["fc"]["b"], dtype=np.int64)
    return logits.argmax(1), logits


def macs():
    m = R8Float()
    tot = 0

    def hk(mod, inp, out):
        nonlocal tot
        if isinstance(mod, nn.Conv2d):
            tot += out.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            tot += mod.in_features * mod.out_features
    for mod in m.modules():
        mod.register_forward_hook(hk)
    m.eval()
    with torch.no_grad():
        m(torch.zeros(1, 3, 32, 32))
    return tot, sum(p.numel() for n, p in m.named_parameters() if p.dim() > 1)


# ------------------------------------------------------------------ main
def main():
    from data import load_splits
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["float", "qat", "golden"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", default=os.path.join(ROOT, "python", "out", "l02_teacher.pt"),
                    help="distillation teacher ('' = none)")
    ap.add_argument("--kd-alpha", type=float, default=0.9)
    ap.add_argument("--kd-t", type=float, default=4.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(2027)
    dev = args.device
    s = load_splits()
    tr = s["train"] if not args.subset else (s["train"][0][:args.subset], s["train"][1][:args.subset])
    data = (tr, s["val"], s["test"])
    teacher = None
    if args.cmd in ("float", "qat") and args.teacher and os.path.exists(args.teacher):
        from l02_lgn import load_teacher
        teacher, tva = load_teacher(args.teacher, dev)
        print(f"teacher {args.teacher} (val {tva * 100:.2f}%), alpha {args.kd_alpha}, T {args.kd_t}")
    fpath, qpath = os.path.join(OUT, "r8_float.pt"), os.path.join(OUT, "r8_qat.pt")
    if args.cmd == "float":
        args.epochs = args.epochs or 150
        ck, te = train_loop(R8Float().to(dev), args, data, dev, teacher, fpath, {}, 0.1, "sgd")
        print(f"R8_FLOAT best epoch {ck['epoch']} val {ck['val'] * 100:.2f}% test {te * 100:.2f}% -> {fpath}")
    elif args.cmd == "qat":
        args.epochs = args.epochs or 40
        fm = R8Float()
        fm.load_state_dict(torch.load(fpath, map_location="cpu")["state_dict"])
        fm.eval()
        q = build_qat(fm).to(dev)
        print(f"after folding + quantization, before QAT: test {accuracy(q, *data[2], dev) * 100:.2f}%")
        ck, te = train_loop(q, args, data, dev, teacher, qpath, {}, 1e-3, "adam")
        print(f"R8_QAT best epoch {ck['epoch']} val {ck['val'] * 100:.2f}% test (fake-quant) {te * 100:.2f}% -> {qpath}")
    else:
        q = R8Quant()
        q.load_state_dict(torch.load(qpath, map_location="cpu")["state_dict"])
        q.eval()
        P = export(q)
        xte, yte = data[2]
        x = xte.numpy()
        lab = np.concatenate([golden(P, x[i:i + 500])[0] for i in range(0, len(x), 500)])
        acc = float((lab == yte.numpy()).mean())
        with torch.no_grad():
            fq = np.concatenate([q(xte[i:i + 500].float() / 255).argmax(1).numpy() for i in range(0, len(x), 500)])
        agree = float((lab == fq).mean())
        mac, nw = macs()
        with open(os.path.join(OUT, "r8_int.json"), "w") as f:
            json.dump(P, f)
        print(f"weights {nw:,} int8 ({math.ceil(nw * 8 / 36864)} BRAM36), MACs per image {mac:,}, "
              f"largest accumulator bound {P['acc_bound_max']:,} (25-bit limit 2^24 = {2 ** 24:,})")
        print(f"R8_GOLDEN integer test {acc * 100:.2f}% (fake-quant labels agree on {agree * 100:.2f}%), "
              f"int8 CNN now {CNN_TEST}%")


if __name__ == "__main__":
    main()
