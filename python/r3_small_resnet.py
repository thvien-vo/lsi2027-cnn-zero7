"""Feasibility study (direction 3): a small CNN that could fit the ZERO7 (xc7s25) better than M04.

Two families:
  r*  : CIFAR ResNet-8/14/20 (He et al. 2016, sec. 4.2), int8 or 4-bit weights after
        post-training quantization (multipliers in DSP48E1);
  cnv*: the CNV network of FINN / BNN-PYNQ (Umuroglu et al., FPGA 2017, arXiv 1612.07119;
        Blott et al., FINN-R, arXiv 1809.04570) with 1- or 2-bit weights and activations,
        trained quantization-aware with Brevitas (model code after brevitas_examples/bnn_pynq,
        CNV_2W2A: 89.03% on CIFAR-10). Binary/2-bit layers run as XNOR-popcount in LUTs, no DSP.
All are distilled from the L02 ResNet-18 teacher (consistent augmentation: the teacher sees the
same augmented image, Beyer et al., "A good teacher is patient and consistent", arXiv 2106.05237).

ResNets: accuracy after post-training quantization (BatchNorm folded, per-channel int8 or int4
weights, uint8 activations calibrated on training images); FPGA need: weights in BRAM36,
multiply-accumulates per image and cycles with the 80 DSP48E1 (2 int8 MACs per DSP per cycle,
80% utilisation). CNV: the quantization-aware accuracy itself; FPGA need: weight bits in BRAM36
and the XNOR-popcount lanes needed to finish one image within the SPI frame (98,304 cycles).

No RTL is written here: this only says whether the accuracy gain is worth a new CNN core.

Usage:
  python python/r3_small_resnet.py --device cuda --epochs 120                 # all variants
  python python/r3_small_resnet.py --device cuda --arch r8_w16 r20_w16 --epochs 120
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "python", "out", "r3")
MEAN = (0.4926, 0.4669, 0.4071)
STD = (0.2426, 0.2374, 0.2438)
ARCHS = {  # ResNet name: (blocks per stage n, base width w); CNV name: (width scale, weight bits, act bits)
    "r8_w8": (1, 8), "r8_w16": (1, 16), "r14_w16": (2, 16), "r20_w8": (3, 8), "r20_w16": (3, 16),
    "cnv_x05_w1a1": (0.5, 1, 1), "cnv_x05_w2a2": (0.5, 2, 2), "cnv_x05_w1a2": (0.5, 1, 2),
    "cnv_x1_w1a1": (1.0, 1, 1), "cnv_x1_w2a2": (1.0, 2, 2),
}
DEFAULT_ARCHS = ["r8_w16", "r20_w16", "cnv_x05_w1a1", "cnv_x05_w2a2", "cnv_x1_w1a1", "cnv_x1_w2a2"]
BRAM36_BITS = 36 * 1024
SPI_CYCLES = 98_304               # image frame on SPI (spec section 6)
CNN_TOP_CYCLES = 221_983          # current int8 CNN top level (M04), per image
CNN_TOP_TEST = 81.65              # current int8 CNN test accuracy (M02 golden)


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x, q=None):
        y = F.relu(self.b1(self.c1(x)))
        y = q(y) if q else y
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class SmallResNet(nn.Module):
    def __init__(self, n, w, n_cls=4):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.stem = nn.Conv2d(3, w, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(w)
        blocks, c = [], w
        for i, m in enumerate((1, 2, 4)):
            for j in range(n):
                blocks.append(Block(c, w * m, 2 if (i > 0 and j == 0) else 1))
                c = w * m
        self.blocks = nn.ModuleList(blocks)
        self.fc = nn.Linear(c, n_cls)
        self.q = None                      # activation fake-quantizer (set for PTQ evaluation)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = F.relu(self.bn(self.stem(x)))
        x = self.q(x) if self.q else x
        for b in self.blocks:
            x = b(x, self.q)
            x = self.q(x) if self.q else x
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def make_cnv(scale, wbits, abits, n_cls=4):
    """CNV of brevitas_examples/bnn_pynq/models/CNV.py with all widths times 'scale'.
    Input: float [0,1] N,3,32,32 (mapped to [-1,1) and quantized to 8 bits as in the original)."""
    from brevitas.core.restrict_val import RestrictValueType
    from brevitas.nn import QuantConv2d, QuantIdentity, QuantLinear
    from brevitas_examples.bnn_pynq.models.common import CommonActQuant, CommonWeightQuant
    from brevitas_examples.bnn_pynq.models.tensor_norm import TensorNorm

    def ch(c):
        return max(8, int(round(c * scale)))

    class CNVx(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.ModuleList([QuantIdentity(act_quant=CommonActQuant, bit_width=8, min_val=-1.0,
                                                  max_val=1.0 - 2.0 ** -7, narrow_range=False,
                                                  restrict_scaling_type=RestrictValueType.POWER_OF_TWO)])
            cin = 3
            for c, pool in [(64, False), (64, True), (128, False), (128, True), (256, False), (256, False)]:
                c = ch(c)
                self.f.append(QuantConv2d(cin, c, 3, bias=False, weight_quant=CommonWeightQuant,
                                          weight_bit_width=wbits))
                self.f.append(nn.BatchNorm2d(c, eps=1e-4))
                self.f.append(QuantIdentity(act_quant=CommonActQuant, bit_width=abits))
                if pool:
                    self.f.append(nn.MaxPool2d(2))
                cin = c
            self.g = nn.ModuleList()
            fin = cin                                         # 1x1 spatial after the 6 convs
            for fout in (ch(512), ch(512)):
                self.g.append(QuantLinear(fin, fout, bias=False, weight_quant=CommonWeightQuant,
                                          weight_bit_width=wbits))
                self.g.append(nn.BatchNorm1d(fout, eps=1e-4))
                self.g.append(QuantIdentity(act_quant=CommonActQuant, bit_width=abits))
                fin = fout
            self.g.append(QuantLinear(fin, n_cls, bias=False, weight_quant=CommonWeightQuant,
                                      weight_bit_width=wbits))
            self.g.append(TensorNorm())
            for m in self.modules():
                if isinstance(m, (QuantConv2d, QuantLinear)):
                    nn.init.uniform_(m.weight.data, -1, 1)

        def clip_weights(self):
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    m.weight.data.clamp_(-1, 1)

        def forward(self, x):
            x = 2.0 * x - 1.0
            for m in self.f:
                x = m(x)
            x = x.flatten(1)
            for m in self.g:
                x = m(x)
            return x
    return CNVx()


def hw_estimate_cnv(m, wbits, abits):
    w = sum(p.numel() for n, p in m.named_parameters() if p.dim() > 1)
    macs, big = macs_and_maps(m)
    lanes = math.ceil(macs / (SPI_CYCLES * 0.8))     # binary MACs per cycle to keep up with SPI
    return {"weights": w, "weight_bits": w * wbits, "bram36": math.ceil(w * wbits / BRAM36_BITS),
            "macs": macs, "lanes_for_spi_rate": lanes,
            "lut_rough": lanes * wbits * abits * 2,     # ~2 LUT per bit-product incl. popcount (rough)
            "act_bram36": 2 * math.ceil(big * abits / BRAM36_BITS)}


def macs_and_maps(m):
    """Multiply-accumulates per image and the largest activation map (values)."""
    macs, big = 0, 0
    hooks = []

    def hk(mod, inp, out):
        nonlocal macs, big
        if isinstance(mod, nn.Conv2d):
            macs += out.numel() * mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1] // mod.groups
            big = max(big, out.numel())
        elif isinstance(mod, nn.Linear):
            macs += mod.in_features * mod.out_features
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            hooks.append(mod.register_forward_hook(hk))
    m.eval()
    with torch.no_grad():
        m(torch.zeros(1, 3, 32, 32, device=next(m.parameters()).device))
    for h in hooks:
        h.remove()
    return macs, big


def hw_estimate(m):
    w = sum(p.numel() for n, p in m.named_parameters() if p.dim() > 1)   # conv + fc weights
    macs, big = macs_and_maps(m)
    cyc = math.ceil(macs / (80 * 2 * 0.8))
    return {"weights": w, "bram36_int8": math.ceil(w * 8 / BRAM36_BITS),
            "bram36_int4": math.ceil(w * 4 / BRAM36_BITS),
            "act_bram36": 2 * math.ceil(big * 8 / BRAM36_BITS), "macs": macs,
            "compute_cycles": cyc, "system_cycles": SPI_CYCLES + cyc}


def fold_bn(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight * s.view(-1, 1, 1, 1), bn.bias - bn.running_mean * s


def quantize_weights(m, bits):
    """BN folded into each conv; per-output-channel symmetric weights with 'bits' bits.
    Returns a copy where every conv has the quantized folded weights and a bias, BN = identity."""
    import copy
    q = copy.deepcopy(m)
    lim = 2 ** (bits - 1) - 1

    def qw(w):
        sc = w.abs().flatten(1).max(1)[0].clamp_min(1e-8).view(-1, *([1] * (w.dim() - 1))) / lim
        return torch.round(w / sc).clamp(-lim, lim) * sc

    pairs = [(q.stem, q.bn)]
    for b in q.blocks:
        pairs += [(b.c1, b.b1), (b.c2, b.b2)]
        if b.sc is not None:
            pairs.append((b.sc[0], b.sc[1]))
    with torch.no_grad():
        for conv, bn in pairs:
            w, bias = fold_bn(conv, bn)
            conv.weight.copy_(qw(w))
            conv.bias = nn.Parameter(bias)
            bn.reset_parameters()
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
        q.fc.weight.copy_(qw(q.fc.weight))
    return q


class ActQ:
    """uint8 activations: one scale per tensor position (calibrated maximum, 99.99th percentile)."""

    def __init__(self):
        self.calib, self.scales, self.i = True, [], 0

    def __call__(self, x):
        if self.calib:
            v = torch.quantile(x.detach().flatten()[::97].float(), 0.9999).item()
            if self.i >= len(self.scales):
                self.scales.append(v)
            else:
                self.scales[self.i] = max(self.scales[self.i], v)
            self.i += 1
            return x
        s = max(self.scales[self.i], 1e-8) / 255
        self.i += 1
        return torch.round(x / s).clamp(0, 255) * s


@torch.no_grad()
def accuracy(m, x, y, dev, bs=500, q=None):
    m.eval()
    ok = 0
    for i in range(0, len(x), bs):
        if q is not None:
            q.i = 0
        ok += (m(x[i:i + bs].to(dev).float() / 255).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return ok / len(x)


def ptq(m, xtr, x, y, dev, bits):
    q = quantize_weights(m, bits)
    a = ActQ()
    q.q = a
    q.eval()
    with torch.no_grad():
        for i in range(0, min(2000, len(xtr)), 500):      # calibration on 2,000 training images
            a.i = 0
            q(xtr[i:i + 500].to(dev).float() / 255)
    a.calib = False
    return accuracy(q, x, y, dev, q=a)


def train_one(name, args, data, teacher):
    from l02_lgn import augment
    (xtr, ytr), (xva, yva), (xte, yte) = data
    dev = args.device
    torch.manual_seed(2027)
    is_cnv = name.startswith("cnv")
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    if is_cnv:
        scale, wb, ab = ARCHS[name]
        m = make_cnv(scale, wb, ab).to(dev)
        opt = torch.optim.Adam(m.parameters(), lr=args.lr_cnv, weight_decay=0)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr_cnv, total_steps=steps, pct_start=0.1)
    else:
        n, w = ARCHS[name]
        m = SmallResNet(n, w).to(dev)
        opt = torch.optim.SGD(m.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    xd, yd = xtr.to(dev), ytr.to(dev)
    path = os.path.join(OUT, f"{name}.pt")
    best = 0.0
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
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=dev.startswith("cuda")):
                    tl = teacher(xb).float()
                kd = F.kl_div(F.log_softmax(out / args.kd_t, 1), F.softmax(tl / args.kd_t, 1),
                              reduction="batchmean") * args.kd_t ** 2
                loss = (1 - args.kd_alpha) * loss + args.kd_alpha * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if is_cnv:
                m.clip_weights()
        va = accuracy(m, xva, yva, dev)
        if va > best:
            best = va
            torch.save({"arch": name, "state_dict": m.state_dict(), "val": va, "epoch": ep}, path)
        if ep % 10 == 0 or ep == args.epochs:
            print(f"{name} epoch {ep:3d} val {va * 100:.2f}% best {best * 100:.2f}% {time.time() - t0:.1f}s", flush=True)
    ck = torch.load(path, map_location=dev)
    m.load_state_dict(ck["state_dict"])
    if is_cnv:
        r = {"arch": name, "val": ck["val"], "epoch": ck["epoch"], "test_qat": accuracy(m, xte, yte, dev)}
        r.update(hw_estimate_cnv(m, wb, ab))
        return r
    r = {"arch": name, "n": n, "w": w, "val": ck["val"], "epoch": ck["epoch"],
         "test_float": accuracy(m, xte, yte, dev),
         "test_int8": ptq(m, xtr, xte, yte, dev, 8),
         "test_w4a8": ptq(m, xtr, xte, yte, dev, 4)}
    r.update(hw_estimate(m))
    return r


def main():
    from data import load_splits
    from l02_lgn import load_teacher
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", default=DEFAULT_ARCHS, choices=list(ARCHS))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1, help="ResNets (SGD)")
    ap.add_argument("--lr-cnv", type=float, default=5e-3, help="CNV (Adam, weights clipped to [-1,1])")
    ap.add_argument("--teacher", default=os.path.join(ROOT, "python", "out", "l02_teacher.pt"))
    ap.add_argument("--kd-alpha", type=float, default=0.9)
    ap.add_argument("--kd-t", type=float, default=4.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--subset", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    s = load_splits()
    tr = s["train"] if not args.subset else (s["train"][0][:args.subset], s["train"][1][:args.subset])
    data = (tr, s["val"], s["test"])
    teacher = None
    if args.teacher and os.path.exists(args.teacher):
        teacher, tva = load_teacher(args.teacher, args.device)
        print(f"teacher {args.teacher} (val {tva * 100:.2f}%), alpha {args.kd_alpha}, T {args.kd_t}")
    else:
        print("no teacher: plain cross entropy")
    rows = []
    for name in args.arch:
        r = train_one(name, args, data, teacher)
        rows.append(r)
        print("R3_RESULT " + json.dumps(r), flush=True)
    print(f"\nCurrent int8 CNN (M02/M04): test {CNN_TOP_TEST}%, {CNN_TOP_CYCLES:,} cycles per image (top level),"
          " 29 DSP48E1, 12 BRAM36")
    res = [r for r in rows if not r["arch"].startswith("cnv")]
    if res:
        print(f"{'arch':8s} {'float':>6s} {'int8':>6s} {'w4a8':>6s} {'weights':>8s} {'BRAM8':>5s} {'BRAM4':>5s} "
              f"{'actBRAM':>7s} {'MACs':>11s} {'compute':>9s} {'system':>9s}")
        for r in res:
            print(f"{r['arch']:8s} {r['test_float'] * 100:6.2f} {r['test_int8'] * 100:6.2f} {r['test_w4a8'] * 100:6.2f} "
                  f"{r['weights']:8,d} {r['bram36_int8']:5d} {r['bram36_int4']:5d} {r['act_bram36']:7d} "
                  f"{r['macs']:11,d} {r['compute_cycles']:9,d} {r['system_cycles']:9,d}")
    cnv = [r for r in rows if r["arch"].startswith("cnv")]
    if cnv:
        print(f"{'arch':14s} {'test(QAT)':>9s} {'weights':>9s} {'BRAM36':>6s} {'MACs':>11s} {'lanes@SPI':>9s} {'LUT(rough)':>10s}")
        for r in cnv:
            print(f"{r['arch']:14s} {r['test_qat'] * 100:9.2f} {r['weights']:9,d} {r['bram36']:6d} {r['macs']:11,d} "
                  f"{r['lanes_for_spi_rate']:9,d} {r['lut_rough']:10,d}")
    with open(os.path.join(OUT, "r3_results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print("R3_DONE")


if __name__ == "__main__":
    main()
