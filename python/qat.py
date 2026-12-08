"""M02 step 1 - Quantization-aware training (Brevitas) of the folded network.

BatchNorm and the input normalization are folded into the conv layers first (so the QAT
network is exactly what the integer hardware computes), then trained with per-channel int8
conv weights, one shared per-tensor int8 scale for fc (so the int32 logits are comparable) and
per-tensor uint8 post-ReLU activations. Input pixels are the uint8 grid k/255.
Usage: python python/qat.py --float-ckpt python/out/float_best_w2.pt --epochs 20
Optional distillation during QAT: --teacher python/out/l02_teacher.pt (see train_float.py).
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from brevitas.nn import QuantConv2d, QuantLinear, QuantReLU
from brevitas.quant import Int8WeightPerChannelFloat, Int8WeightPerTensorFloat, Uint8ActPerTensorFloat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import SEED, load_splits  # noqa: E402
from model import Cnn4  # noqa: E402
from train_float import augment, kd_loss  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


class QuantCnn(nn.Module):
    """Folded network: input x in [0,1] on the k/255 grid -> 4 logits."""

    def __init__(self, width_mult=2):
        super().__init__()
        c1, c2, c3 = 8 * width_mult, 16 * width_mult, 32 * width_mult
        wq = Int8WeightPerChannelFloat
        self.conv1 = QuantConv2d(3, c1, 3, bias=True, weight_quant=wq)
        self.act1 = QuantReLU(act_quant=Uint8ActPerTensorFloat, return_quant_tensor=False)
        self.conv2 = QuantConv2d(c1, c2, 3, bias=True, weight_quant=wq)
        self.act2 = QuantReLU(act_quant=Uint8ActPerTensorFloat, return_quant_tensor=False)
        self.conv3 = QuantConv2d(c2, c3, 3, bias=True, weight_quant=wq)
        self.act3 = QuantReLU(act_quant=Uint8ActPerTensorFloat, return_quant_tensor=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = QuantLinear(c3 * 4, 4, bias=True, weight_quant=Int8WeightPerTensorFloat)

    def forward(self, x):
        x = self.pool(self.act1(self.conv1(x)))
        x = self.pool(self.act2(self.conv2(x)))
        x = self.pool(self.act3(self.conv3(x)))
        return self.fc(torch.flatten(x, 1))


def _fold_bn(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s.view(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * s
    return w, b


def build_from_float(ckpt_path):
    """Load a float Cnn4 checkpoint and return a QuantCnn initialised with folded weights."""
    ck = torch.load(ckpt_path, map_location="cpu")
    wm = ck["width_mult"]
    fm = Cnn4(wm, ck["mean"], ck["std"])
    fm.load_state_dict(ck["state_dict"])
    fm.eval()
    q = QuantCnn(wm)
    with torch.no_grad():
        w, b = _fold_bn(fm.conv1, fm.bn1)
        mean = fm.mean.view(1, 3, 1, 1)
        std = fm.std.view(1, 3, 1, 1)
        b = b - (w * mean / std).sum((1, 2, 3))       # input mean folded into the bias
        w = w / std                                   # input std folded into the weights
        q.conv1.weight.copy_(w); q.conv1.bias.copy_(b)
        for qc, fc_, bn in ((q.conv2, fm.conv2, fm.bn2), (q.conv3, fm.conv3, fm.bn3)):
            w, b = _fold_bn(fc_, bn)
            qc.weight.copy_(w); qc.bias.copy_(b)
        q.fc.weight.copy_(fm.fc.weight); q.fc.bias.copy_(fm.fc.bias)
    return q, fm


def to_grid(x):
    """Round a float [0,1] image to the uint8 grid k/255."""
    return torch.round(x * 255.0) / 255.0


@torch.no_grad()
def evaluate(model, x, y, bs=500):
    model.eval()
    correct = 0
    for k in range(0, len(x), bs):
        out = model(x[k:k + bs].float() / 255.0)
        correct += (out.argmax(1) == y[k:k + bs]).sum().item()
    return correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--float-ckpt", default=os.path.join(OUT, "float_best_w2.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default=os.path.join(OUT, "qat_best_w2.pt"))
    ap.add_argument("--teacher", default="", help="teacher checkpoint for distillation")
    ap.add_argument("--kd-alpha", type=float, default=0.9)
    ap.add_argument("--kd-t", type=float, default=4.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = load_splits()
    xtr, ytr = (t.to(dev) for t in s["train"])
    xva, yva = (t.to(dev) for t in s["val"])
    xte, yte = (t.to(dev) for t in s["test"])

    q, fm = build_from_float(args.float_ckpt)
    fm = fm.to(dev)
    q = q.to(dev)
    teacher = None
    if args.teacher:
        from l02_lgn import load_teacher
        teacher, tva = load_teacher(args.teacher, dev)
        print(f"teacher {args.teacher} (val {tva:.4f}), alpha {args.kd_alpha}, T {args.kd_t}")
    fa = evaluate(fm, xte, yte)
    print(f"float test accuracy (reference): {fa * 100:.2f}%")

    opt = torch.optim.Adam(q.parameters(), lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps)
    best, t0 = -1.0, time.time()
    for ep in range(1, args.epochs + 1):
        q.train()
        perm = torch.randperm(len(xtr), device=dev)
        tl = 0.0
        for k in range(0, len(xtr), args.bs):
            idx = perm[k:k + args.bs]
            xb = to_grid(augment(xtr[idx].float() / 255.0))
            if teacher is None:
                loss = F.cross_entropy(q(xb), ytr[idx])
            else:
                with torch.no_grad():
                    tl_ = teacher(xb)
                loss = kd_loss(q(xb), tl_, ytr[idx], args.kd_alpha, args.kd_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(idx)
        va = evaluate(q, xva, yva)
        if va > best:
            best = va
            torch.save({"state_dict": q.state_dict(), "width_mult": q.fc.in_features // 128,
                        "epoch": ep, "val_acc": va}, args.out)
        print(f"ep {ep:3d}  train_loss {tl / len(xtr):.4f}  val_acc {va:.4f}  best {best:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)

    ck = torch.load(args.out, map_location=dev)
    q.load_state_dict(ck["state_dict"])
    ta = evaluate(q, xte, yte)
    print(f"QAT_DONE best_epoch={ck['epoch']} val_acc={ck['val_acc']:.4f} "
          f"fake-quant test accuracy={ta * 100:.2f}% (float {fa * 100:.2f}%) ckpt={args.out}")


if __name__ == "__main__":
    main()
