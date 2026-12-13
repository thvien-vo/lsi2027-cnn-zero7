"""L02 - A stronger float teacher for knowledge distillation into the logic gate network.

The teacher only runs on the PC during L02 training; it is never deployed on the ZERO7.
The M01 CNN (python/out/float_best_w2.pt, val 82.2%) is small on purpose (it must fit the
FPGA); a larger ResNet teacher gives better soft labels.

Arch "resnet": ResNet-18 layout for 32x32 images (He et al. 2016, CIFAR variant), widths
w, 2w, 4w, 8w. Input: float [0,1] N,3,32,32 (normalisation inside, as python/model.py Cnn4).

Usage:
  python python/l02_teacher.py --device cuda --epochs 120         # -> python/out/l02_teacher.pt
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "python", "out", "l02_teacher.pt")
MEAN = (0.4926, 0.4669, 0.4071)
STD = (0.2426, 0.2374, 0.2438)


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

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class ResNet(nn.Module):
    def __init__(self, w=64, n_cls=4):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        layers, c = [], w
        for i, m in enumerate([1, 2, 4, 8]):
            layers += [Block(c, w * m, 1 if i == 0 else 2), Block(w * m, w * m, 1)]
            c = w * m
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(c, n_cls)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.layers(self.stem(x))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def build(arch="resnet", width=64):
    assert arch == "resnet", arch
    return ResNet(width)


@torch.no_grad()
def accuracy(m, x, y, dev, bs=500):
    m.eval()
    ok = 0
    for i in range(0, len(x), bs):
        ok += (m(x[i:i + bs].to(dev).float() / 255).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return ok / len(x)


def main():
    from data import load_splits
    from l02_lgn import augment
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    torch.manual_seed(2027)
    dev = args.device
    s = load_splits()
    (xtr, ytr), (xva, yva), (xte, yte) = s["train"], s["val"], s["test"]
    m = build("resnet", args.width).to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    xd, yd = xtr.to(dev), ytr.to(dev)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        m.train()
        t0 = time.time()
        perm = torch.randperm(len(xd), device=dev)
        for i in range(0, len(xd), args.bs):
            b = perm[i:i + args.bs]
            xb = augment(xd[b]).float() / 255
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.startswith("cuda")):
                loss = F.cross_entropy(m(xb).float(), yd[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        va = accuracy(m, xva, yva, dev)
        tag = ""
        if va > best:
            best = va
            torch.save({"arch": "resnet", "width": args.width, "state_dict": m.state_dict(),
                        "val_acc": va, "epoch": ep}, args.out)
            tag = " *"
        print(f"epoch {ep:3d} loss {loss.item():.3f} val {va * 100:.2f}% {time.time() - t0:.0f}s{tag}", flush=True)
    ck = torch.load(args.out, map_location=dev)
    m.load_state_dict(ck["state_dict"])
    te = accuracy(m, xte, yte, dev)
    print(f"TEACHER best epoch {ck['epoch']} val {ck['val_acc'] * 100:.2f}% test {te * 100:.2f}% -> {args.out}")


if __name__ == "__main__":
    main()
