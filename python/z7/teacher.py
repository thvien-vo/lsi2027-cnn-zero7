"""Float teachers for knowledge distillation (run on the PC only, never deployed).

Architectures:
  resnet : ResNet-18 for 32x32 (same layout and checkpoint format as the L02 teacher
           python/out/l02_teacher.pt, so that checkpoint can be reused directly)
  wrn    : WideResNet-depth-k (default WRN-16-4), Zagoruyko & Komodakis 2016
Teachers may be 4-class or 10-class; a 10-class teacher gives the 4 animal logits
(cat, dog, deer, horse = CIFAR-10 indices 3, 5, 4, 7) to the student.
Training uses the same split as the students (the 4-class val images never train the teacher).

Usage:
  python python/z7/teacher.py --arch wrn --classes 10 --epochs 200 --out python/out/z7/teacher_wrn16_4_c10.pt
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from augment import flip_shift  # noqa: E402
from z7data import load  # noqa: E402
from models import ANIMAL_IDX_10  # noqa: E402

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


class WideBlock(nn.Module):
    def __init__(self, cin, cout, stride, drop):
        super().__init__()
        self.b1 = nn.BatchNorm2d(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.drop = drop
        self.sc = None if (stride == 1 and cin == cout) else nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.b1(x))
        y = self.c1(o)
        y = F.relu(self.b2(y))
        if self.drop > 0:
            y = F.dropout(y, self.drop, self.training)
        y = self.c2(y)
        return y + (x if self.sc is None else self.sc(o))


class WideResNet(nn.Module):
    def __init__(self, depth=16, k=4, n_cls=4, drop=0.0):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        ch = [16, 16 * k, 32 * k, 64 * k]
        self.stem = nn.Conv2d(3, ch[0], 3, 1, 1, bias=False)
        blocks, c = [], ch[0]
        for g, stride in zip(range(3), (1, 2, 2)):
            for i in range(n):
                blocks.append(WideBlock(c, ch[g + 1], stride if i == 0 else 1, drop))
                c = ch[g + 1]
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(c)
        self.fc = nn.Linear(c, n_cls)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = F.relu(self.bn(self.blocks(self.stem(x))))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def build(arch, n_cls, width=64, depth=16, k=4):
    if arch == "resnet":
        return ResNet(width, n_cls)
    if arch == "wrn":
        return WideResNet(depth, k, n_cls)
    raise ValueError(arch)


def load_teacher(path, device):
    """Returns (model, n_cls). Accepts the L02 teacher format {'arch','width','state_dict'}."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    n_cls = int(ck.get("classes", 4))
    m = build(ck.get("arch", "resnet"), n_cls, ck.get("width", 64), ck.get("depth", 16), ck.get("k", 4))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), n_cls


def animal_logits(logits, n_cls):
    return logits[:, ANIMAL_IDX_10] if n_cls == 10 else logits


@torch.no_grad()
def val_acc4(m, n_cls, x, y, dev, bs=500):
    m.eval()
    ok = 0
    for i in range(0, len(x), bs):
        out = animal_logits(m(x[i:i + bs].to(dev).float() / 255), n_cls)
        ok += (out.argmax(1).cpu() == y[i:i + bs]).sum().item()
    return ok / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resnet", "wrn"], default="wrn")
    ap.add_argument("--classes", type=int, choices=[4, 10], default=10)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--data-npz", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(args.seed)
    dev = args.device
    s = load(args.classes, args.data_npz)
    xtr, ytr = s["train"][0].to(dev), s["train"][1].to(dev)
    xva, yva = s["val"]
    m = build(args.arch, args.classes, args.width, args.depth, args.k).to(dev)
    opt = torch.optim.SGD(m.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.15)
    print(f"teacher {args.arch} classes={args.classes} train={len(xtr)} val4={len(xva)} seed={args.seed} "
          f"params={sum(p.numel() for p in m.parameters()):,}", flush=True)
    best, t0 = -1.0, time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for ep in range(1, args.epochs + 1):
        m.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), args.bs):
            b = perm[i:i + args.bs]
            xb = flip_shift(xtr[b].float() / 255, 4)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev.startswith("cuda")):
                loss = F.cross_entropy(m(xb).float(), ytr[b], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        va = val_acc4(m, args.classes, xva, yva, dev)
        tag = ""
        if va > best:
            best, tag = va, " *"
            torch.save({"arch": args.arch, "width": args.width, "depth": args.depth, "k": args.k,
                        "classes": args.classes, "state_dict": m.state_dict(), "epoch": ep,
                        "val4_acc": va, "seed": args.seed}, args.out)
        print(f"ep {ep:3d} val4 {va * 100:.2f}% best {best * 100:.2f}%{tag} {time.time() - t0:.0f}s", flush=True)
    print(f"TEACHER_DONE best_val4={best * 100:.2f}% ckpt={args.out}")


if __name__ == "__main__":
    main()
