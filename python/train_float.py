"""M01 step 3 - Train the float network on the 4 CIFAR-10 classes.

GPU augmentation: horizontal flip, 32x32 crop with padding 4, mild brightness change.
Adam + cosine LR; the best model by validation accuracy is saved (no augmentation on val).
Optional knowledge distillation (--teacher, e.g. the L02 ResNet-18 python/out/l02_teacher.pt):
loss = (1 - a) * CE + a * T^2 * KL(student/T || teacher/T). The teacher only runs on the PC.
Usage: python python/train_float.py --width-mult 1 --epochs 60
       python python/train_float.py --width-mult 2 --epochs 150 --teacher python/out/l02_teacher.pt --tag _w2_kd
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import SEED, load_splits  # noqa: E402
from model import Cnn4  # noqa: E402


def kd_loss(out, tl, y, alpha, t):
    """Cross entropy mixed with the soft-target KL divergence of Hinton et al. (2015)."""
    kd = F.kl_div(F.log_softmax(out / t, 1), F.softmax(tl / t, 1), reduction="batchmean") * t * t
    return (1 - alpha) * F.cross_entropy(out, y) + alpha * kd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def augment(x):
    """x: float [0,1] N,3,32,32 on the GPU."""
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    x = torch.where(flip.view(n, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (n,), device=x.device)
    j = torch.randint(0, 9, (n,), device=x.device)
    ar = torch.arange(32, device=x.device)
    rows = (i.view(n, 1) + ar.view(1, 32))             # n,32
    cols = (j.view(n, 1) + ar.view(1, 32))
    x = xp[torch.arange(n, device=x.device).view(n, 1, 1, 1),
           torch.arange(3, device=x.device).view(1, 3, 1, 1),
           rows.view(n, 1, 32, 1), cols.view(n, 1, 1, 32)]
    gain = 1.0 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4   # +-20%
    return (x * gain).clamp(0, 1)


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    correct, loss = 0, 0.0
    for k in range(0, len(x), bs):
        xb = x[k:k + bs].float() / 255.0
        out = model(xb)
        loss += F.cross_entropy(out, y[k:k + bs], reduction="sum").item()
        correct += (out.argmax(1) == y[k:k + bs]).sum().item()
    return correct / len(x), loss / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-mult", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--teacher", default="", help="teacher checkpoint for distillation")
    ap.add_argument("--kd-alpha", type=float, default=0.9)
    ap.add_argument("--kd-t", type=float, default=4.0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = load_splits()
    xtr, ytr = s["train"][0].to(dev), s["train"][1].to(dev)
    xva, yva = s["val"][0].to(dev), s["val"][1].to(dev)

    mean = (xtr.float() / 255).mean((0, 2, 3)).tolist()
    std = (xtr.float() / 255).std((0, 2, 3)).tolist()
    model = Cnn4(args.width_mult, mean, std).to(dev)
    teacher = None
    if args.teacher:
        from l02_lgn import load_teacher
        teacher, tva = load_teacher(args.teacher, dev)
        print(f"teacher {args.teacher} (val {tva:.4f}), alpha {args.kd_alpha}, T {args.kd_t}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps_per_ep)

    name = f"float_best{args.tag}.pt" if args.tag else (
        "float_best.pt" if args.width_mult == 1 else f"float_best_w{args.width_mult}.pt")
    path = os.path.join(OUT, name)
    hist, best = [], -1.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        tl, tc = 0.0, 0
        for k in range(0, len(xtr), args.bs):
            idx = perm[k:k + args.bs]
            xb = augment(xtr[idx].float() / 255.0)
            yb = ytr[idx]
            out = model(xb)
            if teacher is None:
                loss = F.cross_entropy(out, yb)
            else:
                with torch.no_grad():
                    tl_ = teacher(xb)
                loss = kd_loss(out, tl_, yb, args.kd_alpha, args.kd_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == yb).sum().item()
        va_acc, va_loss = evaluate(model, xva, yva)
        hist.append({"epoch": ep, "train_loss": tl / len(xtr), "train_acc": tc / len(xtr),
                     "val_loss": va_loss, "val_acc": va_acc})
        if va_acc > best:
            best = va_acc
            torch.save({"state_dict": model.state_dict(), "width_mult": args.width_mult,
                        "mean": mean, "std": std, "epoch": ep, "val_acc": va_acc}, path)
        print(f"ep {ep:3d}  train_loss {tl / len(xtr):.4f} acc {tc / len(xtr):.4f}  "
              f"val_loss {va_loss:.4f} acc {va_acc:.4f}  best {best:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)
    hp = os.path.join(OUT, name.replace(".pt", "_hist.json"))
    with open(hp, "w") as f:
        json.dump(hist, f)
    print(f"TRAIN_DONE best_val_acc={best:.4f} ckpt={path}")


if __name__ == "__main__":
    main()
