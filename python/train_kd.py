"""M01+ - Train the float network with knowledge distillation from a wider teacher.

Same data, split, augmentation, optimizer and schedule as train_float.py; only the loss
changes when --teacher is given (Hinton et al. 2015, "Distilling the Knowledge in a Neural
Network", arXiv:1503.02531; used as a training trick in He et al., "Bag of Tricks for Image
Classification", CVPR 2019, arXiv:1812.01187):

    loss = (1 - alpha) * CE(student, y) + alpha * T^2 * KL(softmax(teacher/T) || softmax(student/T))

The teacher sees the same augmented batch and is never updated. Without --teacher the script
trains exactly like train_float.py (useful to repeat the baseline with other seeds).

Teacher : python python/train_kd.py --width-mult 4 --epochs 60 --out python/out/float_teacher_w4.pt
Student : python python/train_kd.py --width-mult 2 --epochs 60 --teacher python/out/float_teacher_w4.pt \
              --out python/out/float_kd_w2.pt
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
from train_float import augment, evaluate  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def kd_loss(s_logits, t_logits, y, alpha, temp):
    """Hinton KD loss; alpha = 0 gives plain cross-entropy."""
    ce = F.cross_entropy(s_logits, y)
    if alpha == 0.0 or t_logits is None:
        return ce
    kl = F.kl_div(F.log_softmax(s_logits / temp, 1), F.softmax(t_logits / temp, 1),
                  reduction="batchmean")
    return (1.0 - alpha) * ce + alpha * temp * temp * kl


def load_float(path, dev):
    ck = torch.load(path, map_location="cpu")
    m = Cnn4(ck["width_mult"], ck["mean"], ck["std"])
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-mult", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--teacher", default="", help="float checkpoint of the teacher (optional)")
    ap.add_argument("--alpha", type=float, default=0.7, help="weight of the KD term")
    ap.add_argument("--temp", type=float, default=4.0, help="KD temperature")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = load_splits()
    xtr, ytr = s["train"][0].to(dev), s["train"][1].to(dev)
    xva, yva = s["val"][0].to(dev), s["val"][1].to(dev)
    xte, yte = s["test"][0].to(dev), s["test"][1].to(dev)

    teacher = load_float(args.teacher, dev) if args.teacher else None
    if teacher is not None:
        ta, _ = evaluate(teacher, xte, yte)
        print(f"teacher {args.teacher}: width_mult {teacher.width_mult}, test {ta * 100:.2f}%")

    mean = (xtr.float() / 255).mean((0, 2, 3)).tolist()
    std = (xtr.float() / 255).std((0, 2, 3)).tolist()
    model = Cnn4(args.width_mult, mean, std).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps)

    hist, best, t0 = [], -1.0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        tl = 0.0
        for k in range(0, len(xtr), args.bs):
            idx = perm[k:k + args.bs]
            xb = augment(xtr[idx].float() / 255.0)
            with torch.no_grad():
                tlog = teacher(xb) if teacher is not None else None
            loss = kd_loss(model(xb), tlog, ytr[idx], args.alpha if teacher else 0.0, args.temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(idx)
        va, vl = evaluate(model, xva, yva)
        hist.append({"epoch": ep, "train_loss": tl / len(xtr), "val_loss": vl, "val_acc": va})
        if va > best:
            best = va
            torch.save({"state_dict": model.state_dict(), "width_mult": args.width_mult,
                        "mean": mean, "std": std, "epoch": ep, "val_acc": va,
                        "seed": args.seed, "teacher": args.teacher, "alpha": args.alpha,
                        "temp": args.temp}, args.out)
        if ep % 10 == 0 or ep == args.epochs:
            print(f"ep {ep:3d}  train_loss {tl / len(xtr):.4f}  val {va:.4f}  best {best:.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)

    m = load_float(args.out, dev)
    ta, _ = evaluate(m, xte, yte)
    ck = torch.load(args.out, map_location="cpu")
    res = {"out": args.out, "width_mult": args.width_mult, "seed": args.seed,
           "teacher": args.teacher, "alpha": args.alpha if teacher else 0.0, "temp": args.temp,
           "epochs": args.epochs, "best_epoch": ck["epoch"], "val_acc": ck["val_acc"],
           "test_acc": ta, "hist": hist}
    with open(args.out.replace(".pt", ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"KD_TRAIN_DONE test={ta * 100:.2f}% val={ck['val_acc'] * 100:.2f}% "
          f"best_epoch={ck['epoch']} ckpt={args.out}")


if __name__ == "__main__":
    main()
