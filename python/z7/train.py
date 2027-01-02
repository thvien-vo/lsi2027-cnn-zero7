"""Z7 training: float stage and LSQ quantization-aware stage. Never touches the test set.

Every run writes to python/out/z7/<run>/: train.log, config.json, history.json, best.pt,
result.json (val accuracy, sizes, time, GPU). Model selection is on the fixed 2,000-image
4-class val split only. The test set is opened once per final run by final_test.py.

Float stage (recipe step 1-3, 5):
  python python/z7/train.py float --arch z7m --seed 2027 --epochs 150 [--cinic FILE]
      [--teacher python/out/l02_teacher.pt --kd-alpha 0.7] [--augmix 0.3] [--classes 10]
LSQ QAT stage (step 4), from the best float checkpoint:
  python python/z7/train.py qat --init python/out/z7/<float run>/best.pt --epochs 60
The QAT stage selects the checkpoint by the val accuracy of the exact integer model.
"""

import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from augment import train_view  # noqa: E402
from intmodel import export_params, torch_int_accuracy  # noqa: E402
from models import ANIMAL_IDX_10, Z7Quant, arch_config, build_float, size_report  # noqa: E402
from teacher import animal_logits, load_teacher  # noqa: E402
from z7data import load, load_cinic, load_test_only  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "python", "out", "z7")


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(v) for v in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def gpu_name(dev):
    return torch.cuda.get_device_name(0) if dev.startswith("cuda") else f"cpu ({platform.processor() or 'x86'})"


@torch.no_grad()
def val_acc(model, x, y, dev, n_cls, bs=1000):
    model.eval()
    ok = 0
    for k in range(0, len(x), bs):
        out = model(x[k:k + bs].to(dev).float() / 255.0)
        if n_cls == 10 and out.shape[1] == 10:
            out = out[:, ANIMAL_IDX_10]
        ok += (out.argmax(1).cpu() == y[k:k + bs]).sum().item()
    return ok / len(x)


def kd_loss(s_logits, t_logits, y, alpha, T, ls):
    ce = F.cross_entropy(s_logits, y, label_smoothing=ls)
    if alpha <= 0:
        return ce
    kl = F.kl_div(F.log_softmax(s_logits / T, 1), F.softmax(t_logits / T, 1), reduction="batchmean")
    return (1 - alpha) * ce + alpha * T * T * kl


def make_run_dir(args, kind):
    if args.run:
        name = args.run
    else:
        w = "-".join(str(v) for v in arch_config(args.arch, args.widths)["widths"]) if kind == "float" else ""
        parts = [kind, args.arch, w, f"c{args.classes}" if args.classes == 10 else "",
                 "cinic" if args.cinic else "", "kd" if args.teacher else "",
                 f"am{args.augmix:g}" if args.augmix > 0 else "", f"s{args.seed}"]
        name = "_".join(p for p in parts if p)
    d = os.path.join(OUT, name)
    if os.path.exists(os.path.join(d, "result.json")) and not args.overwrite:
        raise SystemExit(f"{d} already has result.json (use --run NAME or --overwrite)")
    os.makedirs(d, exist_ok=True)
    return d, name


def batches(n, bs, dev):
    perm = torch.randperm(n, device=dev)
    for k in range(0, n, bs):
        yield perm[k:k + bs]


def load_train_data(args, log, dev):
    s = load(args.classes, args.data_npz)
    xtr, ytr = s["train"]
    xva, yva = s["val"]
    log(f"data: train {len(xtr)} ({args.classes}-class), val {len(xva)} (4-class, fixed split seed 2027 "
        f"of python/data.py)" + (f", data npz {args.data_npz}" if args.data_npz else ""))
    if args.cinic:
        if args.classes == 10:
            raise SystemExit("--cinic is for the 4-class runs (the extra set has 4-class labels)")
        xt, _ = load_test_only(args.data_npz)       # only used to REMOVE duplicates, never evaluated
        xc, yc = load_cinic(args.cinic, torch.cat([xva, xt]), log=log)
        xtr, ytr = torch.cat([xtr, xc]), torch.cat([ytr, yc])
        log(f"train after extra data: {len(xtr)} images, per class {torch.bincount(ytr, minlength=4).tolist()}")
    return xtr.to(dev), ytr.to(dev), xva, yva


def common_args(ap):
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--shift", type=int, default=4, help="max translation in pixels (task: 2-4)")
    ap.add_argument("--ls", type=float, default=0.1, help="label smoothing")
    ap.add_argument("--augmix", type=float, default=0.0, help="fraction of each batch through light AugMix")
    ap.add_argument("--augmix-sev", type=float, default=0.5)
    ap.add_argument("--teacher", default=None, help="teacher checkpoint (teacher.py / l02_teacher.pt format)")
    ap.add_argument("--kd-alpha", type=float, default=0.7)
    ap.add_argument("--kd-T", type=float, default=4.0)
    ap.add_argument("--cinic", default=None, help="extra 4-class npz (train_x, train_y), e.g. cinic10_imagenet_4cls.npz")
    ap.add_argument("--data-npz", default=None, help="offline data npz instead of CIFAR-10 (tests)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run", default=None, help="run folder name under python/out/z7/")
    ap.add_argument("--overwrite", action="store_true")


def stage_float(args):
    cfg = arch_config(args.arch, args.widths)
    sz = size_report(cfg)
    if not sz["fits_bit_limit"]:
        raise SystemExit(f"weight bits {sz['weight_bits']:,} > 0.9 Mbit limit: config dropped")
    d, name = make_run_dir(args, "float")
    log = Log(os.path.join(d, "train.log"))
    log("command: python " + " ".join(sys.argv))
    seed_all(args.seed)
    dev = args.device
    log(f"run {name}  device {gpu_name(dev)}  seed {args.seed}  torch {torch.__version__}")
    log(f"config {cfg} | params {sz['params']:,} | weight bits {sz['weight_bits']:,} | MACs {sz['macs']:,}")
    for r in sz["layers"]:
        log(f"  {r['layer']:6s} weights {r['weights']:7,}  bits {r['bits']:8,}  MACs {r['macs']:10,}  out {r['out_hw']}x{r['out_hw']}")
    xtr, ytr, xva, yva = load_train_data(args, log, dev)
    model = build_float(cfg, args.classes).to(dev)
    teacher, t_cls = (load_teacher(args.teacher, dev) if args.teacher else (None, None))
    if teacher is not None:
        log(f"teacher {args.teacher} ({t_cls}-class) alpha {args.kd_alpha} T {args.kd_T}")
        if args.classes == 4 and t_cls not in (4, 10):
            raise SystemExit("teacher must be 4- or 10-class")
    if args.opt == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"stage": "float", "args": vars(args), "cfg": cfg, "size": sz}, f, indent=1)
    best, hist, t0 = -1.0, [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tl, tc, nn_ = 0.0, 0, 0
        for idx in batches(len(xtr), args.bs, dev):
            xb = train_view(xtr[idx].float() / 255.0, args.shift, args.augmix, args.augmix_sev)
            yb = ytr[idx]
            out = model(xb)
            if teacher is not None:
                with torch.no_grad():
                    t = teacher(xb)
                if args.classes == 4:
                    t = animal_logits(t, t_cls)
                elif t_cls != 10:
                    raise SystemExit("a 10-class student needs a 10-class teacher")
                loss = kd_loss(out, t, yb, args.kd_alpha, args.kd_T, args.ls)
            else:
                loss = F.cross_entropy(out, yb, label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == yb).sum().item()
            nn_ += len(idx)
        va = val_acc(model, xva, yva, dev, args.classes)
        star = ""
        if va > best:
            best, star = va, " *"
            torch.save({"state_dict": model.state_dict(), "cfg": cfg, "classes": args.classes,
                        "epoch": ep, "val_acc": va, "seed": args.seed}, os.path.join(d, "best.pt"))
        hist.append({"epoch": ep, "loss": tl / nn_, "train_acc": tc / nn_, "val_acc": va})
        log(f"ep {ep:3d} loss {tl / nn_:.4f} train {tc / nn_ * 100:.2f}% val {va * 100:.2f}% "
            f"best {best * 100:.2f}%{star} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
    res = {"stage": "float", "run": name, "arch": args.arch, "cfg": cfg, "size": sz, "seed": args.seed,
           "classes": args.classes, "cinic": bool(args.cinic), "teacher": args.teacher,
           "augmix": args.augmix, "best_val": best, "best_epoch": max(hist, key=lambda h: h["val_acc"])["epoch"],
           "epochs": args.epochs, "minutes": (time.time() - t0) / 60, "device": gpu_name(dev),
           "command": "python " + " ".join(sys.argv)}
    with open(os.path.join(d, "history.json"), "w") as f:
        json.dump(hist, f)
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"FLOAT_DONE run={name} best_val={best * 100:.2f}% epoch={res['best_epoch']} ckpt={d}/best.pt")


def stage_qat(args):
    ck = torch.load(args.init, map_location="cpu", weights_only=True)
    cfg, n_cls = ck["cfg"], ck["classes"]
    fm = build_float(cfg, n_cls)
    fm.load_state_dict(ck["state_dict"])
    fm.eval()
    src = os.path.basename(os.path.dirname(os.path.abspath(args.init)))
    args.arch = args.arch or ("z7m" if cfg["padding"] else "z7s")
    args.classes = n_cls
    if not args.run:
        args.run = src.replace("float_", "qat_", 1) + (f"_{args.tag}" if args.tag else "")
    d, name = make_run_dir(args, "qat")
    log = Log(os.path.join(d, "train.log"))
    log("command: python " + " ".join(sys.argv))
    seed_all(args.seed)
    dev = args.device
    bits = {"conv1": args.w_bits[0], "conv2": args.w_bits[1], "conv3": args.w_bits[2], "fc": args.w_bits[3]}
    sz = size_report(cfg, bits)
    log(f"run {name}  from {args.init} (float val {ck['val_acc'] * 100:.2f}%)  device {gpu_name(dev)}  seed {args.seed}")
    log(f"weight bits conv1/conv2/conv3/fc = {args.w_bits} (range {'full' if args.full_range else 'symmetric'}), "
        f"act uint8 | total weight bits {sz['weight_bits']:,}")
    xtr, ytr, xva, yva = load_train_data(args, log, dev)
    keep = ANIMAL_IDX_10 if (n_cls == 10 and not args.qat_10class) else None
    if keep is not None:            # QAT directly on the 4 deployed outputs
        m4 = ytr.new_full((10,), -1)
        m4[torch.tensor(ANIMAL_IDX_10, device=dev)] = torch.arange(4, device=dev)
        sel = m4[ytr] >= 0
        xtr, ytr = xtr[sel], m4[ytr[sel]]
        log(f"10-class float model -> QAT on the 4 animal outputs only: {len(xtr)} train images")
    q = Z7Quant(fm, bits, args.full_range, keep_classes=keep).to(dev)
    calib = [xtr[i:i + 256].float() / 255.0 for i in range(0, min(len(xtr), 256 * 8), 256)]
    q.calibrate(calib)
    log("act steps after calibration: " + ", ".join(f"{a.s.item():.4f}" for a in q.acts()))
    teacher = None
    if args.teacher == "float":
        teacher, t_cls = fm.to(dev).eval(), n_cls
    elif args.teacher:
        teacher, t_cls = load_teacher(args.teacher, dev)
    if teacher is not None:
        log(f"QAT KD teacher {args.teacher} alpha {args.kd_alpha} T {args.kd_T}")
    fq0 = val_acc(q, xva, yva, dev, 4)
    int_val = (lambda: torch_int_accuracy(export_params(q), xva, yva, dev)) if not q.residual else None
    if int_val is None:
        log("residual network: no integer export yet -> checkpoint chosen by fake-quant val")
    hv0 = int_val() if int_val else fq0
    log(f"before QAT: fake-quant val {fq0 * 100:.2f}%  integer val {hv0 * 100:.2f}%")
    scales = [p_ for n_, p_ in q.named_parameters() if n_.endswith(".s")]
    others = [p_ for n_, p_ in q.named_parameters() if not n_.endswith(".s")]
    opt = torch.optim.AdamW([{"params": others, "weight_decay": args.wd},
                             {"params": scales, "weight_decay": 0.0, "lr": args.lr * args.scale_lr_mult}], lr=args.lr)
    steps = args.epochs * math.ceil(len(xtr) / args.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"stage": "qat", "args": vars(args), "cfg": cfg, "size": sz, "bits": bits}, f, indent=1)
    best, hist, t0 = -1.0, [], time.time()
    for ep in range(1, args.epochs + 1):
        q.train()
        tl, nn_ = 0.0, 0
        for idx in batches(len(xtr), args.bs, dev):
            xb = train_view(xtr[idx].float() / 255.0, args.shift, args.augmix, args.augmix_sev)
            xb = torch.round(xb * 255.0) / 255.0                      # the hardware sees uint8 pixels
            out = q(xb)
            if teacher is not None:
                with torch.no_grad():
                    t = teacher(xb)
                t = t[:, ANIMAL_IDX_10] if t.shape[1] == 10 else t
                loss = kd_loss(out, t, ytr[idx], args.kd_alpha, args.kd_T, args.ls)
            else:
                loss = F.cross_entropy(out, ytr[idx], label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for p_ in scales:
                    p_.clamp_(min=1e-6)
            tl += loss.item() * len(idx)
            nn_ += len(idx)
        fq = val_acc(q, xva, yva, dev, 4)
        hv = int_val() if int_val else fq
        star = ""
        if hv > best:
            best, star = hv, " *"
            torch.save({"state_dict": q.state_dict(), "cfg": cfg, "classes": n_cls, "bits": bits,
                        "full_range": args.full_range, "epoch": ep, "val_int": hv, "val_fq": fq,
                        "seed": args.seed, "float_init": os.path.abspath(args.init)}, os.path.join(d, "best.pt"))
        hist.append({"epoch": ep, "loss": tl / nn_, "val_fakequant": fq, "val_int": hv})
        log(f"ep {ep:3d} loss {tl / nn_:.4f} val fake-quant {fq * 100:.2f}% val integer {hv * 100:.2f}% "
            f"best {best * 100:.2f}%{star} {time.time() - t0:.0f}s")
    res = {"stage": "qat", "run": name, "arch": args.arch, "cfg": cfg, "size": sz, "bits": bits,
           "seed": args.seed, "classes": n_cls, "float_run": src, "float_val": ck["val_acc"],
           "teacher": args.teacher, "augmix": args.augmix, "cinic": bool(args.cinic),
           "best_val_int": best, "best_epoch": max(hist, key=lambda h: h["val_int"])["epoch"],
           "selected_by": "integer val" if int_val else "fake-quant val (residual)",
           "epochs": args.epochs, "minutes": (time.time() - t0) / 60, "device": gpu_name(dev),
           "command": "python " + " ".join(sys.argv)}
    with open(os.path.join(d, "history.json"), "w") as f:
        json.dump(hist, f)
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    log(f"QAT_DONE run={name} best_val_{'integer' if int_val else 'fakequant'}={best * 100:.2f}% epoch={res['best_epoch']} "
        f"(float val {ck['val_acc'] * 100:.2f}%) ckpt={d}/best.pt")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("float")
    common_args(f)
    f.add_argument("--arch", choices=["z7s", "z7m", "z7l"], default="z7m")
    f.add_argument("--widths", type=int, nargs=3, default=None, help="override c1 c2 c3")
    f.add_argument("--classes", type=int, choices=[4, 10], default=4)
    f.add_argument("--opt", choices=["sgd", "adamw"], default="sgd")
    f.add_argument("--lr", type=float, default=0.05)
    f.add_argument("--wd", type=float, default=5e-4)
    q = sub.add_parser("qat")
    common_args(q)
    q.set_defaults(epochs=60, arch=None, widths=None, classes=4)
    q.add_argument("--init", required=True, help="float best.pt")
    q.add_argument("--w-bits", type=int, nargs=4, default=[8, 4, 4, 8], help="conv1 conv2 conv3 fc")
    q.add_argument("--full-range", action="store_true", help="use -8..7 / -128..127 instead of symmetric")
    q.add_argument("--qat-10class", action="store_true", help="(reserved) keep 10 outputs during QAT")
    q.add_argument("--lr", type=float, default=2e-4)
    q.add_argument("--wd", type=float, default=0.0)
    q.add_argument("--scale-lr-mult", type=float, default=0.5)
    q.add_argument("--tag", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.stage == "float":
        stage_float(args)
    else:
        if args.qat_10class:
            raise SystemExit("--qat-10class is not implemented; 10-class models are quantized on 4 outputs")
        stage_qat(args)


if __name__ == "__main__":
    main()
