"""M02+ - Quantization-aware training with KD, learned step size and weight formats
INT8 / INT4 / PoT4 / APoT4, plus integer export and a bit-exact golden check.

Same folded network, data split, augmentation and uint8 input grid as python/qat.py. The
quantizers are written out here (plain PyTorch, straight-through estimator) instead of Brevitas
so that non-uniform weight grids are possible. Every format stores INTEGER weights that fit in
int8, so the existing integer golden model (golden.py) and the rtl/mem file format are reused
unchanged:

  --wfmt int8   uniform, [-127, 127]                          (spec section 3, baseline)
  --wfmt int4   uniform, [-8, 7]                              (M02.2 W4A8)
  --wfmt pot4   power of two: {0, +-1, +-2, ..., +-64}         one shift per weight
                (Miyashita 2016; Przewlocka-Rus et al. 2022, arXiv:2203.05025)
  --wfmt apot4  additive powers of two, 2 terms:
                {0, +-1, +-4, +-8, +-9, +-12, +-16, +-24}      two shifts + one add per weight
                (Li, Dong, Wang, "Additive Powers-of-Two Quantization", ICLR 2020, arXiv:1909.13144)

  PoT4 / APoT4 use 1 sign bit + 3 code bits = 4 bits per weight, like INT4.

Training techniques (each one switchable):
  * learned step size for weights (per output channel; per tensor for fc, spec v3) and for the
    uint8 activations (per tensor): LSQ, Esser et al. ICLR 2020, arXiv:1902.08153.
  * knowledge distillation from a float teacher during QAT (--teacher, --alpha, --temp):
    Hinton et al. 2015 (arXiv:1503.02531); QAT + KD as in SQAKD (Zhao & Zhao, AISTATS 2024,
    arXiv:2403.11106) and QAT-KD for small quantized models (Rehman et al., ACML 2025,
    arXiv:2509.20854).
  * oscillation dampening (--damp): Nagel et al., "Overcoming Oscillations in
    Quantization-Aware Training", ICML 2022, arXiv:2203.11086. Adds
    lambda(t) * mean((w/s - q(w/s))^2) with q detached, lambda ramped linearly from 0.

After training, the best checkpoint (by validation accuracy) is exported to --mem-dir in the
rtl/mem format (int8 weights, int32 bias, per-channel (M, n)), then golden.infer runs on the
4,000 test images. Reported: fake-quant accuracy, integer golden accuracy, label agreement.

Example:
  python python/qat_plus.py --float-ckpt python/out/float_best_w2.pt --wfmt pot4 \
      --teacher python/out/plus/teacher_w4_s2027.pt --damp 0.1 --tag pot4_kd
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
from data import SEED, load_splits  # noqa: E402
from export import choose_mn  # noqa: E402
import golden  # noqa: E402
from golden import infer, load_params  # noqa: E402
from model import Cnn4  # noqa: E402
from train_float import augment  # noqa: E402
from train_kd import kd_loss, load_float  # noqa: E402

PY = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(PY, "out", "plus")
INPUT_SCALE = 1.0 / 255.0

# integer weight levels (magnitudes) of every format; signed levels are +-these
LEVELS = {
    "int8": None,                                   # uniform [-127, 127]
    "int4": None,                                   # uniform [-8, 7]
    "pot4": [0, 1, 2, 4, 8, 16, 32, 64],
    "apot4": [0, 1, 4, 8, 9, 12, 16, 24],           # {0,1,4,16} + {0,8}, scaled to integers
}
UNIFORM_RANGE = {"int8": (-127, 127), "int4": (-8, 7)}


def grad_scale(x, g):
    """Forward: x. Backward: gradient multiplied by g (LSQ step-size gradient scaling)."""
    return (x - x * g).detach() + x * g


def round_ste(x):
    return (x.round() - x).detach() + x


class WeightQuant(nn.Module):
    """Fake-quantizes a weight tensor: w_q = s * q, q integer on the format's grid."""

    def __init__(self, fmt, n_scales):
        super().__init__()
        self.fmt = fmt
        if fmt in UNIFORM_RANGE:
            self.qn, self.qp = UNIFORM_RANGE[fmt]
            self.levels = None
        else:
            mags = torch.tensor(LEVELS[fmt], dtype=torch.float32)
            lv = torch.cat([-mags.flip(0)[:-1], mags])            # signed, sorted
            self.register_buffer("levels", lv)
            self.register_buffer("mids", (lv[1:] + lv[:-1]) / 2)
            self.qn, self.qp = float(lv[0]), float(lv[-1])
        self.scale = nn.Parameter(torch.ones(n_scales))
        self.register_buffer("initialised", torch.tensor(False))

    def step(self):
        """Positive step size (LSQ can push the raw parameter through zero)."""
        return self.scale.abs() + 1e-8

    def _view(self, w, s=None):
        s = self.step() if s is None else s
        return s.view(-1, *([1] * (w.dim() - 1))) if s.numel() > 1 else s

    def init_from(self, w):
        with torch.no_grad():
            m = w.abs().reshape(self.scale.numel(), -1).amax(1) if self.scale.numel() > 1 else w.abs().max().view(1)
            self.scale.copy_((m / self.qp).clamp_min(1e-8))
            self.initialised.fill_(True)

    def project(self, u):
        """Nearest grid point of u (already divided by the scale and clipped)."""
        if self.levels is None:
            return u.round()
        return self.levels[torch.bucketize(u, self.mids)]

    def forward(self, w, return_parts=False):
        if not bool(self.initialised):
            self.init_from(w)
        g = 1.0 / math.sqrt(w.numel() / self.scale.numel() * max(abs(self.qn), self.qp))
        s = self._view(w, grad_scale(self.step(), g))
        u = (w / s).clamp(self.qn, self.qp)
        q = u + (self.project(u) - u).detach()
        wq = q * s
        if return_parts:
            return wq, u, self.project(u.detach())
        return wq

    @torch.no_grad()
    def integer(self, w):
        s = self._view(w)
        return self.project((w / s).clamp(self.qn, self.qp)).round().long()


class ActQuant(nn.Module):
    """ReLU + uint8 fake quantization with a learned per-tensor scale (LSQ)."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("initialised", torch.tensor(False))

    def forward(self, x):
        x = torch.relu(x)
        if not bool(self.initialised):
            with torch.no_grad():
                self.scale.copy_(torch.quantile(x.flatten()[:200000], 0.9999).clamp_min(1e-3) / 255)
                self.initialised.fill_(True)
        g = 1.0 / math.sqrt(x[0].numel() * 255)
        s = grad_scale(self.scale.abs() + 1e-8, g)
        return round_ste((x / s).clamp(0, 255)) * s


class QNet(nn.Module):
    """Folded Cnn4 (BN and input normalisation inside conv1) with fake-quantized weights."""

    def __init__(self, width_mult, wfmt):
        super().__init__()
        c1, c2, c3 = 8 * width_mult, 16 * width_mult, 32 * width_mult
        self.width_mult = width_mult
        self.conv1, self.conv2, self.conv3 = (nn.Conv2d(3, c1, 3), nn.Conv2d(c1, c2, 3),
                                              nn.Conv2d(c2, c3, 3))
        self.fc = nn.Linear(c3 * 4, 4)
        self.wq = nn.ModuleDict({"conv1": WeightQuant(wfmt, c1), "conv2": WeightQuant(wfmt, c2),
                                 "conv3": WeightQuant(wfmt, c3), "fc": WeightQuant(wfmt, 1)})
        self.act = nn.ModuleList([ActQuant(), ActQuant(), ActQuant()])
        self.pool = nn.MaxPool2d(2, 2)

    def layers(self):
        return {"conv1": self.conv1, "conv2": self.conv2, "conv3": self.conv3, "fc": self.fc}

    def forward(self, x):
        for i, k in enumerate(("conv1", "conv2", "conv3")):
            c = self.layers()[k]
            x = self.pool(self.act[i](F.conv2d(x, self.wq[k](c.weight), c.bias)))
        return F.linear(torch.flatten(x, 1), self.wq["fc"](self.fc.weight), self.fc.bias)

    def damp_loss(self):
        tot = 0.0
        for k, layer in self.layers().items():
            _, u, q = self.wq[k](layer.weight, return_parts=True)
            tot = tot + ((u - q) ** 2).mean()
        return tot / 4


def fold_from_float(path, wfmt):
    """Fold BN and the input normalisation into the convs (same maths as qat.build_from_float)."""
    ck = torch.load(path, map_location="cpu")
    fm = Cnn4(ck["width_mult"], ck["mean"], ck["std"])
    fm.load_state_dict(ck["state_dict"])
    fm.eval()
    q = QNet(ck["width_mult"], wfmt)

    def fold(conv, bn):
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        return conv.weight * s.view(-1, 1, 1, 1), bn.bias - bn.running_mean * s

    with torch.no_grad():
        w, b = fold(fm.conv1, fm.bn1)
        mean, std = fm.mean.view(1, 3, 1, 1), fm.std.view(1, 3, 1, 1)
        b = b - (w * mean / std).sum((1, 2, 3))
        w = w / std
        q.conv1.weight.copy_(w); q.conv1.bias.copy_(b)
        for qc, fc_, bn in ((q.conv2, fm.conv2, fm.bn2), (q.conv3, fm.conv3, fm.bn3)):
            w, b = fold(fc_, bn)
            qc.weight.copy_(w); qc.bias.copy_(b)
        q.fc.weight.copy_(fm.fc.weight); q.fc.bias.copy_(fm.fc.bias)
        for k, layer in q.layers().items():
            q.wq[k].init_from(layer.weight)
    return q


def to_grid(x):
    return torch.round(x * 255.0) / 255.0


@torch.no_grad()
def predict(model, x, bs=500):
    model.eval()
    return torch.cat([model(x[k:k + bs].float() / 255.0).argmax(1) for k in range(0, len(x), bs)])


def _write_mem(path, values, digits):
    mask = (1 << (4 * digits)) - 1
    with open(path, "w", newline="\n") as f:
        for v in values:
            f.write(f"{int(v) & mask:0{digits}x}\n")


@torch.no_grad()
def export_mem(q, mem_dir, wfmt):
    """Write int8 weights, int32 biases and (M, n) in the rtl/mem format (export.py)."""
    os.makedirs(mem_dir, exist_ok=True)
    q.eval()
    s_in = INPUT_SCALE
    meta = {"format": {"weights": f"int8 container, values on the {wfmt} grid",
                       "requant": "y = clamp((acc*M + (n>0 ? 1<<(n-1) : 0)) >> n, 0, 255)"},
            "layers": {}}
    for i, (name, layer) in enumerate(q.layers().items()):
        wqz = q.wq[name]
        w_int = wqz.integer(layer.weight).cpu().numpy().astype(np.int64)
        s_w = wqz.step().detach().double().cpu().numpy().reshape(-1)
        if s_w.size == 1:
            s_w = np.repeat(s_w, w_int.shape[0])
        assert -127 <= w_int.min() and w_int.max() <= 127
        if wfmt in LEVELS and LEVELS[wfmt] is not None:
            assert set(np.abs(w_int).ravel().tolist()) <= set(LEVELS[wfmt]), name
        b_int = np.round(layer.bias.detach().double().cpu().numpy() / (s_in * s_w)).astype(np.int64)
        wf = w_int.reshape(w_int.shape[0], -1)
        bound = int((np.abs(wf).sum(1) * 255 + np.abs(b_int)).max())
        assert bound < 2 ** 31, (name, bound)
        _write_mem(os.path.join(mem_dir, f"{name}_w.mem"), w_int.reshape(-1), 2)
        _write_mem(os.path.join(mem_dir, f"{name}_b.mem"), b_int, 8)
        entry = {"shape": list(w_int.shape), "s_in": s_in, "s_w": s_w.tolist(), "acc_bound": bound}
        if name != "fc":
            s_out = float(q.act[i].scale.detach().abs() + 1e-8)
            mn = [choose_mn(float(r)) for r in s_in * s_w / s_out]
            _write_mem(os.path.join(mem_dir, f"{name}_m.mem"), [m for m, _ in mn], 4)
            _write_mem(os.path.join(mem_dir, f"{name}_n.mem"), [n for _, n in mn], 2)
            entry.update({"s_out": s_out, "M": [m for m, _ in mn], "n": [n for _, n in mn]})
            s_in = s_out
        meta["layers"][name] = entry
    with open(os.path.join(mem_dir, "quant_params.json"), "w", newline="\n") as f:
        json.dump(meta, f, indent=1)


def golden_check(q, mem_dir, x, y):
    # golden.load_params(mem_dir) reads quant_params.json from mem_dir but the .mem files from
    # the module-level golden.MEM (rtl/mem), so point golden.MEM at mem_dir while loading.
    saved, golden.MEM = golden.MEM, mem_dir
    try:
        p = load_params(mem_dir)
    finally:
        golden.MEM = saved
    xn = x.cpu().numpy()
    g = np.concatenate([infer(xn[k:k + 500], p)[0] for k in range(0, len(xn), 500)])
    f = predict(q, x).cpu().numpy()
    yy = y.cpu().numpy()
    return {"fake_quant_acc": float((f == yy).mean()), "golden_acc": float((g == yy).mean()),
            "agreement": float((g == f).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--float-ckpt", default=os.path.join(PY, "out", "float_best_w2.pt"))
    ap.add_argument("--wfmt", choices=list(LEVELS), default="int8")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--teacher", default="")
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--temp", type=float, default=4.0)
    ap.add_argument("--damp", type=float, default=0.0, help="max lambda of oscillation dampening")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = load_splits()
    xtr, ytr = (t.to(dev) for t in s["train"])
    xva, yva = (t.to(dev) for t in s["val"])
    xte, yte = (t.to(dev) for t in s["test"])

    q = fold_from_float(args.float_ckpt, args.wfmt).to(dev)
    teacher = load_float(args.teacher, dev) if args.teacher else None
    with torch.no_grad():                                   # initialise the activation scales
        q.train()
        q(to_grid(xtr[:512].float() / 255.0))

    opt = torch.optim.Adam(q.parameters(), lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(xtr) / args.bs)
    total = args.epochs * steps
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
    ckpt = os.path.join(OUT, f"qat_{args.tag}.pt")
    best, t0, step, hist = -1.0, time.time(), 0, []
    for ep in range(1, args.epochs + 1):
        q.train()
        perm = torch.randperm(len(xtr), device=dev)
        for k in range(0, len(xtr), args.bs):
            idx = perm[k:k + args.bs]
            xa = augment(xtr[idx].float() / 255.0)
            xb = to_grid(xa)
            with torch.no_grad():
                tlog = teacher(xa) if teacher is not None else None
            loss = kd_loss(q(xb), tlog, ytr[idx], args.alpha if teacher else 0.0, args.temp)
            if args.damp > 0:
                loss = loss + args.damp * (step / total) * q.damp_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        va = float((predict(q, xva) == yva).float().mean())
        hist.append({"epoch": ep, "val_acc": va})
        if va > best:
            best = va
            torch.save({"state_dict": q.state_dict(), "width_mult": q.width_mult,
                        "wfmt": args.wfmt, "epoch": ep, "val_acc": va}, ckpt)

    ck = torch.load(ckpt, map_location=dev)
    q.load_state_dict(ck["state_dict"])
    mem_dir = os.path.join(OUT, f"mem_{args.tag}")
    export_mem(q, mem_dir, args.wfmt)
    res = golden_check(q, mem_dir, xte, yte)
    res.update({"tag": args.tag, "wfmt": args.wfmt, "seed": args.seed,
                "float_ckpt": args.float_ckpt, "teacher": args.teacher,
                "alpha": args.alpha if teacher else 0.0, "temp": args.temp, "damp": args.damp,
                "epochs": args.epochs, "lr": args.lr, "best_epoch": ck["epoch"],
                "val_acc": ck["val_acc"], "time_s": round(time.time() - t0), "hist": hist})
    with open(os.path.join(OUT, f"qat_{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"QATPLUS_DONE {args.tag}: val={ck['val_acc'] * 100:.2f}% "
          f"fake-quant test={res['fake_quant_acc'] * 100:.2f}% "
          f"golden test={res['golden_acc'] * 100:.2f}% agreement={res['agreement'] * 100:.2f}% "
          f"({res['time_s']}s)")


if __name__ == "__main__":
    main()
