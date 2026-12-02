"""M02.2 - W4A8 quantization-aware training (Brevitas): int4 weights, uint8 activations.

Same network, data split, seed, optimizer and schedule as the INT8 QAT (python/qat.py), which
is left untouched. Only the weight quantizers change:
  * conv weights: signed int4, one scale per output channel, zero-point 0, range [-8, 7]
  * fc weights:   signed int4, ONE per-tensor scale (spec v3), zero-point 0, range [-8, 7]
  * activations:  unsigned uint8 [0, 255], per-tensor learned scale, zero-point 0 (unchanged)
  * bias and accumulator stay float here; they are int32 only in the later integer pipeline.
Pass --narrow-range to use [-7, 7] instead of [-8, 7] (symmetric, for comparison only).
Weight scale (--scale):
  stats   (default, same as the INT8 run): scale = max|w| / 8 recomputed from the weights at
          every forward pass, per output channel (conv) or per tensor (fc).
  learned (LSQ-style, Esser et al. 2019): the scale is a trainable parameter, initialised to
          max|w| / 8 at the first training forward pass (Brevitas PARAMETER_FROM_STATS) and then
          trained with the weights. Integer format, granularity and zero-point are unchanged.

IMPORTANT: everything in this file is FAKE quantization. The forward pass rounds weights and
activations to the integer grid but multiplies and accumulates in float32. Real integer
arithmetic (int32 accumulator, M/n requantization) belongs to the golden model, which is not
part of this step. Nothing here writes .mem files or touches rtl/, spec/ or the INT8 files.

Train : python python/qat_w4a8.py --float-ckpt python/out/float_best_w2.pt --epochs 20
        python python/qat_w4a8.py --float-ckpt python/out/float_best_w2.pt --epochs 20 --scale learned   (LSQ-style)
Eval  : python python/qat_w4a8.py --eval-only [--ckpt python/out/qat_w4a8_best_w2.pt]
Outputs (python/out/ is not tracked by git):
  python/out/qat_w4a8_best_w2.pt      best checkpoint by validation accuracy
  python/out/qat_w4a8_result.json     configuration, training log, test result, quantizer check
  reports/M02_2_w4a8.md               readable summary with the INT8 vs W4A8 table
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
from brevitas.nn import QuantConv2d, QuantLinear, QuantReLU
from brevitas.inject.enum import ScalingImplType
from brevitas.quant import Int8WeightPerChannelFloat, Int8WeightPerTensorFloat, Uint8ActPerTensorFloat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CLASS_NAMES, SEED, load_splits  # noqa: E402
from qat import QuantCnn, build_from_float, to_grid  # noqa: E402
from train_float import augment  # noqa: E402

PY = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PY)
OUT = os.path.join(PY, "out")
REPORTS = os.path.join(ROOT, "reports")
WEIGHT_BITS, ACT_BITS = 4, 8


# --- W4 weight quantizers: same injectors as the INT8 ones, only bit_width/narrow_range change ----
def weight_quant(per_channel, narrow_range, learned_scale):
    """Int4 weight quantizer: the INT8 Brevitas injector with bit_width = 4 and the chosen
    range / scale type. narrow_range False -> [-8, 7], True -> [-7, 7]."""
    base = Int8WeightPerChannelFloat if per_channel else Int8WeightPerTensorFloat
    attrs = {"bit_width": WEIGHT_BITS, "narrow_range": narrow_range}
    if learned_scale:
        attrs["scaling_impl_type"] = ScalingImplType.PARAMETER_FROM_STATS
    name = f"Int4Weight{'PerChannel' if per_channel else 'PerTensor'}" \
           f"{'Narrow' if narrow_range else ''}{'Learned' if learned_scale else ''}"
    return type(name, (base,), attrs)


class QuantCnnW4A8(nn.Module):
    """Same structure and attribute names as qat.QuantCnn (state dicts are interchangeable)."""

    def __init__(self, width_mult=2, narrow_range=False, learned_scale=False):
        super().__init__()
        c1, c2, c3 = 8 * width_mult, 16 * width_mult, 32 * width_mult
        wq = weight_quant(True, narrow_range, learned_scale)
        fq = weight_quant(False, narrow_range, learned_scale)
        self.conv1 = QuantConv2d(3, c1, 3, bias=True, weight_quant=wq)
        self.act1 = QuantReLU(act_quant=Uint8ActPerTensorFloat, return_quant_tensor=False)
        self.conv2 = QuantConv2d(c1, c2, 3, bias=True, weight_quant=wq)
        self.act2 = QuantReLU(act_quant=Uint8ActPerTensorFloat, return_quant_tensor=False)
        self.conv3 = QuantConv2d(c2, c3, 3, bias=True, weight_quant=wq)
        self.act3 = QuantReLU(act_quant=Uint8ActPerTensorFloat, return_quant_tensor=False)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = QuantLinear(c3 * 4, 4, bias=True, weight_quant=fq)

    def forward(self, x):
        x = self.pool(self.act1(self.conv1(x)))
        x = self.pool(self.act2(self.conv2(x)))
        x = self.pool(self.act3(self.conv3(x)))
        return self.fc(torch.flatten(x, 1))


LAYERS = ("conv1", "conv2", "conv3", "fc")
ACTS = ("act1", "act2", "act3")


@torch.no_grad()
def evaluate_full(model, x, y, bs=500):
    """Loss, accuracy, per-class accuracy and confusion matrix (rows = true, cols = predicted)."""
    model.eval()
    conf = np.zeros((4, 4), dtype=np.int64)
    loss = 0.0
    for k in range(0, len(x), bs):
        out = model(x[k:k + bs].float() / 255.0)
        yb = y[k:k + bs]
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        np.add.at(conf, (yb.cpu().numpy(), out.argmax(1).cpu().numpy()), 1)
    per_class = (np.diag(conf) / conf.sum(1)).tolist()
    return {"loss": loss / len(x), "acc": float(np.trace(conf) / conf.sum()),
            "per_class": dict(zip(CLASS_NAMES, per_class)), "confusion": conf.tolist()}


@torch.no_grad()
def verify_quantizers(model, x_sample, narrow_range):
    """Step 4: check what the quantizers really produce. Raises AssertionError on a mismatch."""
    model.eval()
    lo, hi = (-7, 7) if narrow_range else (-8, 7)
    rep = {"weights": {}, "activations": {}}
    for name in LAYERS:
        layer = getattr(model, name)
        qw = layer.quant_weight()
        ints = qw.int().double()
        scale = qw.scale.detach().double().reshape(-1)
        per_channel = name != "fc"
        assert float(qw.bit_width) == WEIGHT_BITS and bool(qw.signed), name
        assert float(qw.zero_point.abs().max()) == 0.0, f"{name}: zero-point is not 0"
        assert float(ints.min()) >= lo and float(ints.max()) <= hi, \
            f"{name}: int range [{ints.min()}, {ints.max()}] is outside [{lo}, {hi}]"
        assert torch.equal(ints, torch.round(ints)), f"{name}: weights are not integers"
        assert torch.allclose(qw.value.double(), ints * qw.scale.double(), rtol=0, atol=1e-6), \
            f"{name}: dequantized value != int * scale"
        assert scale.numel() == (layer.weight.shape[0] if per_channel else 1), \
            f"{name}: wrong number of scales ({scale.numel()})"
        assert bool((scale > 0).all()), f"{name}: non-positive scale"
        # int4 must fit 4 bits two's complement
        assert all(-8 <= v <= 7 for v in (float(ints.min()), float(ints.max())))
        rep["weights"][name] = {
            "bit_width": WEIGHT_BITS, "signed": True, "scaling": "per-channel" if per_channel else "per-tensor",
            "n_scales": int(scale.numel()), "int_min": int(ints.min()), "int_max": int(ints.max()),
            "frac_at_min": float((ints == lo).double().mean()), "frac_at_max": float((ints == hi).double().mean()),
            "distinct_levels": int(torch.unique(ints).numel()), "zero_point": 0,
            "scale_min": float(scale.min()), "scale_max": float(scale.max())}
    outs = {}
    for n in ACTS:
        getattr(model, n).register_forward_hook(lambda m, i, o, n=n: outs.__setitem__(n, o))
    model(x_sample.float() / 255.0)
    for n in ACTS:
        a = getattr(model, n)
        s = float(a.act_quant.scale().detach())
        assert float(a.act_quant.zero_point()) == 0.0, f"{n}: zero-point is not 0"
        codes = outs[n].double() / s
        err = float((codes - torch.round(codes)).abs().max())
        assert err < 1e-3, f"{n}: output is not on the integer grid (max error {err:.2e})"
        c = torch.round(codes)
        assert float(c.min()) >= 0 and float(c.max()) <= 255, f"{n}: code range [{c.min()}, {c.max()}]"
        rep["activations"][n] = {"bit_width": ACT_BITS, "signed": False, "scaling": "per-tensor",
                                 "scale": s, "zero_point": 0, "code_min": int(c.min()),
                                 "code_max": int(c.max()), "max_grid_error": err}
    return rep


def count_params(model):
    w = sum(getattr(model, n).weight.numel() for n in LAYERS)
    b = sum(getattr(model, n).bias.numel() for n in LAYERS)
    return {"weights": w, "biases": b, "weight_storage_bits_w4": w * WEIGHT_BITS,
            "weight_storage_bits_w8": w * 8}


def load_int8_baseline(path, dev):
    if not os.path.isfile(path):
        return None
    ck = torch.load(path, map_location=dev)
    q = QuantCnn(ck["width_mult"]).to(dev)
    q.load_state_dict(ck["state_dict"])
    return q


def fmt_pc(d):
    return ", ".join(f"{k} {v * 100:.1f}%" for k, v in d.items())


def write_report(res, path):
    c, t = res["config"], res["test_w4a8"]
    b = res.get("test_int8")
    lines = ["# M02.2 - W4A8 QAT (fake quantization)", "",
             "Fake-quantized forward pass (float arithmetic on rounded values). Not integer inference; "
             "no golden model, no .mem export yet.", "",
             f"## Comparison on the same {res['n_test']:,} test images", "",
             "| Metric | INT8 baseline (W8A8) | W4A8 |", "|---|---|---|",
             f"| Test accuracy | {b['acc'] * 100:.2f}% | {t['acc'] * 100:.2f}% |" if b else
             f"| Test accuracy | not evaluated (INT8 checkpoint not found) | {t['acc'] * 100:.2f}% |",
             "| Weight precision | INT8 | INT4 (" + ("[-7, 7]" if c["narrow_range"] else "[-8, 7]") + ") |",
             "| Activation precision | UINT8 | UINT8 |",
             f"| Number of parameters | {res['params']['weights']:,} weights + {res['params']['biases']} biases | "
             f"{res['params']['weights']:,} weights + {res['params']['biases']} biases |",
             f"| Weight storage | {res['params']['weight_storage_bits_w8']:,} bits | "
             f"{res['params']['weight_storage_bits_w4']:,} bits |",
             f"| Test loss | {b['loss']:.4f} | {t['loss']:.4f} |" if b else f"| Test loss | - | {t['loss']:.4f} |",
             f"| Per-class accuracy | {fmt_pc(b['per_class'])} | {fmt_pc(t['per_class'])} |" if b else
             f"| Per-class accuracy | - | {fmt_pc(t['per_class'])} |", "",
             "## Configuration", "", "```", json.dumps(c, indent=1), "```", "",
             "## Training", "", f"best epoch {res['best_epoch']}, best validation accuracy "
             f"{res['best_val_acc'] * 100:.2f}%. Log: `python/out/qat_w4a8_result.json`.", "",
             "## Quantizer check (verify_quantizers, all asserts passed)", "",
             "| Layer | Scaling | Scales | Int range | Levels used | At min / max |", "|---|---|---|---|---|---|"]
    for n, w in res["quantizer_check"]["weights"].items():
        lines.append(f"| {n} weights | {w['scaling']} | {w['n_scales']} | [{w['int_min']}, {w['int_max']}] | "
                     f"{w['distinct_levels']} | {w['frac_at_min'] * 100:.2f}% / {w['frac_at_max'] * 100:.2f}% |")
    for n, a in res["quantizer_check"]["activations"].items():
        lines.append(f"| {n} output | per-tensor | 1 | [{a['code_min']}, {a['code_max']}] (uint8) | - | - |")
    lines += ["", "Confusion matrix W4A8 (rows = true, columns = predicted: cat, dog, deer, horse):", "",
              "```", *[" ".join(f"{v:5d}" for v in r) for r in t["confusion"]], "```", ""]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--float-ckpt", default=os.path.join(OUT, "float_best_w2.pt"))
    ap.add_argument("--init", choices=("float", "int8-qat"), default="float",
                    help="float: same start as the INT8 run (folded float weights); "
                         "int8-qat: warm start from --int8-ckpt")
    ap.add_argument("--int8-ckpt", default=os.path.join(OUT, "qat_best_w2.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--narrow-range", action="store_true", help="int4 range [-7, 7] instead of [-8, 7]")
    ap.add_argument("--scale", choices=("stats", "learned"), default="stats",
                    help="stats: max|w|/8 every step (as INT8); learned: trainable scale (LSQ-style)")
    ap.add_argument("--ckpt", default=os.path.join(OUT, "qat_w4a8_best_w2.pt"))
    ap.add_argument("--result", default=os.path.join(OUT, "qat_w4a8_result.json"))
    ap.add_argument("--report", default=os.path.join(REPORTS, "M02_2_w4a8.md"))
    ap.add_argument("--eval-only", action="store_true", help="skip training, evaluate --ckpt")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.manual_seed_all(SEED)
    s = load_splits()
    xtr, ytr = (t.to(dev) for t in s["train"])
    xva, yva = (t.to(dev) for t in s["val"])
    xte, yte = (t.to(dev) for t in s["test"])

    log, best, best_ep = [], -1.0, 0
    if not args.eval_only:
        q8, fm = build_from_float(args.float_ckpt)           # folded float weights (as in qat.py)
        wm = fm.width_mult
        learned = args.scale == "learned"
        q = QuantCnnW4A8(wm, args.narrow_range, learned)
        with torch.no_grad():
            if args.init == "float":
                for n in LAYERS:
                    getattr(q, n).weight.copy_(getattr(q8, n).weight)
                    getattr(q, n).bias.copy_(getattr(q8, n).bias)
            else:
                ck8 = torch.load(args.int8_ckpt, map_location="cpu")
                miss, unexp = q.load_state_dict(ck8["state_dict"], strict=False)
                print(f"warm start from {args.int8_ckpt}: missing {len(miss)}, unexpected {len(unexp)}")
                assert not any(k.endswith((".weight", ".bias")) for k in miss), miss
        q = q.to(dev)
        print(f"W4A8 QAT, init={args.init}, narrow_range={args.narrow_range}, scale={args.scale}, "
              f"device={dev}")

        opt = torch.optim.Adam(q.parameters(), lr=args.lr, weight_decay=0.0)
        steps = math.ceil(len(xtr) / args.bs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps)
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            q.train()
            perm = torch.randperm(len(xtr), device=dev)
            tl = 0.0
            for k in range(0, len(xtr), args.bs):
                idx = perm[k:k + args.bs]
                xb = to_grid(augment(xtr[idx].float() / 255.0))
                loss = F.cross_entropy(q(xb), ytr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tl += loss.item() * len(idx)
            ev = evaluate_full(q, xva, yva)
            log.append({"epoch": ep, "train_loss": tl / len(xtr), "val_loss": ev["loss"], "val_acc": ev["acc"]})
            if ev["acc"] > best:
                best, best_ep = ev["acc"], ep
                os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
                torch.save({"state_dict": q.state_dict(), "width_mult": wm, "epoch": ep, "val_acc": ev["acc"],
                            "weight_bits": WEIGHT_BITS, "act_bits": ACT_BITS,
                            "narrow_range": args.narrow_range, "learned_scale": learned}, args.ckpt)
            print(f"ep {ep:3d}  train_loss {tl / len(xtr):.4f}  val_loss {ev['loss']:.4f}  "
                  f"val_acc {ev['acc']:.4f}  best {best:.4f}  {time.time() - t0:.0f}s", flush=True)

    ck = torch.load(args.ckpt, map_location=dev)
    nr = bool(ck.get("narrow_range", False))
    learned = bool(ck.get("learned_scale", False))
    q = QuantCnnW4A8(ck["width_mult"], nr, learned).to(dev)
    q.load_state_dict(ck["state_dict"])   # learned scales are restored, not re-initialised
    if args.eval_only:
        best, best_ep = ck["val_acc"], ck["epoch"]
    test = evaluate_full(q, xte, yte)
    check = verify_quantizers(q, xte[:200], nr)
    q8m = load_int8_baseline(args.int8_ckpt, dev)
    test8 = evaluate_full(q8m, xte, yte) if q8m is not None else None
    prev = None
    if args.eval_only and os.path.isfile(args.result):
        with open(args.result, encoding="utf-8") as f:
            prev = json.load(f)                       # keep the training log and configuration
    res = {"config": {"weight": f"int{WEIGHT_BITS} signed, conv per-channel, fc per-tensor, "
                                f"range {'[-7, 7]' if nr else '[-8, 7]'}, zero-point 0",
                      "activation": f"uint{ACT_BITS}, per-tensor, learned scale (as INT8), zero-point 0",
                      "narrow_range": nr, "weight_scale": "learned (LSQ-style)" if learned else
                      "stats: max|w|/8 per step", "init": args.init, "epochs": args.epochs, "batch_size": args.bs,
                      "lr": args.lr, "optimizer": "Adam, weight_decay 0, cosine LR per step",
                      "augmentation": "train_float.augment + to_grid (same as INT8 QAT)", "seed": SEED,
                      "device": dev, "torch": torch.__version__, "width_mult": ck["width_mult"],
                      "ckpt": args.ckpt, "eval_only": args.eval_only},
           "params": count_params(q), "best_epoch": best_ep, "best_val_acc": best, "log": log,
           "test_w4a8": test, "test_int8": test8, "quantizer_check": check}
    if prev is not None:
        for k in ("config", "best_epoch", "best_val_acc", "log"):
            res[k] = prev[k]
        res["config"]["re_evaluated_with"] = {"ckpt": args.ckpt, "device": dev}
    res["n_test"] = len(xte)
    with open(args.result, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    write_report(res, args.report)
    print(f"W4A8 test accuracy {test['acc'] * 100:.2f}%  per class: {fmt_pc(test['per_class'])}")
    if test8:
        print(f"INT8 test accuracy {test8['acc'] * 100:.2f}%  (same {len(xte):,} images, same evaluation code)")
    else:
        print(f"INT8 checkpoint {args.int8_ckpt} not found: baseline not re-evaluated")
    print("quantizer check passed: weights int4 " + ("[-7, 7]" if nr else "[-8, 7]") +
          ", activations uint8 [0, 255], zero-points 0")
    print(f"QAT_W4A8_DONE best_epoch={best_ep} val_acc={best:.4f} test_acc={test['acc'] * 100:.2f}% "
          f"result={args.result} report={args.report}")


if __name__ == "__main__":
    main()
