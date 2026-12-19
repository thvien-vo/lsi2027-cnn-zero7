"""Open the 4,000-image test set ONCE for a final Z7 run (checkpoint already chosen on val).

For a QAT run folder it:
  1. exports the integer parameters (M02-style .mem files) to <run>/export/ and reads them back,
  2. runs the numpy golden model and the PyTorch integer model on all test images and checks that
     every layer output and every label is identical (must be 100%),
  3. reports: hard (integer) test accuracy, fake-quant test accuracy and its label agreement with
     the golden model, float test accuracy of the parent float run, the 4x4 confusion matrix,
     the largest accumulator magnitude per layer (observed on test) and the worst-case bound,
  4. writes 50 test vectors (images + every layer output) to <run>/vectors/.
A second call on the same run stops (TEST_ALREADY_OPENED) unless --force is given; --force is
logged in test.log.
Usage: python python/z7/final_test.py --run python/out/z7/<qat run>
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from intmodel import TorchInt, export_params, golden_infer, read_export, write_export  # noqa: E402
from models import ANIMAL_IDX_10, Z7Quant, build_float  # noqa: E402
from train import Log  # noqa: E402
from z7data import CLASS_NAMES, load_test_only  # noqa: E402

LAYERS = ["conv1", "pool1", "conv2", "pool2", "conv3", "pool3"]


def load_qat(run):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=True)
    cfg, n_cls = ck["cfg"], ck["classes"]
    fm = build_float(cfg, n_cls)
    keep = ANIMAL_IDX_10 if n_cls == 10 else None
    q = Z7Quant(fm, ck["bits"], ck["full_range"], keep_classes=keep)
    q.load_state_dict(ck["state_dict"])
    return q.eval(), ck


def load_float(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    fm = build_float(ck["cfg"], ck["classes"])
    fm.load_state_dict(ck["state_dict"])
    return fm.eval(), ck


def synthetic():
    rng = np.random.RandomState(2027)
    yy, xx = np.mgrid[0:32, 0:32]
    chk = ((yy + xx) % 2).astype(np.uint8) * 255
    out = []

    def add(name, hwc):
        out.append((name, np.ascontiguousarray(np.asarray(hwc).transpose(2, 0, 1)).astype(np.uint8)))

    add("all_0", np.zeros((32, 32, 3)))
    add("all_255", np.full((32, 32, 3), 255))
    add("checker", np.repeat(chk[:, :, None], 3, 2))
    add("checker_inv", np.repeat(255 - chk[:, :, None], 3, 2))
    add("alt_columns", np.repeat(((xx % 2) * 255)[:, :, None], 3, 2))
    for i in range(3):
        add(f"noise_{i}", rng.randint(0, 256, (32, 32, 3)))
    add("gradient_v", np.repeat((yy * 255 // 31)[:, :, None], 3, 2))
    add("gradient_h", np.repeat((xx * 255 // 31)[:, :, None], 3, 2))
    for c, nm in enumerate("RGB"):
        a = np.zeros((32, 32, 3)); a[:, :, c] = 255
        add(f"only_{nm}_255", a)
    return out


def hexlines(arr, digits):
    mask = (1 << (4 * digits)) - 1
    return "".join(f"{int(v) & mask:0{digits}x}\n" for v in np.asarray(arr).reshape(-1))


def write_vectors(vdir, p, items):
    """items: list of (category, name, image uint8 3x32x32, true label or -1)."""
    os.makedirs(vdir, exist_ok=True)
    imgs = np.stack([it[2] for it in items])
    lab, logits, lay = golden_infer(imgs, p, layers=True)
    man = []
    for i, (cat, name, img, tl) in enumerate(items):
        with open(os.path.join(vdir, f"img_{i:03d}.hex"), "w", newline="\n") as f:
            f.write(hexlines(img.transpose(1, 2, 0), 2))                 # row, column, channel
        for k in LAYERS:
            with open(os.path.join(vdir, f"{k}_{i:03d}.hex"), "w", newline="\n") as f:
                f.write(hexlines(lay[k][i].transpose(1, 2, 0), 2))
        with open(os.path.join(vdir, f"fc_{i:03d}.hex"), "w", newline="\n") as f:
            f.write(hexlines(logits[i], 8))
        with open(os.path.join(vdir, f"label_{i:03d}.txt"), "w", newline="\n") as f:
            f.write(f"{int(lab[i])}\n{int(tl)}\n")
        man.append({"index": i, "category": cat, "name": name, "golden_label": int(lab[i]), "true_label": int(tl)})
    with open(os.path.join(vdir, "manifest.json"), "w", newline="\n") as f:
        json.dump({"order": "img: (row, column, channel R,G,B); layers: (row, column, channel); fc: 4 int32",
                   "vectors": man}, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="QAT run folder (python/out/z7/<run>)")
    ap.add_argument("--data-npz", default=None)
    ap.add_argument("--force", action="store_true", help="open the test set again (logged)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    run = os.path.abspath(args.run)
    res_path = os.path.join(run, "test_result.json")
    if os.path.exists(res_path) and not args.force:
        raise SystemExit(f"TEST_ALREADY_OPENED for {run} (see test_result.json); --force reopens it and is logged")
    q, ck = load_qat(run)
    if q.residual:
        raise SystemExit("residual Z7-L has no integer export yet: test set NOT opened")
    log = Log(os.path.join(run, "test.log"))
    log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} command: python " + " ".join(sys.argv)
        + ("   [FORCED REOPEN]" if args.force and os.path.exists(res_path) else ""))
    x, y = load_test_only(args.data_npz)
    xn, yn = x.numpy(), y.numpy()
    log(f"test images: {len(x)} per class {np.bincount(yn, minlength=4).tolist()} | qat ckpt epoch {ck['epoch']} "
        f"val integer {ck['val_int'] * 100:.2f}%")

    p = export_params(q)
    stats = {}
    for k in range(0, len(xn), 500):
        golden_infer(xn[k:k + 500], p, stats=stats)
    for name, e in p["layers"].items():
        e["acc_max_observed"] = stats[name]
        e["acc_observed_bits"] = int(stats[name]).bit_length() + 1
    exp_dir = os.path.join(run, "export")
    write_export(p, exp_dir)
    pg = read_export(exp_dir)                         # golden uses only the written files
    pg["meta"] = p["meta"]

    g_lab, g_log, t_lab, f_lab = [], [], [], []
    mism = {k: 0 for k in LAYERS + ["fc"]}
    ti = TorchInt(pg, args.device)
    with torch.no_grad():
        for k in range(0, len(xn), 500):
            gl, gg, glay = golden_infer(xn[k:k + 500], pg, layers=True)
            tl, tg, tlay = ti(x[k:k + 500], layers=True)
            for nm in mism:
                mism[nm] += int((tlay[nm].cpu().numpy().astype(np.int64) != glay[nm].astype(np.int64)).sum())
            g_lab.append(gl); g_log.append(gg); t_lab.append(tl.cpu().numpy())
            f_lab.append(q(x[k:k + 500].float() / 255.0).argmax(1).numpy())
    g_lab, g_log = np.concatenate(g_lab), np.concatenate(g_log)
    t_lab, f_lab = np.concatenate(t_lab), np.concatenate(f_lab)
    same_int = float((g_lab == t_lab).mean())
    exact = all(v == 0 for v in mism.values())
    hard = float((g_lab == yn).mean())
    fq = float((f_lab == yn).mean())
    agree_fq = float((g_lab == f_lab).mean())
    log(f"golden vs PyTorch integer model: labels {same_int * 100:.2f}% identical; differing layer values "
        + ", ".join(f"{k} {v}" for k, v in mism.items()) + (" -> BIT_EXACT" if exact else " -> MISMATCH"))
    float_path = ck.get("float_init")
    fa = None
    if float_path and os.path.exists(float_path):
        fm, fck = load_float(float_path)
        with torch.no_grad():
            fo = torch.cat([fm(x[k:k + 500].float() / 255.0) for k in range(0, len(x), 500)])
        if fo.shape[1] == 10:
            fo = fo[:, ANIMAL_IDX_10]
        fa = float((fo.argmax(1).numpy() == yn).mean())
    cm = np.zeros((4, 4), dtype=int)
    for t_, p_ in zip(yn, g_lab):
        cm[t_, p_] += 1
    log(f"TEST hard integer accuracy {hard * 100:.2f}% | fake-quant {fq * 100:.2f}% (label agreement with golden "
        f"{agree_fq * 100:.2f}%) | float parent {('%.2f%%' % (fa * 100)) if fa is not None else 'n/a'}")
    log("confusion matrix (rows = true, cols = predicted): " + " ".join(CLASS_NAMES))
    for i, nm in enumerate(CLASS_NAMES):
        log(f"  {nm:6s} " + " ".join(f"{v:5d}" for v in cm[i]) + f"   recall {cm[i, i] / cm[i].sum() * 100:.1f}%")
    log(f"cat<->dog confusions: cat->dog {cm[0, 1]}, dog->cat {cm[1, 0]}")
    accs = {}
    for name, e in p["layers"].items():
        accs[name] = {"observed_max_abs": e["acc_max_observed"], "observed_bits": e["acc_observed_bits"],
                      "bound": e["acc_bound"], "bound_bits": e["acc_bound_bits"]}
        log(f"accumulator {name}: max |acc| on test {e['acc_max_observed']:,} ({e['acc_observed_bits']} bits signed), "
            f"worst-case bound {e['acc_bound']:,} ({e['acc_bound_bits']} bits)")

    # 50 vectors: 13 synthetic, 17 hard cases (fake-quant disagreement first, then smallest margins), 20 random
    rng = np.random.RandomState(2027)
    items = [("synthetic", n, im, -1) for n, im in synthetic()]
    srt = np.sort(g_log.astype(np.int64), 1)
    margin = srt[:, -1] - srt[:, -2]
    hard_idx = list(np.flatnonzero(g_lab != f_lab)[:8])
    for i in np.argsort(margin, kind="stable"):
        if len(hard_idx) >= 17:
            break
        if i not in hard_idx:
            hard_idx.append(int(i))
    items += [("hard", f"test_{i}", xn[i], int(yn[i])) for i in hard_idx]
    rest = [i for i in range(len(xn)) if i not in set(hard_idx)]
    items += [("random", f"test_{i}", xn[i], int(yn[i])) for i in rng.choice(rest, 20, replace=False)]
    write_vectors(os.path.join(run, "vectors"), pg, items)
    log(f"wrote {len(items)} test vectors to {run}/vectors and the integer export to {exp_dir}")

    res = {"run": os.path.basename(run), "test_images": int(len(x)), "test_hard": hard, "test_fakequant": fq,
           "test_float": fa, "golden_vs_torch_int_labels": same_int, "golden_vs_torch_int_bit_exact": exact,
           "layer_mismatches": mism, "golden_vs_fakequant_agreement": agree_fq, "confusion": cm.tolist(),
           "accumulators": accs, "qat_epoch": ck["epoch"], "val_int": ck["val_int"],
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "forced": bool(args.force)}
    with open(res_path, "w") as f:
        json.dump(res, f, indent=1)
    ok = exact and same_int == 1.0
    log(("FINAL_TEST_PASS" if ok else "FINAL_TEST_FAIL") + f" run={os.path.basename(run)} hard={hard * 100:.2f}%")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
