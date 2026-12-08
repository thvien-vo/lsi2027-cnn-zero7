"""M02 step 5 - Export 50 test vectors (images + every layer output of the golden model).

20 random test images and 30 hard cases (synthetic extremes, strongly saturating real images,
images whose label differs between golden and fake-quant, smallest logit margins).
Files in tb/vectors/ (one hex value per line):
  img_XXX.hex    3072 bytes in wire order (row, column, channel R,G,B)
  conv1/pool1/conv2/pool2/conv3/pool3_XXX.hex  uint8, order (row, column, channel), 2 hex digits
  fc_XXX.hex     4 int32 logits, 8 hex digits
  label_XXX.txt  line 1: golden label; line 2: true label (-1 for synthetic images)
  manifest.json  category of every vector
Usage: python python/make_vectors.py [--ckpt python/out/qat_best_w2.pt]
"""

import json
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_splits  # noqa: E402
from golden import infer, load_params  # noqa: E402
from qat import QuantCnn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VEC = os.path.join(ROOT, "tb", "vectors")
LAYERS = ["conv1", "pool1", "conv2", "pool2", "conv3", "pool3"]


def synthetic():
    rng = np.random.RandomState(2027)
    yy, xx = np.mgrid[0:32, 0:32]
    chk = ((yy + xx) % 2).astype(np.uint8) * 255
    cols = (xx % 2).astype(np.uint8) * 255
    out = []

    def add(name, hwc):
        out.append((name, np.ascontiguousarray(hwc.transpose(2, 0, 1)).astype(np.uint8)))

    add("all_0", np.zeros((32, 32, 3)))
    add("all_255", np.full((32, 32, 3), 255))
    add("checker", np.repeat(chk[:, :, None], 3, 2))
    add("checker_inv", np.repeat(255 - chk[:, :, None], 3, 2))
    add("alt_columns", np.repeat(cols[:, :, None], 3, 2))
    for i in range(3):
        add(f"noise_{i}", rng.randint(0, 256, (32, 32, 3)))
    add("gradient_v", np.repeat((yy * 255 // 31)[:, :, None], 3, 2))
    add("gradient_h", np.repeat((xx * 255 // 31)[:, :, None], 3, 2))
    for c, nm in enumerate("RGB"):
        a = np.zeros((32, 32, 3)); a[:, :, c] = 255
        add(f"only_{nm}_255", a)
    assert len(out) == 13
    return out


def hexlines(arr, digits):
    mask = (1 << (4 * digits)) - 1
    return "".join(f"{int(v) & mask:0{digits}x}\n" for v in np.asarray(arr).reshape(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "python", "out", "qat_best_w2.pt"),
                    help="the QAT checkpoint that python/export.py exported to rtl/mem")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(VEC, exist_ok=True)
    p = load_params()
    x, y = load_splits()["test"]
    x, y = x.numpy(), y.numpy()
    rng = np.random.RandomState(2027)

    lab, logit, lay = [], [], {k: [] for k in ("conv1", "conv2", "conv3")}
    for k in range(0, len(x), 500):
        l, g, o = infer(x[k:k + 500], p, layers=True)
        lab.append(l); logit.append(g)
        for kk in lay:
            lay[kk].append(o[kk])
    lab, logit = np.concatenate(lab), np.concatenate(logit)
    lay = {k: np.concatenate(v) for k, v in lay.items()}

    ck = torch.load(args.ckpt, map_location="cpu")
    q = QuantCnn(ck["width_mult"]); q.load_state_dict(ck["state_dict"]); q.eval()
    with torch.no_grad():
        fq = np.concatenate([q(torch.from_numpy(x[k:k + 500]).float() / 255.0).argmax(1).numpy()
                             for k in range(0, len(x), 500)])

    chosen, used = [], set()

    def pick(idxs, cat):
        for i in idxs:
            i = int(i)
            if i not in used:
                used.add(i); chosen.append((cat, i)); return

    for i in rng.permutation(len(x))[:20]:
        pick([i], "random")
    sat = sum((lay[k] == 255).reshape(len(x), -1).sum(1) for k in lay)
    for i in np.argsort(-sat)[:8]:
        pick([i], "saturating")
    for i in np.where(lab != fq)[0][:4]:
        pick([i], "golden_vs_fakequant_differ")
    s = np.sort(logit.astype(np.int64), axis=1)
    margin = s[:, -1] - s[:, -2]
    for i in np.argsort(margin):
        if len(chosen) >= 37:
            break
        pick([i], "smallest_margin")
    n_real_hard = len(chosen) - 20
    items = [(c, f"test_{i}", x[i], int(y[i])) for c, i in chosen]
    items += [("synthetic", nm, im, -1) for nm, im in synthetic()]
    assert len(items) == 50, (len(items), n_real_hard)

    manifest = []
    totals = {k: [0, 0] for k in ("conv1", "conv2", "conv3")}
    for n, (cat, name, img, true) in enumerate(items):
        tag = f"{n:03d}"
        l, g, o = infer(img[None], p, layers=True)
        hwc = lambda a: np.transpose(a[0], (1, 2, 0))
        with open(os.path.join(VEC, f"img_{tag}.hex"), "w", newline="\n") as f:
            f.write(hexlines(hwc(img[None]), 2))
        for k in LAYERS:
            with open(os.path.join(VEC, f"{k}_{tag}.hex"), "w", newline="\n") as f:
                f.write(hexlines(hwc(o[k]), 2))
        with open(os.path.join(VEC, f"fc_{tag}.hex"), "w", newline="\n") as f:
            f.write(hexlines(g[0], 8))
        with open(os.path.join(VEC, f"label_{tag}.txt"), "w", newline="\n") as f:
            f.write(f"{int(l[0])}\n{true}\n")
        for k in totals:
            totals[k][0] += int((o[k] == 255).sum()); totals[k][1] += int((o[k] == 0).sum())
        manifest.append({"index": n, "category": cat, "source": name,
                         "golden_label": int(l[0]), "true_label": true})
    with open(os.path.join(VEC, "manifest.json"), "w", newline="\n") as f:
        json.dump(manifest, f, indent=1)

    # read-back check: rebuild the image from the hex file and re-run the golden model
    for m in manifest:
        tag = f"{m['index']:03d}"
        v = np.array([int(t, 16) for t in open(os.path.join(VEC, f"img_{tag}.hex")).read().split()],
                     dtype=np.uint8)
        assert len(v) == 3072
        img = v.reshape(32, 32, 3).transpose(2, 0, 1)[None]
        l, g, o = infer(img, p, layers=True)
        w = [int(t, 16) for t in open(os.path.join(VEC, f"fc_{tag}.hex")).read().split()]
        w = np.array([t - (1 << 32) if t >= 1 << 31 else t for t in w])
        assert (w == g[0]).all() and int(l[0]) == m["golden_label"]
        c1 = np.array([int(t, 16) for t in open(os.path.join(VEC, f"conv1_{tag}.hex")).read().split()])
        assert (c1.reshape(30, 30, 16) == o["conv1"][0].transpose(1, 2, 0)).all()
    cats = {}
    for m in manifest:
        cats[m["category"]] = cats.get(m["category"], 0) + 1
    print("categories:", cats)
    for k, (a, b) in totals.items():
        print(f"{k}: values equal to 255 over 50 vectors = {a}, equal to 0 = {b}")
    print(f"VECTORS_DONE 50 vectors in {VEC} ({len(os.listdir(VEC))} files); read-back check OK")


if __name__ == "__main__":
    main()
