"""Integer golden of the W1A2-R3 network (NumPy only, independent of the training script).

Same body as W1A2-R2 (15 convolutions, 1-bit weights, 2-bit activations). Two layers are wider:
  stem  odd 4-bit weights -15, -13, .., 15, evaluated as four {-1,+1} planes
  head  signed 8-bit weights on the 4x4 sum of every channel (0..48)

  python python/r3/golden.py        # recompute the four view scores of the validation images and
                                    # compare them with the scores in the export
The option --npz names the model (scripts/fetch_r3_artifacts.py downloads it), --split the validation
indices, --four-classes the CIFAR-10 file (only train_all_x/train_all_y are read), --ood the 4,000
CINIC-10 images (skipped if not given). The environment variables W1A2_R3_NPZ, W1A2_SPLIT,
W1A2_FOUR_CLASSES and W1A2_OOD set the same paths. See docs/r3.md for the files. The 4,000
official test images are not read by this script.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# The scripts that import this module accept the same options, so unknown arguments are left to them.
_ap = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__, allow_abbrev=False,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
for _opt, _env, _default in (("--npz", "W1A2_R3_NPZ", ROOT / "data/r3/canonical_ft_ep104.npz"),
                             ("--split", "W1A2_SPLIT", ROOT / "data/splits/split_indices.npz"),
                             ("--four-classes", "W1A2_FOUR_CLASSES", ROOT / "data/r3_kit/data/four_classes.npz"),
                             ("--ood", "W1A2_OOD", None)):
    _ap.add_argument(_opt, type=Path, metavar="FILE", default=os.environ.get(_env) or _default,
                     help=f"default: ${_env} or {_default and _default.relative_to(ROOT)}")
OPT = _ap.parse_known_args()[0]
NPZ, SPLIT = OPT.npz, OPT.split
if not NPZ.exists():
    sys.exit(f"model file not found: {NPZ} (see scripts/fetch_r3_artifacts.py)")
M1, M2 = 5000, 10000
P = {k: v for k, v in np.load(NPZ).items()}
PLANE = np.array([1, 2, 4, 8])


def windows(x, stride):
    """N,C,H,W -> N,H',W',C*9 with zero padding, order (channel, ky, kx)."""
    x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    v = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))[:, :, ::stride, ::stride]
    n, c, h, w = v.shape[:4]
    return v.transpose(0, 2, 3, 1, 4, 5).reshape(n, h, w, c * 9)


def stem(x):
    """x = rgb - 128 (int16). y = sum over planes b of 2^b * conv(x, plane b)."""
    f = windows(x, 1).astype(np.float64)
    y = 0
    for b in range(4):
        w = P["stem_w_planes_bit"][b].astype(np.float64) * 2 - 1
        y = y + PLANE[b] * np.rint(f @ w.reshape(len(w), -1).T).astype(np.int64)
    return (y[..., None] >= P["stem_theta_int32"][:, 0]).sum(-1).astype(np.uint8).transpose(0, 3, 1, 2)


def conv(name, x, stride=1, skip=None):
    w = P[name + "_w_bit"].astype(np.float32) * 2 - 1
    f = windows(x, stride) if w.shape[-1] == 3 else x.transpose(0, 2, 3, 1)
    y = np.rint(f.astype(np.float32) @ w.reshape(len(w), -1).T).astype(np.int32)     # exact: |y| < 2^24
    y = y + 3 * P[name + "_n_neg"].astype(np.int32)
    th = P[name + "_theta"].astype(np.int32)
    c = np.arange(len(w))
    t = th[c, 0] if skip is None else th[c, skip.transpose(0, 2, 3, 1)]
    return (y[..., None] >= t).sum(-1).astype(np.uint8).transpose(0, 3, 1, 2)


def forward(rgb, trace=None):
    """rgb uint8 N,3,32,32 -> int64 N,4 scores. trace collects every layer output in RTL order."""
    tr = trace if trace is not None else []
    x = stem(rgb.astype(np.int16) - 128); tr.append(x)
    for b in range(6):
        skip, st = x, 1
        if f"b{b}_sc_w_bit" in P:
            st = 2
            s = x.astype(np.uint16)
            s = s[:, :, ::2, ::2] + s[:, :, ::2, 1::2] + s[:, :, 1::2, ::2] + s[:, :, 1::2, 1::2]
            skip = conv(f"b{b}_sc", (s + 2) >> 2); tr.append(skip)
        m = conv(f"b{b}_c1", x, st); tr.append(m)
        x = conv(f"b{b}_c2", m, 1, skip); tr.append(x)
    s = x.sum((2, 3)).astype(np.int64)
    return s @ P["head_w_int8"].astype(np.int64).T + P["head_bias_int32"]


def score_bound():
    """Largest |score| any input can give in one view (channel sums are 0..48)."""
    w, b = P["head_w_int8"].astype(int), P["head_bias_int32"].astype(int)
    return int(max((48 * np.maximum(w, 0).sum(1) + b).max(), (48 * np.maximum(-w, 0).sum(1) - b).max()))


def view(x, v):
    """View v of N,3,32,32 images, by the column read for every output column (edge repeated)."""
    c = np.arange(32)
    c = [c, 31 - c, np.where(c == 31, 0, 30 - c), np.where(c == 0, 0, c - 1)][v]
    return x[:, :, :, c]


def adaptive(s, mode, m1=M1, m2=M2):
    """s: 4,N,4 scores of the four views -> label, number of passes, summed scores."""
    c = np.cumsum(s.astype(np.int64), 0)
    t = np.sort(c, -1)
    m = t[..., 3] - t[..., 2]
    one = (mode == 0) | ((mode in (1, 3)) & (m[0] >= m1))
    two = (mode in (1, 2)) | ((mode == 3) & (m[1] >= m2))
    n = np.where(one, 1, np.where(two, 2, 4))
    tot = c[n - 1, np.arange(c.shape[1])]
    return tot.argmax(1), n, tot       # argmax returns the first maximum: ties keep the lower class


def validation():
    cif = np.load(OPT.four_classes)
    ood = np.load(OPT.ood) if OPT.ood else {"val_ood_x": None, "val_ood_y": None}
    idx = np.load(SPLIT)["validation_indices"]
    return cif["train_all_x"][idx], cif["train_all_y"].reshape(-1)[idx], ood["val_ood_x"], ood["val_ood_y"]


if __name__ == "__main__":
    xc, yc, xo, yo = validation()
    res, bad = {"npz_sha256": hashlib.sha256(NPZ.read_bytes()).hexdigest(), "score_bound_1v": score_bound()}, 0
    for tag, x, y in (("cif", xc, yc), ("ood", xo, yo)):
        if x is None:
            print("ood: not checked, no --ood file")
            continue
        s = np.stack([np.concatenate([forward(view(x[i:i + 200], v)) for i in range(0, len(x), 200)]) for v in range(4)])
        r = dict(n=len(x), max_diff_4v=int(np.abs(s - P[f"val_{tag}_scores_4v_stack"]).max()))
        bad += r["max_diff_4v"]
        for m in range(5):
            lab, n, _ = adaptive(s, m)
            r[f"mode{m}"] = dict(correct=int((lab == y).sum()), acc=round(100 * float((lab == y).mean()), 3),
                                 passes={str(k): int((n == k).sum()) for k in (1, 2, 4)}, avg_passes=round(float(n.mean()), 4))
        res[tag] = r
    res["mismatches"] = bad
    print(json.dumps(res, indent=1))
    out = ROOT / "reports/r3"; out.mkdir(parents=True, exist_ok=True)
    (out / "golden_check.json").write_text(json.dumps(res, indent=1) + "\n")
    sys.exit(bad != 0)
