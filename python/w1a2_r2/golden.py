"""Integer golden of the W1A2 ResNet [48,80,96,128] (NumPy only, independent of the training script).

Reads the canonical Q4 export in inputs/. `python golden.py` recomputes the four view scores of all
6,000 validation images, compares views 0 and 1 with the scores stored in the export and, when the
export is the one the W1A2-R2 spec was frozen with, everything with the locked 4-view golden.
"""
import hashlib, json, sys, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NPZ = ROOT / "models" / "w1a2_r2" / "j131_locked" / "canonical_q4_best_combined.npz"
DATA_ROOT = Path(os.environ.get("W1A2_DATA_ROOT", ROOT))
SPEC = Path(os.environ.get("W1A2_SPEC_DIR", DATA_ROOT / "results/W1A2_R2/spec"))
M1, M2 = 220, 440
P = {k: v for k, v in np.load(NPZ).items()}


def windows(x, stride):
    """N,C,H,W -> N,H',W',C*9 with zero padding, order (channel, ky, kx)."""
    x = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    v = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))[:, :, ::stride, ::stride]
    n, c, h, w = v.shape[:4]
    return v.transpose(0, 2, 3, 1, 4, 5).reshape(n, h, w, c * 9)


def conv(name, x, stride=1, skip=None):
    w = P[name + "_w_bit"].astype(np.float32) * 2 - 1
    f = windows(x, stride) if w.shape[-1] == 3 else x.transpose(0, 2, 3, 1)
    y = np.rint(f.astype(np.float32) @ w.reshape(len(w), -1).T).astype(np.int32)  # exact: |y| < 2^24
    if name != "stem":
        y = y + 3 * P[name + "_n_neg"].astype(np.int32)
    th = P[name + "_theta"].astype(np.int32)
    c = np.arange(len(w))
    t = th[c, 0] if skip is None else th[c, skip.transpose(0, 2, 3, 1)]
    return (y[..., None] >= t).sum(-1).astype(np.uint8).transpose(0, 3, 1, 2)


def forward(rgb, trace=None):
    """rgb uint8 N,3,32,32 -> int32 N,4 scores. trace collects every layer output in RTL order."""
    tr = trace if trace is not None else []
    x = conv("stem", rgb.astype(np.int16) - 128); tr.append(x)
    for b in range(6):
        skip = x
        st = 1
        if f"b{b}_sc_w_bit" in P:
            st = 2
            s = x.astype(np.uint16)
            s = s[:, :, ::2, ::2] + s[:, :, ::2, 1::2] + s[:, :, 1::2, ::2] + s[:, :, 1::2, 1::2]
            skip = conv(f"b{b}_sc", (s + 2) >> 2); tr.append(skip)
        m = conv(f"b{b}_c1", x, st); tr.append(m)
        x = conv(f"b{b}_c2", m, 1, skip); tr.append(x)
    s = x.sum((2, 3)).astype(np.int32)
    return s @ (P["head_w_bit"].astype(np.int32) * 2 - 1).T + P["head_bias_int"]


def validation():
    cif = np.load(DATA_ROOT / "L02_accuracy_reproduction_20261208/data/four_classes.npz")
    idx = np.load(DATA_ROOT / "CLGN_contest_rebuild_20261208/runs/contest4_k16/split_indices.npz")["validation_indices"]
    xc = cif["train_all_x"][idx]
    if xc.shape[-1] == 3:
        xc = xc.transpose(0, 3, 1, 2)
    ood = np.load(os.environ.get("W1A2_OOD_NPZ", DATA_ROOT / "data/external/cinic10_imagenet_4cls.npz"))
    return xc, cif["train_all_y"].reshape(-1)[idx], ood["val_ood_x"], ood["val_ood_y"]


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


def locked():
    """The spec's 4-view golden if it belongs to the model in inputs/, otherwise None."""
    if not (SPEC / "golden_summary.json").exists():
        return None, None
    j = json.loads((SPEC / "golden_summary.json").read_text(encoding="utf8"))
    if hashlib.sha256(NPZ.read_bytes()).hexdigest() != j["source_model_sha256"]:
        return None, None
    f = SPEC / "golden_w1a2_r2_adap4v_6000.npz"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == j["golden_4v_sha256"], "locked golden changed"
    return j, np.load(f)


if __name__ == "__main__":
    xc, yc, xo, yo = validation()
    j, g = locked()
    res, bad = {"npz_sha256": hashlib.sha256(NPZ.read_bytes()).hexdigest(), "locked_golden": g is not None}, 0
    names = ["mode0_1v", "mode1_adap12", "mode2_2v", "mode3_adap124", "mode4_4v"]
    for tag, x, y, sec in (("cif", xc, yc, "cifar_val_2000"), ("ood", xo, yo, "ood_val_4000")):
        s = np.stack([np.concatenate([forward(view(x[i:i + 100], v)) for i in range(0, len(x), 100)]) for v in range(4)])
        r = dict(n=len(x), diff_1v=int(np.abs(s[0] - P[f"val_{tag}_scores_1v"]).max()),
                 diff_hflip=int(np.abs(s[0] + s[1] - P[f"val_{tag}_scores_hflip"]).max()))
        bad += r["diff_1v"] + r["diff_hflip"]
        if g is not None:
            lab, n, tot = adaptive(s, 3)
            r["diff_4v"] = int(np.abs(s - g[f"val_{tag}_scores_4v"]).max())
            r["diff_mode3_scores"] = int(np.abs(tot - g[f"val_{tag}_mode3_scores"]).max())
            r["diff_mode3_passes"] = int(np.abs(n - g[f"val_{tag}_mode3_passes"]).max())
            bad += r["diff_4v"] + r["diff_mode3_scores"] + r["diff_mode3_passes"]
        for m in range(5):
            lab, n, tot = adaptive(s, m)
            q = dict(correct=int((lab == y).sum()), pass_hist={str(k): int((n == k).sum()) for k in (1, 2, 4)})
            r[f"mode{m}"] = dict(q, acc=100 * q["correct"] / len(x), avg_passes=float(n.mean()))
            if g is not None:
                bad += any(j[sec][names[m]][k] != q[k] for k in q)
        res[tag] = r
    res["mismatches"] = bad
    print(json.dumps(res, indent=1))
    (HERE / "golden_check.json").write_text(json.dumps(res, indent=1))
    sys.exit(bad != 0)
