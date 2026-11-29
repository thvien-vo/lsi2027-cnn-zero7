"""M02 step 3 - Integer-only golden model (bit-exact reference for the RTL).

Reads exactly the files the RTL loads (rtl/mem/*.mem) and computes with integers only:
int32 accumulation, y = clamp((acc*M + 2^(n-1)) >> n, 0, 255) per output channel, 2x2 max pool
(odd last row/column dropped), fc without ReLU giving int32 logits, argmax with smallest index on ties.
Usage: python python/golden.py
"""

import json
import os
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEM = os.path.join(ROOT, "rtl", "mem")


def _read_mem(name, bits, signed):
    with open(os.path.join(MEM, name)) as f:
        v = np.array([int(line, 16) for line in f.read().split()], dtype=np.int64)
    if signed:
        v = np.where(v >= 1 << (bits - 1), v - (1 << bits), v)
    return v


def load_params(mem_dir=MEM):
    with open(os.path.join(mem_dir, "quant_params.json")) as f:
        meta = json.load(f)["layers"]
    p = {}
    for name, e in meta.items():
        shape = tuple(e["shape"])
        w = _read_mem(f"{name}_w.mem", 8, True).reshape(shape)
        assert w.min() >= -127 and w.max() <= 127
        b = _read_mem(f"{name}_b.mem", 32, True)
        assert len(b) == shape[0]
        p[name] = {"w": w.astype(np.int8), "b": b.astype(np.int32)}
        if name != "fc":
            m = _read_mem(f"{name}_m.mem", 16, False)
            n = _read_mem(f"{name}_n.mem", 8, False)
            assert len(m) == len(n) == shape[0] and m.max() < 1 << 16 and n.max() <= 31
            p[name]["m"], p[name]["n"] = m.astype(np.int64), n.astype(np.int64)
    return p


def conv3x3(x, w, b):
    """x uint8 (N,C,H,W), w int8 (O,C,3,3), b int32 -> int32 accumulators (N,O,H-2,W-2)."""
    assert x.dtype == np.uint8 and w.dtype == np.int8 and b.dtype == np.int32
    win = sliding_window_view(x, (3, 3), axis=(2, 3))             # N,C,H-2,W-2,3,3
    acc = np.einsum("nchwyx,ocyx->nohw", win.astype(np.int64), w.astype(np.int64))
    acc = acc + b.astype(np.int64).reshape(1, -1, 1, 1)
    assert acc.min() >= -(1 << 31) and acc.max() < (1 << 31), "int32 overflow"
    return acc.astype(np.int32)


def requant(acc, m, n):
    """Per-channel y = clamp((acc*M + (n>0 ? 2^(n-1) : 0)) >> n, 0, 255) -> uint8."""
    assert acc.dtype == np.int32
    m = m.reshape(1, -1, 1, 1)
    n = n.reshape(1, -1, 1, 1)
    rnd = np.where(n > 0, np.left_shift(1, np.maximum(n - 1, 0)), 0)
    y = (acc.astype(np.int64) * m + rnd) >> n                      # arithmetic shift
    return np.clip(y, 0, 255).astype(np.uint8)


def maxpool2(x):
    n, c, h, w = x.shape
    h2, w2 = h // 2, w // 2
    x = x[:, :, :h2 * 2, :w2 * 2].reshape(n, c, h2, 2, w2, 2)
    return x.max(axis=(3, 5))


def infer(img, p, layers=False):
    """img uint8 (N,3,32,32). Returns (labels int64, logits int32[, dict of layer outputs])."""
    assert img.dtype == np.uint8 and img.ndim == 4 and img.shape[1:] == (3, 32, 32)
    out = {}
    x = img
    for k in ("conv1", "conv2", "conv3"):
        acc = conv3x3(x, p[k]["w"], p[k]["b"])
        y = requant(acc, p[k]["m"], p[k]["n"])
        out[k] = y
        x = maxpool2(y)
        out["pool" + k[-1]] = x
    flat = x.reshape(x.shape[0], -1).astype(np.int64)             # index = c*4 + y*2 + x
    acc = flat @ p["fc"]["w"].astype(np.int64).T + p["fc"]["b"].astype(np.int64)
    assert acc.min() >= -(1 << 31) and acc.max() < (1 << 31), "int32 overflow"
    logits = acc.astype(np.int32)
    out["fc"] = logits
    labels = np.argmax(logits, axis=1)                             # first max = smallest index
    for v in out.values():
        assert np.issubdtype(v.dtype, np.integer), "float found in inference path"
    return (labels, logits, out) if layers else (labels, logits)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from data import load_splits
    p = load_params()
    x, y = load_splits()["test"]
    x, y = x.numpy(), y.numpy()
    labels = np.concatenate([infer(x[k:k + 500], p)[0] for k in range(0, len(x), 500)])
    acc = float((labels == y).mean())
    print(f"golden int8 accuracy on {len(x)} test images: {acc * 100:.2f}% "
          f"({int((labels == y).sum())}/{len(x)})")
    np.save(os.path.join(ROOT, "python", "out", "golden_test_labels.npy"), labels)
    print("GOLDEN_DONE")


if __name__ == "__main__":
    main()
