"""L02 - Bit-exact golden model of the hard logic gate network (NumPy, Booleans only).

Reads the exported network rtl/mem/l02/lgn.json (python/l02_lgn.py export) and computes
exactly what rtl/l02/lgn_core.v computes: thermometer bits, depth-3 tree convolutions
(3x3, no padding), 2x2 OR pooling (odd last row/column dropped), random 2-input gate layers,
popcount per class, argmax (smallest index on ties).

Gate i (difflogic order) on bits a, b: c0 + c1*a + c2*b + c3*a*b with GATE_COEF[i] below,
i.e. 0 false, 1 a&b, 2 a&~b, 3 a, 4 ~a&b, 5 b, 6 a^b, 7 a|b, 8 nor, 9 xnor, 10 ~b,
11 a|~b, 12 ~a, 13 ~a|b, 14 nand, 15 true.

Usage: python python/l02_golden.py            (test accuracy + check against the PyTorch hard model)
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON = os.path.join(ROOT, "rtl", "mem", "l02", "lgn.json")

GATE_COEF = np.array([
    [0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, -1], [0, 1, 0, 0],
    [0, 0, 1, -1], [0, 0, 1, 0], [0, 1, 1, -2], [0, 1, 1, -1],
    [1, -1, -1, 1], [1, -1, -1, 2], [1, 0, -1, 0], [1, 0, -1, 1],
    [1, -1, 0, 0], [1, -1, 0, 1], [1, 0, 0, -1], [1, 0, 0, 0],
], dtype=np.int8)


def load(path=JSON):
    with open(path) as f:
        return json.load(f)


def gate(a, b, op):
    """a, b uint8 0/1 arrays; op int array broadcastable to them."""
    w = GATE_COEF[op]
    return (w[..., 0] + w[..., 1] * a + w[..., 2] * b + w[..., 3] * a * b).astype(np.uint8)


def encode(img, thr):
    """img uint8 (N,3,H,W) -> bits uint8 (N, 3*T, H, W), channel c*T + i = (x_c >= thr[i])."""
    t = np.array(thr, dtype=np.int16).reshape(1, 1, -1, 1, 1)
    return (img.astype(np.int16)[:, :, None] >= t).reshape(img.shape[0], -1, *img.shape[2:]).astype(np.uint8)


def tree_conv(x, layer):
    """x uint8 (N,C,H,W) -> (N,K,H-2,W-2). Leaf j of tree k: channel ch[k][j], position pos[k][j] = ky*3+kx."""
    n, c, h, w = x.shape
    ho, wo = h - 2, w - 2
    win = np.stack([x[:, :, ky:ky + ho, kx:kx + wo] for ky in range(3) for kx in range(3)], 1)
    win = win.reshape(n, 9 * c, ho, wo)
    ch, pos = np.array(layer["ch"]), np.array(layer["pos"])
    op = np.array(layer["op"])[None, :, :, None, None]               # 1,K,7,1,1
    leaf = win[:, (pos * c + ch).reshape(-1)].reshape(n, -1, 8, ho, wo)
    g1 = gate(leaf[:, :, 0::2], leaf[:, :, 1::2], op[:, :, 0:4])
    g2 = gate(g1[:, :, 0::2], g1[:, :, 1::2], op[:, :, 4:6])
    return gate(g2[:, :, 0], g2[:, :, 1], op[:, :, 6])


def or_pool(x):
    n, k, h, w = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :, :2 * h2, :2 * w2].reshape(n, k, h2, 2, w2, 2).max(axis=(3, 5))


def infer(img, net, layers=False):
    """img uint8 (N,3,32,32). Returns (labels, counts (N,4)[, dict of per-block outputs])."""
    out = {}
    x = encode(img, net["thr"])
    for b, layer in enumerate(net["convs"], 1):
        x = or_pool(tree_conv(x, layer))
        out[f"pool{b}"] = x
    x = x.transpose(0, 2, 3, 1).reshape(x.shape[0], -1)              # pixel-major p*K3 + k
    for h, layer in enumerate(net["head"], 1):
        x = gate(x[:, layer["a"]], x[:, layer["b"]], np.array(layer["op"]))
        out[f"head{h}"] = x
    counts = x.reshape(x.shape[0], 4, net["g"]).sum(-1).astype(np.int64)
    labels = counts.argmax(1)                                        # first max = smallest index
    return (labels, counts, out) if layers else (labels, counts)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    from data import load_splits
    from l02_lgn import CKPT, LGN
    net = load()
    x, y = load_splits()["test"]
    xn, yn = x.numpy(), y.numpy()
    labels = np.concatenate([infer(xn[i:i + 500], net)[0] for i in range(0, len(xn), 500)])
    acc = float((labels == yn).mean())
    print(f"L02 golden (hard logic network) test accuracy: {acc * 100:.2f}% "
          f"({int((labels == yn).sum())}/{len(yn)})")
    # the golden must agree with the PyTorch hard forward on every count
    ck = torch.load(CKPT, map_location="cpu")
    cfg = ck["cfg"]
    m = LGN(cfg["t"], cfg["ks"], cfg["head"], cfg["tau"], cfg["seed"])
    m.load_state_dict(ck["state"])
    m.eval()
    with torch.no_grad():
        ref = m(x[:500], hard=True).numpy().astype(np.int64)
    got = infer(xn[:500], net)[1]
    assert (ref == got).all(), "golden differs from the PyTorch hard model"
    print("golden == PyTorch hard model on 500 test images (all class counts)")
    print("L02_GOLDEN_DONE")


if __name__ == "__main__":
    main()
