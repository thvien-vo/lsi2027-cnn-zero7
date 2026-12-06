"""M03.3 - Pack the conv weights into wide ROM words for rtl/conv_layer.v.

The conv engine reads one ROM word per cycle: all 9 taps of CP input channels of one output
channel. Word address = o * G + g with G = C_IN / CP (output channel o, input group g).
Inside a word, element k = t * CP + j sits at bits [k*8 +: 8] (int8, two's complement), where
t = ky * 3 + kx is the tap and j the channel inside the group, i.e. the weight
w[o][g*CP + j][ky][kx]. This is the same order rtl/conv_layer.v uses to slice the window.

Reads rtl/mem/<layer>_w.mem (golden.load_params) and writes <layer>_wp<CP>.mem, one word per
line, 9*CP*2 hex digits. A self-check unpacks the words and recomputes golden.conv3x3 on random
inputs.
Usage: python python/pack_weights.py [--out rtl/mem] [conv1:1 conv2:2 conv3:1]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = ["conv1:1", "conv2:2", "conv3:1"]   # deployed configuration (LUT budget, see results/M03)


def pack(w, cp):
    """w int8 (O,C,3,3) -> list of python ints, one per word (o, g)."""
    o_n, c_n = w.shape[:2]
    assert c_n % cp == 0, f"CP={cp} must divide C_IN={c_n}"
    words = []
    for o in range(o_n):
        for g in range(c_n // cp):
            v = 0
            for t in range(9):
                ky, kx = divmod(t, 3)
                for j in range(cp):
                    k = t * cp + j
                    v |= (int(w[o, g * cp + j, ky, kx]) & 0xFF) << (8 * k)
            words.append(v)
    return words


def unpack(words, o_n, c_n, cp):
    w = np.zeros((o_n, c_n, 3, 3), dtype=np.int64)
    for a, v in enumerate(words):
        o, g = divmod(a, c_n // cp)
        for t in range(9):
            ky, kx = divmod(t, 3)
            for j in range(cp):
                b = (v >> (8 * (t * cp + j))) & 0xFF
                w[o, g * cp + j, ky, kx] = b - 256 if b >= 128 else b
    return w.astype(np.int8)


def write(path, words, digits):
    with open(path, "w", newline="\n") as f:
        for v in words:
            f.write(f"{v:0{digits}x}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", nargs="*", default=DEFAULT, help="layer:CP pairs")
    ap.add_argument("--out", default=os.path.join(ROOT, "rtl", "mem"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    p = golden.load_params()
    rng = np.random.RandomState(3)
    for item in args.cfg:
        layer, cp = item.split(":")
        cp = int(cp)
        w, b = p[layer]["w"], p[layer]["b"]
        o_n, c_n = w.shape[:2]
        words = pack(w, cp)
        path = os.path.join(args.out, f"{layer}_wp{cp}.mem")
        write(path, words, 9 * cp * 2)
        # self-check: unpacked weights give the same accumulators as the golden model
        back = unpack(words, o_n, c_n, cp)
        assert (back == w).all()
        x = rng.randint(0, 256, (2, c_n, 7, 7)).astype(np.uint8)
        assert (golden.conv3x3(x, back, b) == golden.conv3x3(x, w, b)).all()
        print(f"{layer}: CP={cp} G={c_n // cp} -> {len(words)} words x {9 * cp * 8} bit in {path}")
    print("PACK_DONE")


if __name__ == "__main__":
    main()
