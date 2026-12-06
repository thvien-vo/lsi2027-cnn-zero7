"""Pack conv weights for P parallel output-channel lanes (M03 conv3x3 RTL).

Reads rtl/mem/convL_w.mem (one int8 weight per line, order [o][ci][ky][kx], written by
export.py) and writes rtl/mem/convL_w_p{P}.mem for every P of the M03 sweep.

Packed layout, K = 9 * C_IN:
  line a = g*K + k  (g = output-channel group 0..C_OUT/P-1, k = (ci*3 + ky)*3 + kx)
  lane p (bits [8p+7 : 8p], lane 0 = least significant byte) = weight of output channel g*P + p
  one line = 2*P lowercase hex digits; C_OUT/P * K lines.
Lane p at address g*K + k therefore holds original line (g*P + p)*K + k.

After writing, every packed file is read back, unpacked and compared with the original file;
any difference stops the script with an error. --check only runs that comparison.
Run after export.py (export.py does not update the packed files).
Usage: python python/pack_weights.py [--check]
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEM = os.path.join(ROOT, "rtl", "mem")
# P values swept in M03 steps 6-7 (P must divide C_OUT)
SWEEP = {"conv1": (1, 2, 4, 8, 16), "conv2": (1, 2, 4, 8, 16, 32), "conv3": (1, 2, 4, 8, 16, 32)}


def read_tokens(path):
    with open(path) as f:
        return f.read().split()


def pack(tokens, c_out, k_len, p):
    lines = []
    for g in range(c_out // p):
        for k in range(k_len):
            lanes = [tokens[(g * p + lane) * k_len + k] for lane in range(p)]
            lines.append("".join(reversed(lanes)))          # lane 0 in the low byte
    return lines


def unpack(lines, c_out, k_len, p):
    out = [None] * (c_out * k_len)
    for a, line in enumerate(lines):
        g, k = divmod(a, k_len)
        assert len(line) == 2 * p, f"line {a + 1}: {len(line)} hex digits, expected {2 * p}"
        for lane in range(p):
            out[(g * p + lane) * k_len + k] = line[len(line) - 2 * (lane + 1):len(line) - 2 * lane]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify the existing packed files")
    args = ap.parse_args()
    with open(os.path.join(MEM, "quant_params.json")) as f:
        meta = json.load(f)["layers"]
    n_files, bad = 0, 0
    for name, ps in SWEEP.items():
        c_out, c_in, kh, kw = meta[name]["shape"]
        k_len = c_in * kh * kw
        orig = read_tokens(os.path.join(MEM, f"{name}_w.mem"))
        assert len(orig) == c_out * k_len, f"{name}_w.mem: {len(orig)} lines, expected {c_out * k_len}"
        for p in ps:
            if c_out % p:
                raise SystemExit(f"ERROR {name}: P = {p} does not divide C_OUT = {c_out}")
            path = os.path.join(MEM, f"{name}_w_p{p}.mem")
            if not args.check:
                with open(path, "w", newline="\n") as f:
                    f.write("\n".join(pack(orig, c_out, k_len, p)) + "\n")
            lines = read_tokens(path)
            ok = len(lines) == c_out * k_len // p and unpack(lines, c_out, k_len, p) == orig
            bad += not ok
            n_files += 1
            print(f"[{'PASS' if ok else 'FAIL'}] {name}_w_p{p}.mem: {len(lines)} lines x {2 * p} hex digits, "
                  f"unpacked == {name}_w.mem")
    print(f"PACK_{'CHECK' if args.check else 'DONE'} files={n_files} fail={bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
