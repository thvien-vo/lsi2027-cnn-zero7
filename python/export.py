"""M02 step 2 - Export the integer parameters of the QAT network.

For every layer writes int8 weights, int32 biases and (conv layers) the per-channel
requantization pair (M, n) to rtl/mem/*.mem (one hex number per line, two's complement for
signed values) and the full description to rtl/mem/quant_params.json.
Requantization (spec section 3): y = clamp((acc * M + 2^(n-1)) >> n, 0, 255), M < 2^16, n in 0..31.
Usage: python python/export.py [--ckpt python/out/qat_best_w2.pt]
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qat import QuantCnn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "python", "out")
MEM = os.path.join(ROOT, "rtl", "mem")
INPUT_SCALE = 1.0 / 255.0
# spec v4 section 3: the RTL may truncate the accumulator to 25-bit signed, so every
# layer needs acc_bound < 2^24
ACC_HW_LIMIT = 2 ** 24


def check_acc_bound(name, bound):
    """Stop the export if the worst-case accumulator does not fit the 25-bit hardware accumulator."""
    if bound >= ACC_HW_LIMIT:
        raise SystemExit(f"ERROR {name}: acc_bound {bound:,} >= 2^24 = {ACC_HW_LIMIT:,}; the 25-bit "
                         f"hardware accumulator (spec v4 section 3) would overflow. Export stopped.")


def write_mem(name, values, digits):
    mask = (1 << (4 * digits)) - 1
    with open(os.path.join(MEM, name), "w", newline="\n") as f:
        for v in values:
            f.write(f"{int(v) & mask:0{digits}x}\n")


def choose_mn(r):
    """Largest n in 0..31 with M = round(r * 2^n) < 2^16 (best precision)."""
    assert 0.0 < r < 65535.0, r
    n = 31
    while n > 0 and round(r * 2 ** n) > 65535:
        n -= 1
    m = round(r * 2 ** n)
    assert 1 <= m <= 65535
    return m, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(OUT, "qat_best_w2.pt"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(MEM, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu")
    q = QuantCnn(ck["width_mult"])
    q.load_state_dict(ck["state_dict"])
    q.eval()

    layers = [("conv1", q.conv1, q.act1), ("conv2", q.conv2, q.act2),
              ("conv3", q.conv3, q.act3), ("fc", q.fc, None)]
    params = {
        "format": {
            "weights": "int8, two's complement, 2 hex digits per line, one weight per line",
            "weight_order_conv": "[out_channel][in_channel][ky][kx] (PyTorch layout), row-major flatten",
            "weight_order_fc": "[out][in]; in = c*4 + y*2 + x of the pooled 2x2xC map (PyTorch flatten of C,2,2)",
            "bias": "int32, two's complement, 8 hex digits per line, one per output channel, scale s_in*s_w[c]",
            "m": "uint16, 4 hex digits per line, one per output channel (conv layers only)",
            "n": "right shift 0..31, 2 hex digits per line, one per output channel (conv layers only)",
            "requant": "y = clamp((acc*M + (n>0 ? 1<<(n-1) : 0)) >> n, 0, 255), arithmetic shift, acc int32, product needs 48 bits",
            "input": "uint8 pixel x, scale 1/255, zero-point 0 (mean/std already folded into conv1)",
        },
        "layers": {},
    }
    s_in = INPUT_SCALE
    with torch.no_grad():
        for name, layer, act in layers:
            qw = layer.quant_weight()
            w_int = qw.int().numpy().astype(np.int64)
            s_w = qw.scale.detach().reshape(-1).double().numpy()
            if s_w.size == 1:                       # per-tensor scale (fc): same value for every output
                s_w = np.repeat(s_w, w_int.shape[0])
            assert w_int.min() >= -127 and w_int.max() <= 127, (name, w_int.min(), w_int.max())
            b_float = layer.bias.detach().double().numpy()
            b_int = np.round(b_float / (s_in * s_w)).astype(np.int64)
            # int32 accumulator bound: sum|w|*255 + |b| must fit in int32
            wf = w_int.reshape(w_int.shape[0], -1)
            bound = int((np.abs(wf).sum(1) * 255 + np.abs(b_int)).max())
            assert bound < 2 ** 31, (name, bound)
            check_acc_bound(name, bound)
            entry = {"shape": list(w_int.shape), "s_in": s_in,
                     "s_w": s_w.tolist(), "acc_bound": bound}
            write_mem(f"{name}_w.mem", w_int.reshape(-1), 2)
            write_mem(f"{name}_b.mem", b_int, 8)
            entry["bias_int"] = b_int.tolist()
            if act is not None:
                s_out = float(act.act_quant.scale())
                assert float(act.act_quant.zero_point()) == 0.0
                ratios = s_in * s_w / s_out
                mn = [choose_mn(float(r)) for r in ratios]
                m_arr = [m for m, _ in mn]
                n_arr = [n for _, n in mn]
                err = max(abs(m / 2 ** n - r) / r for (m, n), r in zip(mn, ratios))
                write_mem(f"{name}_m.mem", m_arr, 4)
                write_mem(f"{name}_n.mem", n_arr, 2)
                entry.update({"s_out": s_out, "M": m_arr, "n": n_arr,
                              "max_rel_err_mn": err, "min_M": min(m_arr)})
                print(f"{name}: w{tuple(w_int.shape)} s_out={s_out:.5f} "
                      f"M in [{min(m_arr)},{max(m_arr)}] n in [{min(n_arr)},{max(n_arr)}] "
                      f"max rel err of M/2^n = {err:.2e}  acc bound {bound:,} (< 2^24)")
                s_in = s_out
            else:
                entry["logit_scale"] = float(s_in * s_w[0])
                assert float(s_w.max()) == float(s_w.min()), "fc scale must be shared by all outputs"
                print(f"{name}: w{tuple(w_int.shape)} shared weight scale = {s_w[0]:.6f}, "
                      f"logit scale = {s_in * s_w[0]:.3e} for all 4 classes  acc bound {bound:,}")
            params["layers"][name] = entry
    with open(os.path.join(MEM, "quant_params.json"), "w", newline="\n") as f:
        json.dump(params, f, indent=1)
    files = sorted(os.listdir(MEM))
    print(f"EXPORT_DONE {len(files)} files in {MEM}: {', '.join(files)}")


if __name__ == "__main__":
    main()
