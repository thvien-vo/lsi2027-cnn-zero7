"""M02 step 4 - Compare the integer golden model with the fake-quant (Brevitas) network.

Reports the label agreement on the 4,000 test images and, per layer, how many activation
values differ between the golden uint8 outputs and the fake-quant outputs (as integer codes).
Usage: python python/compare_golden.py [--ckpt python/out/qat_best_w2.pt]
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_splits  # noqa: E402
from golden import infer, load_params  # noqa: E402
from qat import QuantCnn  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(OUT, "qat_best_w2.pt"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    ck = torch.load(args.ckpt, map_location="cpu")
    q = QuantCnn(ck["width_mult"])
    q.load_state_dict(ck["state_dict"])
    q.eval()
    p = load_params()
    x, y = load_splits()["test"]

    acts = {}
    for name in ("act1", "act2", "act3"):
        getattr(q, name).register_forward_hook(lambda m, i, o, n=name: acts.__setitem__(n, o))
    scales = {n: float(getattr(q, n).act_quant.scale().detach()) for n in ("act1", "act2", "act3")}

    g_lab, f_lab = [], []
    diff = {k: 0 for k in ("conv1", "conv2", "conv3")}
    total = {k: 0 for k in diff}
    with torch.no_grad():
        for k in range(0, len(x), 500):
            xb = x[k:k + 500]
            fl = q(xb.float() / 255.0).argmax(1).numpy()
            gl, _, lay = infer(xb.numpy(), p, layers=True)
            f_lab.append(fl)
            g_lab.append(gl)
            for i, nm in enumerate(("conv1", "conv2", "conv3"), 1):
                code = torch.round(acts[f"act{i}"] / scales[f"act{i}"]).numpy().astype(np.int64)
                diff[nm] += int((code != lay[nm].astype(np.int64)).sum())
                total[nm] += code.size
    g_lab, f_lab = np.concatenate(g_lab), np.concatenate(f_lab)
    yy = y.numpy()
    same = float((g_lab == f_lab).mean())
    print(f"fake-quant accuracy: {(f_lab == yy).mean() * 100:.2f}%   golden accuracy: {(g_lab == yy).mean() * 100:.2f}%")
    for nm in diff:
        print(f"{nm}: {diff[nm]} of {total[nm]} activation values differ ({diff[nm] / total[nm] * 100:.4f}%)")
    print(f"label agreement golden vs fake-quant: {same * 100:.2f}% "
          f"({int((g_lab == f_lab).sum())}/{len(g_lab)}), differing images: {int((g_lab != f_lab).sum())}")
    print("COMPARE_PASS" if same >= 0.995 else "COMPARE_FAIL (< 99.5%)")


if __name__ == "__main__":
    main()
