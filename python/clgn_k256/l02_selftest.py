"""L02 self-test: every training option must export a hard network that the NumPy golden
(and therefore the RTL generator) evaluates exactly like the PyTorch hard forward.

For each option set: build a small LGN, randomize its gate and wiring logits, export it,
run python/l02_golden.py infer() on random images and compare all class counts.
Also checks: light truth-table ids, a training step runs (finite loss, gradients), and the
soft forward equals the hard forward when all logits are saturated.

Usage: python python/l02_selftest.py
"""

import argparse
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l02_golden as golden                                     # noqa: E402
from l02_lgn import GATE_COEF, LGN, GateFn, export             # noqa: E402

CASES = [
    dict(param="raw", sampling="soft"),
    dict(param="raw", sampling="gumbel"),
    dict(param="raw", sampling="hard"),
    dict(param="light", sampling="soft"),
    dict(param="light", sampling="gumbel"),
    dict(param="raw", sampling="soft", cand_conv=4, cand_head=4),
    dict(param="light", sampling="soft", cand_conv=8, cand_head=4, two_ch=False),
    dict(param="raw", sampling="gumbel", cand_conv=4, share=4, res=2.0),
    dict(param="raw", sampling="soft", head_share=4),
    dict(param="light", sampling="soft", share=2, head_share=2),
    dict(param="raw", sampling="soft", color="ycocg", thr=[[5, 60, 200], [100, 128, 150], [90, 128, 170]]),
    dict(param="raw", sampling="soft", node="lut", lut_n=6),
    dict(param="raw", sampling="soft", pad=True, ks=[4, 8, 8, 16]),
    dict(param="raw", sampling="soft", pad=True, ks=[4, 8, 8, 16], wire="hash", head=(64, 32, 16)),
    dict(param="raw", sampling="soft", color="ycocg", thr=[[5, 60, 200], [100, 128, 150], [90, 128, 170]],
         thr_learn=True),
    dict(param="light", sampling="soft", pad=True, ks=[4, 8, 8, 16], node="lut", color="ycocg"),
    dict(param="raw", sampling="soft", node="lut", lut_n=6, lut_mode="ml"),
    dict(param="light", sampling="soft", node="lut", lut_n=4, two_ch=False, color="ycocg"),
]


def check_light_ids():
    g = GateFn("light")
    for gid in range(16):
        t = torch.tensor([(gid >> 3) & 1, (gid >> 2) & 1, (gid >> 1) & 1, gid & 1], dtype=torch.float32)
        z = t * 2 - 1                                               # logits with that truth table
        assert g.ids(z).item() == gid
        assert torch.equal(g.coef(z, True), GATE_COEF[gid]), gid
    print("light truth table -> difflogic id and coefficients: OK (16 gates)")


def main():
    torch.manual_seed(0)
    check_light_ids()
    rng = np.random.default_rng(1)
    img = torch.from_numpy(rng.integers(0, 256, (64, 3, 32, 32), dtype=np.uint8))
    for case in CASES:
        kw = dict(case)
        ks = kw.pop("ks", (8, 16, 16))
        hd = kw.pop("head", (64, 32))
        m = LGN(t=3, ks=ks, head=hd, **kw)
        with torch.no_grad():
            for n, p in m.named_parameters():
                p.copy_(torch.randn_like(p) * 3)
        # one training step
        m.train()
        loss = torch.nn.functional.cross_entropy(m(img[:16]) / m.tau, torch.randint(0, 4, (16,)))
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is not None for p in m.parameters())
        with tempfile.TemporaryDirectory() as d:
            ck, js = os.path.join(d, "m.pt"), os.path.join(d, "m.json")
            torch.save({"cfg": m.cfg, "state": m.state_dict(), "epoch": 0, "val": 0.0}, ck)
            export(argparse.Namespace(ckpt=ck, out=js))
            net = golden.load(js)
        m.eval()
        with torch.no_grad():
            ref = m(img, hard=True).numpy().astype(np.int64)
        got = golden.infer(img.numpy(), net)[1]
        assert (ref == got).all(), f"golden != torch hard for {case}"
        # saturated logits: soft forward == hard forward (only meaningful for soft sampling)
        if case["sampling"] == "soft":
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n.endswith(".tt") or (n.endswith(".z") and case["param"] == "light"):
                        p.copy_(torch.sign(p) * 100)
                    else:                                       # softmax logits -> one-hot
                        p.copy_(torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]) * 100.0)
                m.train()
                soft = m(img)
                m.eval()
                hard = m(img, hard=True)
            assert torch.allclose(soft, hard, atol=1e-3), f"soft != hard when saturated for {case}"
        print(f"{case}: golden == torch hard on 64 images, train step OK")
    print("L02_SELFTEST_PASS")


if __name__ == "__main__":
    main()
