"""Quick self-test of the Z7 pipeline on synthetic data (CPU, about a minute, no CIFAR needed).

Checks: layer sizes of the presets, float stage, LSQ QAT stage, integer export round trip,
golden numpy model == PyTorch integer model on every layer, test vectors, report.
Prints Z7_SELFTEST_PASS at the end.
Usage: python python/z7/selftest.py
"""

import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models import PRESETS, arch_config, size_report  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))


def synthetic_npz(path, seed=0):
    """4 classes that differ by colour tint and stripe direction, plus noise."""
    rng = np.random.RandomState(seed)

    def make(n):
        y = rng.randint(0, 4, n)
        x = rng.randint(0, 120, (n, 3, 32, 32)).astype(np.int32)
        yy, xx = np.mgrid[0:32, 0:32]
        for i in range(n):
            x[i, y[i] % 3] += 100
            x[i, :, :, :] += (60 * (((yy if y[i] < 2 else xx) // 4) % 2))[None]
        return np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int64)

    tx, ty = make(800)
    vx, vy = make(200)
    sx, sy = make(400)
    np.savez(path, train_x=tx, train_y=ty, val_x=vx, val_y=vy, test_x=sx, test_y=sy)


def run(cmd):
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2500:])
    if r.returncode != 0:
        print(r.stderr[-4000:])
        raise SystemExit(f"Z7_SELFTEST_FAIL: {cmd[0]} exited {r.returncode}")
    return r.stdout


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    m = size_report(arch_config("z7m"))
    print(f"Z7-M: params {m['params']:,} weight bits {m['weight_bits']:,} MACs {m['macs']:,}")
    assert m["weights"] == 80_736 and m["params"] == 80_740, m["weights"]
    assert m["weight_bits"] == 350_976 and m["macs"] == 9_148_416, (m["weight_bits"], m["macs"])
    s = size_report(arch_config("z7s"))
    assert s["fc_in"] == 256 and s["weights"] == 3 * 16 * 9 + 16 * 32 * 9 + 32 * 64 * 9 + 256 * 4, s
    for k in PRESETS:
        print(f"preset {k}: {size_report(arch_config(k))['weight_bits']:,} weight bits")
    with tempfile.TemporaryDirectory() as td:
        npz = os.path.join(td, "synthetic.npz")
        synthetic_npz(npz)
        common = ["--data-npz", npz, "--device", "cpu", "--overwrite", "--seed", "1"]
        for arch, w in (("z7m", ["8", "16", "16"]), ("z7s", ["8", "8", "16"])):
            out = run(["python/z7/train.py", "float", "--arch", arch, "--widths", *w, "--epochs", "3",
                       "--run", f"selftest_float_{arch}", "--augmix", "0.3", *common])
            assert "FLOAT_DONE" in out
            out = run(["python/z7/train.py", "qat", "--init", f"python/out/z7/selftest_float_{arch}/best.pt",
                       "--epochs", "2", "--run", f"selftest_qat_{arch}", *common])
            assert "QAT_DONE" in out
            out = run(["python/z7/final_test.py", "--run", f"python/out/z7/selftest_qat_{arch}",
                       "--data-npz", npz, "--device", "cpu", "--force"])
            assert "BIT_EXACT" in out and "FINAL_TEST_PASS" in out
            vec = os.path.join(ROOT, "python", "out", "z7", f"selftest_qat_{arch}", "vectors")
            assert len([f for f in os.listdir(vec) if f.startswith("img_")]) == 50
            w2 = open(os.path.join(ROOT, "python", "out", "z7", f"selftest_qat_{arch}", "export", "conv2_w.mem")).read().split()
            assert all(len(t) == 1 for t in w2), "conv2 must be exported as int4 (1 hex digit)"
        out = run(["python/z7/report.py", "--out", os.path.join(td, "report.md")])
        assert "REPORT_DONE" in out and "selftest_" not in open(os.path.join(td, "report.md")).read()
    print("Z7_SELFTEST_PASS")


if __name__ == "__main__":
    main()
