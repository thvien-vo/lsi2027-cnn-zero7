"""cocotb test of rtl/fc_argmax.v: fc layer (no ReLU, int32 logits) + argmax (spec section 3).

MODE=vectors (default): weights rtl/mem/fc_w.mem, fc_b.mem; input pool3_XXX.hex, expected
  fc_XXX.hex (logits) and label_XXX.txt from the golden model.
MODE=ties: weights FC_W / FC_B written by scripts/run_fc.py, chosen so that
  logit[o] = x[o] - x[4] (x = flattened pool3 input, index c*4 + p as in golden.infer; every
  other weight is 0 and the bias is 0). The inputs x[0..4] of each case make 2, 3 or 4 logits
  equal, at positive, zero and negative values. Spec section 3: argmax picks the SMALLEST index
  on ties. The expected label of each case is written by hand from that rule and must also equal
  np.argmax of the logits computed with the golden formula (flat @ W.T + b).
"""

import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock

from stream_util import VEC, pixels, read_hex, reset, run

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

MODE = os.environ.get("MODE", "vectors")
NVEC = int(os.environ.get("NVEC", "50"))
NPIX, C, NO = 4, 64, 4

# (name, x[0..3], x[4], expected label by the spec rule "smallest index on ties")
TIE_CASES = [
    ("2-way tie, indices 1 and 2, positive", (10, 50, 50, 20), 0, 1),
    ("2-way tie, indices 0 and 3, positive", (90, 10, 20, 90), 0, 0),
    ("2-way tie, indices 2 and 3, positive", (1, 2, 9, 9), 0, 2),
    ("3-way tie, indices 1, 2, 3, positive", (30, 70, 70, 70), 0, 1),
    ("3-way tie, indices 0, 2, 3, positive", (64, 63, 64, 64), 0, 0),
    ("4-way tie, positive", (40, 40, 40, 40), 0, 0),
    ("4-way tie at zero", (0, 0, 0, 0), 0, 0),
    ("2-way tie, indices 1 and 2, negative", (100, 150, 150, 20), 200, 1),
    ("2-way tie, indices 2 and 3, negative", (3, 1, 7, 7), 255, 2),
    ("3-way tie, indices 0, 1, 3, negative", (5, 5, 1, 5), 255, 0),
    ("3-way tie, indices 1, 2, 3, negative", (0, 9, 9, 9), 50, 1),
    ("4-way tie, negative", (7, 7, 7, 7), 100, 0),
    # acc[3] equal to the max of acc[0..2] (the two-part argmax of fc_argmax compares acc[3] last)
    ("acc[3] = max(acc[0..2]) at index 1, positive", (10, 50, 20, 50), 0, 1),
    ("acc[3] = max(acc[0..2]) at index 0, positive", (70, 30, 30, 70), 0, 0),
    ("acc[3] = max(acc[0..2]) at index 2, positive", (5, 6, 9, 9), 0, 2),
    ("acc[3] = max(acc[0..2]) at index 1, negative", (3, 8, 1, 8), 200, 1),
    ("acc[3] = max(acc[0..2]) at index 0, negative", (9, 4, 2, 9), 255, 0),
    ("acc[3] one above max(acc[0..2]), positive", (50, 50, 50, 51), 0, 3),
    ("acc[3] one above max(acc[0..2]), negative", (7, 7, 7, 8), 100, 3),
    ("no tie, control", (3, 2, 9, 8), 0, 2),
    ("no tie, negative control", (3, 2, 9, 8), 250, 2),
]


def s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def read_mem(path, bits):
    vals = [int(t, 16) for t in Path(path).read_text().split()]
    return np.array([v - (1 << bits) if v >= 1 << (bits - 1) else v for v in vals], dtype=np.int64)


def golden_fc(flat, w, b):
    """Same integer operations as golden.infer: logits = flat @ W.T + b, argmax = first max."""
    acc = np.asarray(flat, dtype=np.int64) @ w.reshape(NO, NPIX * C).T + b
    assert acc.min() >= -(1 << 31) and acc.max() < (1 << 31)
    return int(np.argmax(acc)), [int(v) for v in acc]


def sample(dut):
    v = int(dut.out_logits.value)
    return int(dut.out_label.value), [s32((v >> (32 * o)) & 0xFFFFFFFF) for o in range(NO)]


def load(i):
    x = pixels(read_hex(f"pool3_{i:03d}.hex"), C)
    logits = [s32(v) for v in read_hex(f"fc_{i:03d}.hex")]
    label = int((VEC / f"label_{i:03d}.txt").read_text().split()[0])
    return x, (label, logits)


def tie_frame(xs, x4, rng):
    """Pool3 frame (4 pixels x 64 channels) with flat x[i], i = c*4 + p, set for i = 0..4."""
    flat = [rng.randrange(256) for _ in range(NPIX * C)]     # weight 0 on these entries
    for i, v in enumerate(xs):
        flat[i] = v
    flat[4] = x4
    frame = []
    for p in range(NPIX):
        v = 0
        for c in range(C):
            v |= flat[c * NPIX + p] << (8 * c)
        frame.append(v)
    return flat, frame


@cocotb.test(skip=MODE != "vectors")
async def test_vectors(dut):
    """pool3 of every vector -> 4 int32 logits and the label, equal to golden."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    data = [load(i) for i in range(NVEC)]
    got, stamps, starts = await run(dut, [x for x, _ in data], NVEC, sample)
    exp = [e for _, e in data]
    assert len(got) == NVEC, f"{len(got)} results for {NVEC} vectors"
    bad = [i for i in range(NVEC) if got[i] != exp[i]]
    assert not bad, f"vector {bad[0]}: got {got[bad[0]]} golden {exp[bad[0]]}"
    dut._log.info("fc: %d vectors, logits and labels bit-exact; %d cycles per frame",
                  NVEC, stamps[0] - starts[0])


@cocotb.test(skip=MODE != "vectors")
async def test_vectors_with_gaps_and_stalls(dut):
    """Random gaps and stalls (out_ready low while the next frame is computed)."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(13)
    idx = [0, 1, 20, 37, 49]
    data = [load(i) for i in idx]
    got, _, _ = await run(dut, [x for x, _ in data], len(idx), sample, 0.3, 0.995)
    exp = [e for _, e in data]
    assert got == exp, f"got {got} golden {exp}"
    dut._log.info("fc: %d vectors with input gaps and output stalls bit-exact", len(idx))


@cocotb.test(skip=MODE != "ties")
async def test_ties(dut):
    """Equal logits: the label must be the smallest index among the maxima (spec section 3)."""
    w = read_mem(os.environ["FC_W"], 8)
    b = read_mem(os.environ["FC_B"], 32)
    rng = random.Random(2027)
    frames, exp = [], []
    for name, xs, x4, label in TIE_CASES:
        flat, frame = tie_frame(xs, x4, rng)
        g_label, g_logits = golden_fc(flat, w, b)
        assert g_logits == [x - x4 for x in xs], f"{name}: tie weights do not give x[o] - x[4]"
        top = max(g_logits)
        assert g_logits.index(top) == label == g_label, f"{name}: expected label {label} breaks the spec rule"
        frames.append(frame)
        exp.append((label, g_logits))
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(17)
    got, _, _ = await run(dut, frames, len(frames), sample, 0.2, 0.5)
    assert len(got) == len(exp), f"{len(got)} results for {len(exp)} cases"
    for (name, *_), g, e in zip(TIE_CASES, got, exp):
        n_max = e[1].count(max(e[1]))
        dut._log.info(f"{name}: logits {g[1]} label {g[0]} (expected {e[0]}, {n_max} equal maxima)")
        assert g == e, f"{name}: got label {g[0]} logits {g[1]}, expected label {e[0]} logits {e[1]}"
    dut._log.info("fc ties: %d/%d cases give the smallest index among equal maxima", len(got), len(exp))
