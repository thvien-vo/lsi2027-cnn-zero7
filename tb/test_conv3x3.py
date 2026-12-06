"""cocotb test of rtl/conv3x3.v against the golden model (spec section 3, spec v4 accumulator note).

Expected outputs come from tb/vectors/ (golden per-layer outputs) and the expected accumulators
from golden.conv3x3 on the same input; nothing is derived from the RTL.
Environment: LAYER (conv1/conv2/conv3), P, N_VEC (vectors in test_vectors), GAP and BP
(probabilities of an idle input cycle and of out_ready = 0).
"""

import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge
from cocotb.utils import get_sim_time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import golden  # noqa: E402

VEC = ROOT / "tb" / "vectors"
# layer: (H, W, C_IN, C_OUT, input vector prefix)
LAYERS = {"conv1": (32, 32, 3, 16, "img"), "conv2": (15, 15, 16, 32, "pool1"), "conv3": (6, 6, 32, 64, "pool2")}
LAYER = os.environ.get("LAYER", "conv1")
P = int(os.environ.get("P", "8"))
N_VEC = int(os.environ.get("N_VEC", "50"))
GAP = float(os.environ.get("GAP", "0.1"))
BP = float(os.environ.get("BP", "0.1"))
H, W, C_IN, C_OUT, IN_PREFIX = LAYERS[LAYER]
HO, WO = H - 2, W - 2
K = 9 * C_IN
PERIOD = 10
ACC_LO, ACC_HI = -(1 << 24), (1 << 24) - 1          # 25-bit signed (spec v4 section 3)
PARAMS = golden.load_params()


def read_hex(path):
    return [int(t, 16) for t in path.read_text().split()]


def load_vector(i):
    """Input bytes (HWC), expected output bytes (HWC) and golden accumulators in output order."""
    tag = f"{i:03d}"
    x = read_hex(VEC / f"{IN_PREFIX}_{tag}.hex")
    y = read_hex(VEC / f"{LAYER}_{tag}.hex")
    assert len(x) == H * W * C_IN and len(y) == HO * WO * C_OUT
    xa = np.array(x, dtype=np.uint8).reshape(H, W, C_IN).transpose(2, 0, 1)[None]
    acc = golden.conv3x3(xa, PARAMS[LAYER]["w"], PARAMS[LAYER]["b"])     # (1, C_OUT, HO, WO)
    acc_seq = acc[0].transpose(1, 2, 0).reshape(-1).astype(np.int64).tolist()
    yg = golden.requant(acc, PARAMS[LAYER]["m"], PARAMS[LAYER]["n"])[0].transpose(1, 2, 0).reshape(-1)
    assert yg.tolist() == y, f"vector {tag}: golden.requant differs from {LAYER}_{tag}.hex"
    pixels = [sum(x[(r * W + c) * C_IN + ci] << (8 * ci) for ci in range(C_IN))
              for r in range(H) for c in range(W)]
    return pixels, y, acc_seq


def to_s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


async def reset(dut):
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    await RisingEdge(dut.clk_sys)


async def run(dut, frames, gap, bp):
    """Stream all frames; return output bytes, drained accumulators, first-accept and last-output times."""
    n_out = sum(len(f[1]) for f in frames)
    got, accs, times = [], [], {"first_in": None, "last_out": None}
    done = {"v": False}

    async def backpressure():
        while not done["v"]:
            dut.out_ready.value = 0 if random.random() < bp else 1
            await RisingEdge(dut.clk_sys)

    async def monitor():
        while len(got) < n_out:
            await RisingEdge(dut.clk_sys)
            await ReadOnly()
            if int(dut.dr_q.value):
                accs.append(to_s32(int(dut.drain_acc_w.value)))
            if int(dut.out_valid.value) and int(dut.out_ready.value):
                got.append(int(dut.out_data.value))
                times["last_out"] = get_sim_time("ns")
        done["v"] = True

    bp_task = cocotb.start_soon(backpressure())
    mon_task = cocotb.start_soon(monitor())
    for pixels, _, _ in frames:
        for v in pixels:
            while True:
                if random.random() < gap:
                    dut.in_valid.value = 0
                    await RisingEdge(dut.clk_sys)
                    continue
                dut.in_valid.value = 1
                dut.in_data.value = v
                await ReadOnly()
                accepted = int(dut.in_ready.value) == 1
                if accepted and times["first_in"] is None:
                    times["first_in"] = get_sim_time("ns")
                await RisingEdge(dut.clk_sys)
                if accepted:
                    break
    dut.in_valid.value = 0
    await mon_task
    bp_task.cancel()
    return got, accs, times


def check(dut, frames, got, accs):
    exp_y = [b for f in frames for b in f[1]]
    exp_acc = [a for f in frames for a in f[2]]
    assert all(ACC_LO <= a <= ACC_HI for a in exp_acc), "golden accumulator outside 25-bit signed range"
    assert all(ACC_LO <= a <= ACC_HI for a in accs), "RTL accumulator outside 25-bit signed range"
    assert len(accs) == len(exp_acc), f"{len(accs)} accumulators drained, expected {len(exp_acc)}"
    bad_acc = [i for i, (a, b) in enumerate(zip(accs, exp_acc)) if a != b]
    if bad_acc:
        i = bad_acc[0]
        dut._log.error(f"first accumulator mismatch at output {i}: RTL {accs[i]}, golden {exp_acc[i]}")
    assert len(got) == len(exp_y)
    bad_y = [i for i, (a, b) in enumerate(zip(got, exp_y)) if a != b]
    if bad_y:
        i = bad_y[0]
        dut._log.error(f"first output mismatch at {i}: RTL {got[i]}, golden {exp_y[i]}")
    return bad_acc, bad_y


@cocotb.test()
async def test_vectors(dut):
    """N_VEC vectors back to back, random idle input cycles and output back-pressure: every byte and
    every accumulator equals the golden model."""
    random.seed(2027)
    cocotb.start_soon(Clock(dut.clk_sys, PERIOD, unit="ns").start())
    await reset(dut)
    frames = [load_vector(i) for i in range(N_VEC)]
    got, accs, _ = await run(dut, frames, GAP, BP)
    bad_acc, bad_y = check(dut, frames, got, accs)
    per = HO * WO * C_OUT
    ok_img = sum(1 for i in range(N_VEC) if not any(i * per <= b < (i + 1) * per for b in bad_y))
    dut._log.info(f"{LAYER} P={P}: images matching {LAYER}_XXX.hex byte for byte {ok_img}/{N_VEC}; "
                  f"accumulators matching golden {len(accs) - len(bad_acc)}/{len(accs)}; "
                  f"max |acc| {max(abs(a) for a in accs):,} (25-bit limit {ACC_HI:,})")
    assert not bad_acc and not bad_y and ok_img == N_VEC


@cocotb.test()
async def test_cycles(dut):
    """Vector 000, no idle input cycles, out_ready always 1: cycles from the first accepted pixel to
    the last output transfer (for M03 step 7)."""
    random.seed(1)
    cocotb.start_soon(Clock(dut.clk_sys, PERIOD, unit="ns").start())
    await reset(dut)
    frames = [load_vector(0)]
    got, accs, t = await run(dut, frames, 0.0, 0.0)
    bad_acc, bad_y = check(dut, frames, got, accs)
    cycles = int((t["last_out"] - t["first_in"]) // PERIOD) + 1
    ideal = HO * WO * C_OUT * K // P
    dut._log.info(f"CYCLES {LAYER} P={P}: measured {cycles:,} (first accepted pixel -> last output), "
                  f"ideal MAC cycles {ideal:,}, overhead {cycles - ideal:,}")
    assert not bad_acc and not bad_y
