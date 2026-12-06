"""cocotb test of rtl/maxpool2x2.v (2x2 max pool, stride 2, odd last row/column dropped, spec section 2).

Input: the golden conv output convK_XXX.hex; expected: the golden pool output poolK_XXX.hex.
Each expected file is first checked against golden.maxpool2 applied to the input file, so the
reference is the golden model; nothing is derived from the RTL.
Environment: LAYER (pool1/pool2/pool3), NVEC (vectors in the streaming test).
"""

import os
import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock

from stream_util import pixels, read_hex, reset, run

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import golden  # noqa: E402

LAYER = os.environ.get("LAYER", "pool1")
NVEC = int(os.environ.get("NVEC", "50"))
# pool layer: (input file, W = H, C)
SHAPE = {"pool1": ("conv1", 30, 16), "pool2": ("conv2", 13, 32), "pool3": ("conv3", 4, 64)}
SRC, HW, C = SHAPE[LAYER]
OHW = HW // 2


def load(i):
    xb = read_hex(f"{SRC}_{i:03d}.hex")
    yb = read_hex(f"{LAYER}_{i:03d}.hex")
    # golden check of the expected file: HWC bytes -> (1, C, H, W) -> golden.maxpool2 -> HWC
    xa = np.array(xb, dtype=np.uint8).reshape(HW, HW, C).transpose(2, 0, 1)[None]
    yg = golden.maxpool2(xa)[0].transpose(1, 2, 0).reshape(-1)
    assert yg.tolist() == yb, f"vector {i:03d}: golden.maxpool2 differs from {LAYER}_{i:03d}.hex"
    x, y = pixels(xb, C), pixels(yb, C)
    assert len(x) == HW * HW and len(y) == OHW * OHW
    return x, y


def check(got, exp, tag):
    assert len(got) == len(exp), f"{tag}: {len(got)} outputs, expected {len(exp)}"
    bad = [i for i in range(len(exp)) if got[i] != exp[i]]
    assert not bad, f"{tag}: first mismatch at output {bad[0]} (frame {bad[0] // (OHW * OHW)})"


@cocotb.test()
async def test_vectors_streaming(dut):
    """All vectors back to back at full rate: output == golden pool output."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    data = [load(i) for i in range(NVEC)]
    got, _, _ = await run(dut, [x for x, _ in data], NVEC * OHW * OHW, lambda d: int(d.out_data.value))
    check(got, [p for _, y in data for p in y], LAYER)
    dut._log.info("%s: %d vectors, %d output pixels bit-exact (%d bytes per image)",
                  LAYER, NVEC, len(got), OHW * OHW * C)


@cocotb.test()
async def test_vectors_with_gaps_and_stalls(dut):
    """Random input gaps and random out_ready = 0: still bit-exact."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(11)
    data = [load(i) for i in (0, 20, 37, 49)]
    got, _, _ = await run(dut, [x for x, _ in data], 4 * OHW * OHW, lambda d: int(d.out_data.value), 0.3, 0.5)
    check(got, [p for _, y in data for p in y], LAYER + " gaps/stalls")
    dut._log.info("%s: 4 vectors with input gaps and output stalls bit-exact", LAYER)
