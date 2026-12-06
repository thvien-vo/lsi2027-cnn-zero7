import os
import random

import cocotb
from cocotb.clock import Clock

from stream_util import pixels, read_hex, reset, run

LAYER = os.environ.get("LAYER", "pool1")
NVEC = int(os.environ.get("NVEC", "50"))
# pool layer: (input file, W=H, C)
SHAPE = {"pool1": ("conv1", 30, 16), "pool2": ("conv2", 13, 32), "pool3": ("conv3", 4, 64)}
SRC, HW, C = SHAPE[LAYER]
OHW = HW // 2


def load(i):
    x = pixels(read_hex(f"{SRC}_{i:03d}.hex"), C)
    y = pixels(read_hex(f"{LAYER}_{i:03d}.hex"), C)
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
    dut._log.info("%s: %d vectors, %d output pixels bit-exact", LAYER, NVEC, len(got))


@cocotb.test()
async def test_vectors_with_gaps_and_stalls(dut):
    """Random input gaps and random out_ready = 0: still bit-exact."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(11)
    data = [load(i) for i in (0, 20, 37, 49)]
    got, _, _ = await run(dut, [x for x, _ in data], 4 * OHW * OHW, lambda d: int(d.out_data.value), 0.3, 0.5)
    check(got, [p for _, y in data for p in y], LAYER + " gaps/stalls")
