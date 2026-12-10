"""cocotb test of rtl/chan_gather.v: byte stream (HWC order) -> pixels of C channels (spec section 4).

Expected pixel = the C bytes in arrival order, byte j at out_data[j*8 +: 8] (tb/stream_util.pixels,
the same packing as the pixel input of conv3x3). Environment: GC (number of channels).
"""

import os
import random

import cocotb
from cocotb.clock import Clock

from stream_util import pixels, reset, run

C = int(os.environ.get("GC", "16"))
NPIX = 300


@cocotb.test()
async def test_full_rate(dut):
    """Bytes back to back, out_ready = 1."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    rng = random.Random(C)
    data = [rng.randrange(256) for _ in range(NPIX * C)]
    got, _, _ = await run(dut, [data], NPIX, lambda d: int(d.out_data.value))
    assert got == pixels(data, C), f"C={C}: first mismatch at pixel {next(i for i, (a, b) in enumerate(zip(got, pixels(data, C))) if a != b)}"
    dut._log.info("C=%d: %d pixels correct at full rate", C, NPIX)


@cocotb.test()
async def test_gaps_and_stalls(dut):
    """Random input gaps and random out_ready = 0."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(100 + C)
    rng = random.Random(200 + C)
    data = [rng.randrange(256) for _ in range(NPIX * C)]
    got, _, _ = await run(dut, [data], NPIX, lambda d: int(d.out_data.value), 0.3, 0.5)
    assert got == pixels(data, C), f"C={C}: gaps/stalls mismatch"
    dut._log.info("C=%d: %d pixels correct with input gaps and output stalls", C, NPIX)
