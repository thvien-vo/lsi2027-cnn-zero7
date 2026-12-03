import os
import random

import cocotb
from cocotb.clock import Clock

from stream_util import VEC, pixels, read_hex, reset, run

NVEC = int(os.environ.get("NVEC", "50"))


def s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def load(i):
    x = pixels(read_hex(f"img_{i:03d}.hex"), 3)
    logits = [s32(v) for v in read_hex(f"fc_{i:03d}.hex")]
    label = int((VEC / f"label_{i:03d}.txt").read_text().split()[0])
    return x, (label, logits)


def sample(dut):
    v = int(dut.out_logits.value)
    return int(dut.out_label.value), [s32((v >> (32 * o)) & 0xFFFFFFFF) for o in range(4)]


@cocotb.test()
async def test_images(dut):
    """Images back to back through the whole network: label and logits == golden."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    data = [load(i) for i in range(NVEC)]
    got, stamps, starts = await run(dut, [x for x, _ in data], NVEC, sample, timeout=200_000 * NVEC)
    exp = [e for _, e in data]
    assert len(got) == NVEC, f"{len(got)} results for {NVEC} images"
    bad = [i for i in range(NVEC) if got[i] != exp[i]]
    assert not bad, f"image {bad[0]}: got {got[bad[0]]} golden {exp[bad[0]]}"
    latency = stamps[0] - starts[0]
    period = (stamps[-1] - stamps[0]) / max(1, NVEC - 1)
    dut._log.info("core: %d images bit-exact; latency of the first image %d cycles, "
                  "one result every %.0f cycles back to back", NVEC, latency, period)
    print(f"CORE_CYCLES latency={latency} period={period:.0f}")


@cocotb.test()
async def test_images_with_gaps_and_stalls(dut):
    """Two images with random input gaps and a slow reader."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(17)
    data = [load(i) for i in (10, 37)]
    got, _, _ = await run(dut, [x for x, _ in data], 2, sample, 0.3, 0.9, timeout=600_000)
    assert got == [e for _, e in data], f"got {got}"
