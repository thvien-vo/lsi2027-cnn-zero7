import os
import random

import cocotb
from cocotb.clock import Clock

from stream_util import VEC, pixels, read_hex, reset, run

NVEC = int(os.environ.get("NVEC", "50"))


def s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def load(i):
    x = pixels(read_hex(f"pool3_{i:03d}.hex"), 64)
    logits = [s32(v) for v in read_hex(f"fc_{i:03d}.hex")]
    label = int((VEC / f"label_{i:03d}.txt").read_text().split()[0])
    return x, (label, logits)


def sample(dut):
    v = int(dut.out_logits.value)
    return int(dut.out_label.value), [s32((v >> (32 * o)) & 0xFFFFFFFF) for o in range(4)]


@cocotb.test()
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


@cocotb.test()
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
