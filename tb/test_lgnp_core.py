"""L02-P - cocotb test of rtl/l02p/lgnp_core.v (BRAM-programmed logic gate network) against the
NumPy golden (python/l02_golden.py): label and the 4 class counts of every image must be equal.
The network is the one packed by python/l02p_pack.py from L02P_JSON.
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
import l02_golden  # noqa: E402

NVEC = int(os.environ.get("NVEC", "4"))
NET = l02_golden.load(os.environ["L02P_JSON"])
CW = int(np.ceil(np.log2(NET["g"] + 1)))
CYC = int(os.environ.get("L02P_CYCLES", "100000"))


def load(i):
    vals = read_hex(f"img_{i:03d}.hex")                                   # row, column, channel
    img = np.array(vals, dtype=np.uint8).reshape(32, 32, 3).transpose(2, 0, 1)[None]
    lab, cnt = l02_golden.infer(img, NET)
    return pixels(vals, 3), (int(lab[0]), [int(v) for v in cnt[0]])


def sample(dut):
    v = int(dut.out_count.value)
    return int(dut.out_label.value), [(v >> (CW * c)) & ((1 << CW) - 1) for c in range(4)]


@cocotb.test()
async def test_images(dut):
    """Images back to back: label and class counts == golden; cycles per image."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    data = [load(i) for i in range(NVEC)]
    got, stamps, starts = await run(dut, [x for x, _ in data], NVEC, sample, timeout=CYC * (NVEC + 1))
    exp = [e for _, e in data]
    assert len(got) == NVEC, f"{len(got)} results for {NVEC} images"
    bad = [i for i in range(NVEC) if got[i] != exp[i]]
    assert not bad, f"image {bad[0]}: got {got[bad[0]]} golden {exp[bad[0]]}"
    latency = stamps[0] - starts[0]
    period = (stamps[-1] - stamps[0]) / max(1, NVEC - 1)
    dut._log.info("lgnp_core: %d images bit-exact (label + 4 counts); first image %d cycles from its "
                  "first pixel, one result every %.0f cycles back to back", NVEC, latency, period)
    print(f"LGNP_CYCLES latency={latency} period={period:.0f}")


@cocotb.test()
async def test_images_with_gaps_and_stalls(dut):
    """Two images with random input gaps and a slow reader (out_ready low 90% of the cycles)."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(17)
    data = [load(i) for i in (37, 3)]
    got, _, _ = await run(dut, [x for x, _ in data], 2, sample, 0.3, 0.9, timeout=CYC * 4)
    assert got == [e for _, e in data], f"got {got}"
