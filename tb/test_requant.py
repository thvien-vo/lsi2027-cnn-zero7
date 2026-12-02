import random
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, NextTimeStep

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import golden  # noqa: E402

LAT = 4  # spec of the block: cycles from in_valid to out_valid
ACC_MIN, ACC_MAX = -(1 << 24), (1 << 24) - 1  # signed 25-bit operand of the DSP48E1


def golden_y(acc, m, n):
    a = np.array([[[[acc]]]], dtype=np.int32)
    return int(golden.requant(a, np.array([m], dtype=np.int64), np.array([n], dtype=np.int64))[0, 0, 0, 0])


def real_mn():
    """(M, n) of every output channel of conv1..conv3, from the exported .mem files."""
    p = golden.load_params()
    out = []
    for k in ("conv1", "conv2", "conv3"):
        out += [(int(a), int(b)) for a, b in zip(p[k]["m"], p[k]["n"])]
    return out


def make_cases(count):
    random.seed(7)
    mn = real_mn()
    cases = []
    # measured range of the network: |acc| < 2^22 (M02), with real (M, n)
    for _ in range(count * 6 // 10):
        m, n = random.choice(mn)
        cases.append((random.randint(-(1 << 22), (1 << 22) - 1), m, n))
    # small accumulators around the clamp thresholds, real (M, n)
    for _ in range(count * 2 // 10):
        m, n = random.choice(mn)
        cases.append((random.randint(-300, 300) * (1 << max(0, n - 16)), m, n))
    # arbitrary (M, n) over the full operand range of the block, incl. n = 0 and n = 31
    for _ in range(count - len(cases) - 8):
        cases.append((random.randint(ACC_MIN, ACC_MAX), random.randint(0, 65535), random.randint(0, 31)))
    # corner cases
    cases += [(ACC_MIN, 65535, 0), (ACC_MAX, 65535, 31), (ACC_MAX, 65535, 0), (0, 65535, 0),
              (-1, 1, 1), (1, 1, 1), (255, 1, 0), (256, 1, 0)]
    return cases


@cocotb.test()
async def test_requant_vs_golden(dut):
    """1000 accumulators (negative, huge, rounding ties): y must equal golden.requant exactly."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.acc.value = 0
    dut.m.value = 0
    dut.n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    await RisingEdge(dut.clk_sys)

    cases = make_cases(1000)
    assert len(cases) == 1000
    for acc, m, n in cases:
        assert ACC_MIN <= acc <= ACC_MAX, f"acc {acc} does not fit 25 bit signed"
        assert 0 <= m < (1 << 16) and 0 <= n <= 31

    got = []

    async def monitor():
        while True:
            await RisingEdge(dut.clk_sys)
            await ReadOnly()
            if int(dut.out_valid.value):
                got.append(int(dut.y_q.value))
            await NextTimeStep()

    cocotb.start_soon(monitor())
    first_cycle = {}
    for i, (acc, m, n) in enumerate(cases):
        dut.in_valid.value = 1
        dut.acc.value = acc
        dut.m.value = m
        dut.n.value = n
        await RisingEdge(dut.clk_sys)
        if i == 0:
            first_cycle["in"] = 0
    dut.in_valid.value = 0
    for _ in range(LAT + 2):
        await RisingEdge(dut.clk_sys)

    assert len(got) == len(cases), f"{len(got)} outputs for {len(cases)} inputs"
    bad = [i for i, (acc, m, n) in enumerate(cases) if got[i] != golden_y(acc, m, n)]
    dut._log.info("match %d/%d", len(cases) - len(bad), len(cases))
    assert not bad, f"first mismatch case {bad[0]} {cases[bad[0]]}: got {got[bad[0]]} golden {golden_y(*cases[bad[0]])}"


@cocotb.test()
async def test_latency(dut):
    """out_valid rises exactly LAT cycles after in_valid."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    dut.rst.value = 1
    dut.in_valid.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    await RisingEdge(dut.clk_sys)
    dut.in_valid.value = 1
    dut.acc.value = 1000
    dut.m.value = 40000
    dut.n.value = 16
    await RisingEdge(dut.clk_sys)
    dut.in_valid.value = 0
    cyc = 1
    while True:
        await ReadOnly()
        seen = int(dut.out_valid.value)
        await NextTimeStep()
        if seen:
            break
        await RisingEdge(dut.clk_sys)
        cyc += 1
        assert cyc < 20, "out_valid never rose"
    assert cyc == LAT, f"latency {cyc}, expected {LAT}"
