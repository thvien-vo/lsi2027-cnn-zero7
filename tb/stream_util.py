"""Shared cocotb helpers for valid/ready stream blocks (M04 tests)."""

import random
from pathlib import Path

from cocotb.triggers import RisingEdge, ReadOnly

VEC = Path(__file__).resolve().parent / "vectors"


def read_hex(name):
    return [int(t, 16) for t in (VEC / name).read_text().split()]


def pixels(vals, c):
    """hex file order (row, column, channel) -> one int per pixel, channel j at bits j*8."""
    out = []
    for i in range(0, len(vals), c):
        v = 0
        for j in range(c):
            v |= vals[i + j] << (8 * j)
        out.append(v)
    return out


async def reset(dut):
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    await RisingEdge(dut.clk_sys)


async def run(dut, frames, n_out, sample, gap_prob=0.0, stall_prob=0.0, timeout=5_000_000):
    """Drive the pixel lists in `frames` back to back and collect n_out outputs.
    sample(dut) reads one output transfer. Inputs change right after an edge; ready/valid
    are read in the read-only phase of the same cycle; the transfer happens at the next edge.
    Returns (outputs, cycle of each output, cycle of the first input of each frame)."""
    got, stamps, starts = [], [], []
    state = {"cycle": 0, "done": False}

    async def monitor():
        while not state["done"]:
            dut.out_ready.value = 0 if random.random() < stall_prob else 1
            await ReadOnly()
            if int(dut.out_valid.value) and int(dut.out_ready.value):
                got.append(sample(dut))
                stamps.append(state["cycle"])
            await RisingEdge(dut.clk_sys)
            state["cycle"] += 1

    import cocotb
    cocotb.start_soon(monitor())
    for x in frames:
        first = True
        for pix in x:
            while random.random() < gap_prob:
                dut.in_valid.value = 0
                await RisingEdge(dut.clk_sys)
            dut.in_valid.value = 1
            dut.in_data.value = pix
            if first:
                starts.append(state["cycle"])
                first = False
            while True:
                await ReadOnly()
                acc = int(dut.in_ready.value)
                await RisingEdge(dut.clk_sys)
                if acc:
                    break
        dut.in_valid.value = 0
    for _ in range(timeout):
        if len(got) >= n_out:
            break
        await RisingEdge(dut.clk_sys)
    state["done"] = True
    await RisingEdge(dut.clk_sys)
    return got, stamps, starts
