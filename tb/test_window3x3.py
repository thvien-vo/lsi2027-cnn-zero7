import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly, NextTimeStep

W = int(os.environ.get("W", "5"))
H = int(os.environ.get("H", "5"))
DW = int(os.environ.get("DW", "8"))


def ref_windows(img):
    """Spec: valid windows in row order; window[ky][kx] = pixel (r+ky, c+kx). img[row][col]."""
    out = []
    for r in range(H - 2):
        for c in range(W - 2):
            out.append([img[r + ky][c + kx] for ky in range(3) for kx in range(3)])
    return out


def unpack(v):
    mask = (1 << DW) - 1
    return [(v >> (k * DW)) & mask for k in range(9)]


async def reset(dut):
    dut.rst.value = 1
    dut.in_en.value = 0
    dut.in_data.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    await RisingEdge(dut.clk_sys)


async def run_frames(dut, frames, gap_prob):
    """Drive pixels (with random idle cycles) and collect the windows seen on out_valid."""
    got = []
    state = {"done": False}

    async def monitor():
        while not state["done"]:
            await RisingEdge(dut.clk_sys)
            await ReadOnly()
            if int(dut.out_valid.value):
                got.append(unpack(int(dut.out_data.value)))
            await NextTimeStep()

    mon = cocotb.start_soon(monitor())
    for img in frames:
        for r in range(H):
            for c in range(W):
                while random.random() < gap_prob:
                    dut.in_en.value = 0
                    await RisingEdge(dut.clk_sys)
                dut.in_en.value = 1
                dut.in_data.value = img[r][c]
                await RisingEdge(dut.clk_sys)
    dut.in_en.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk_sys)
    state["done"] = True
    await RisingEdge(dut.clk_sys)
    return got


@cocotb.test()
async def test_counter_image(dut):
    """Image of counters 0..W*H-1: exactly (W-2)*(H-2) windows, in row order."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    img = [[r * W + c for c in range(W)] for r in range(H)]
    got = await run_frames(dut, [img], 0.0)
    exp = ref_windows(img)
    for i, w in enumerate(got):
        dut._log.info("window %d: %s", i, [w[0:3], w[3:6], w[6:9]])
    assert len(got) == len(exp), f"{len(got)} windows, expected {len(exp)}"
    assert got == exp


@cocotb.test()
async def test_random_frames_with_gaps(dut):
    """Several back-to-back random frames, random idle cycles: all windows match, frame after frame."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(1)
    frames = [[[random.getrandbits(DW) for _ in range(W)] for _ in range(H)] for _ in range(3)]
    got = await run_frames(dut, frames, 0.3)
    exp = [w for f in frames for w in ref_windows(f)]
    assert len(got) == len(exp), f"{len(got)} windows, expected {len(exp)}"
    bad = [i for i in range(len(exp)) if got[i] != exp[i]]
    assert not bad, f"first mismatch at window {bad[0]}: got {got[bad[0]]} exp {exp[bad[0]]}"
