"""cocotb test of rtl/img_buffer.v.

Write 3,072 bytes in order (as spi_frame does: wr_addr 0..3071, with random gaps), then pulse
start and read 1,024 pixels. Expected pixel k = bytes 3k, 3k+1, 3k+2 at bits [7:0], [15:8],
[23:16] (tb/stream_util.pixels with 3 channels, the cnn_core input format).
  - full rate: out_ready = 1, the 1,024 pixels come on 1,024 consecutive cycles;
  - random out_ready = 0: data correct, valid/data stable until each transfer (spec v6);
  - a restart at wr_addr 0 in the middle of an image (dropped frame) does not shift the next one.
"""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from stream_util import pixels


async def setup(dut):
    dut.wr_en.value = 0
    dut.wr_addr.value = 0
    dut.wr_data.value = 0
    dut.start.value = 0
    dut.out_ready.value = 1
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    dut.rst.value = 1
    for _ in range(5):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0


async def write(dut, data, rng, gap=0.3):
    for a, v in enumerate(data):
        while rng.random() < gap:
            dut.wr_en.value = 0
            await RisingEdge(dut.clk_sys)
        dut.wr_en.value = 1
        dut.wr_addr.value = a
        dut.wr_data.value = v
        await RisingEdge(dut.clk_sys)
    dut.wr_en.value = 0
    await RisingEdge(dut.clk_sys)


async def read(dut, rng, stall=0.0):
    dut.start.value = 1
    await RisingEdge(dut.clk_sys)
    dut.start.value = 0
    got, cyc, held, t = [], [], None, 0
    while len(got) < 1024 and t < 20_000:
        dut.out_ready.value = 0 if rng.random() < stall else 1
        await ReadOnly()
        v, r = int(dut.out_valid.value), int(dut.out_ready.value)
        if held is not None:
            assert v == 1 and int(dut.out_data.value) == held, f"valid/data not held at cycle {t}"
        held = None
        if v and r:
            got.append(int(dut.out_data.value))
            cyc.append(t)
        elif v:
            held = int(dut.out_data.value)
        await RisingEdge(dut.clk_sys)
        t += 1
    dut.out_ready.value = 1
    return got, cyc


@cocotb.test()
async def test_full_rate(dut):
    await setup(dut)
    rng = random.Random(1)
    data = [rng.randrange(256) for _ in range(3072)]
    await write(dut, data, rng)
    got, cyc = await read(dut, rng)
    assert got == pixels(data, 3), "pixel mismatch"
    assert cyc[-1] - cyc[0] == 1023, f"1,024 pixels took {cyc[-1] - cyc[0] + 1} cycles, expected 1,024"
    dut._log.info("1,024 pixels correct on consecutive cycles; first pixel %d cycles after start", cyc[0])


@cocotb.test()
async def test_stalls_and_restart(dut):
    await setup(dut)
    rng = random.Random(2)
    await write(dut, [rng.randrange(256) for _ in range(1500)], rng)       # dropped frame
    data = [rng.randrange(256) for _ in range(3072)]
    await write(dut, data, rng)
    got, _ = await read(dut, rng, stall=0.5)
    assert got == pixels(data, 3), "pixel mismatch with stalls / after restart"
    dut._log.info("restart at byte 0 after a 1,500-byte frame; 1,024 pixels correct with random out_ready")
