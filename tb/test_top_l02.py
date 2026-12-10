"""cocotb test of rtl/l02/top_logic_l02.v: images through SPI with the L02 logic gate network core.

Same procedure as tb/test_top.py (spec v5/v7 section 6), with the L02 golden instead of the
CNN golden. clk_sys = 100 MHz from the testbench (the MMCM of clk_rst is not simulated).
For each image:
  1. send the 3,072 bytes of img_XXX.hex at SCLK = clk_sys/4, bytes back to back;
  2. wait for done = 1 (done must be 0 while computing);
  3. read the 6-byte result frame at SCLK = clk_sys/8;
  4. check: byte 0 = 0x5A, label = L02 golden label (python/l02_golden.py on rtl/mem/l02/lgn.json),
     done back to 0, LEDs = label, reported cycles = cycles seen by the monitor
     (write of image byte 0 -> lgn_core out_valid), and the compute part (first pixel accepted
     by lgn_core -> out_valid) is the same for every image.
Environment: NIMG (default 10), IMAGES (comma-separated image numbers), L02_JSON (network of the
golden; rtl/mem/l02p/lgnp.json for the BRAM-programmed core).
"""

import json
import os
import sys
from pathlib import Path

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from stream_util import VEC, read_hex
from test_spi import Ext, bb_frame

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import l02_golden  # noqa: E402

IMAGES = list(range(8)) + [20, 21]
CUSTOM = bool(os.environ.get("IMAGES"))
if CUSTOM:
    IMAGES = [int(v) for v in os.environ["IMAGES"].split(",")]
NIMG = len(IMAGES) if CUSTOM else int(os.environ.get("NIMG", "10"))
SPI_CYCLES = 3072 * 8 * 4                 # 98,304: image at SCLK = clk_sys/4
LED = {0: (1, 0, 0), 1: (0, 1, 0), 2: (0, 0, 1), 3: (1, 1, 1)}


def golden_label(img_bytes):
    """img_XXX.hex holds bytes in (row, column, channel) order."""
    x = np.array(img_bytes, dtype=np.uint8).reshape(32, 32, 3).transpose(2, 0, 1)[None]
    net = json.load(open(os.environ.get("L02_JSON", ROOT / "rtl" / "mem" / "l02" / "lgn.json")))
    return int(l02_golden.infer(x, net)[0][0])


class Monitor:
    def __init__(self, dut):
        self.dut = dut
        self.cycle = 0
        self.ev = {"byte0": [], "img_ok": [], "accept0": [], "out_valid": []}
        self._wait_accept = False
        cocotb.start_soon(self._run())

    async def _run(self):
        d, s, c = self.dut, self.dut.u_spi, self.dut.u_core
        while True:
            await RisingEdge(d.clk_sys)
            self.cycle += 1
            if int(s.wr_en.value) and int(s.wr_addr.value) == 0:
                self.ev["byte0"].append(self.cycle)
            if int(s.img_ok.value):
                self.ev["img_ok"].append(self.cycle)
                self._wait_accept = True
            if self._wait_accept and int(c.in_valid.value) and int(c.in_ready.value):
                self.ev["accept0"].append(self.cycle)
                self._wait_accept = False
            if int(c.out_valid.value):
                self.ev["out_valid"].append(self.cycle)


@cocotb.test()
async def test_images(dut):
    dut.spi_cs_n.value = 1
    dut.spi_sclk.value = 0
    dut.spi_mosi.value = 1
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    dut.rst.value = 1
    for _ in range(20):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    mon = Monitor(dut)
    reader = Ext(dut, 80000)
    for _ in range(4):
        await RisingEdge(dut.clk_sys)
    assert (int(dut.led_r.value), int(dut.led_g.value), int(dut.led_b.value)) == (0, 0, 0)
    computes = set()
    for i in IMAGES[:NIMG]:
        img = read_hex(f"img_{i:03d}.hex")
        label = golden_label(img)
        true = int((VEC / f"label_{i:03d}.txt").read_text().split()[0])
        miso = await bb_frame(dut, img, 40000)
        assert all(v == 0 for v in miso), f"image {i}: MISO not 0 during the image frame"
        assert int(dut.done.value) == 0, f"image {i}: done = 1 right after the image frame"
        for _ in range(3 * SPI_CYCLES):
            if int(dut.done.value):
                break
            await RisingEdge(dut.clk_sys)
        assert int(dut.done.value) == 1, f"image {i}: done did not rise"
        got = await reader.frame([0] * 6)
        for _ in range(8):
            await RisingEdge(dut.clk_sys)
        assert len(got) == 6 and got[0] == 0x5A, f"image {i}: result frame {got}"
        cyc = (got[2] << 24) | (got[3] << 16) | (got[4] << 8) | got[5]
        e = {k: v[-1] for k, v in mon.ev.items()}
        a, b, c = e["img_ok"] - e["byte0"], e["accept0"] - e["img_ok"], e["out_valid"] - e["accept0"]
        dut._log.info("image %d: frame %s; label %d (L02 golden %d, true %d); cycles %d = A %d + B %d + C %d",
                      i, " ".join(f"{v:02X}" for v in got), got[1], label, true, cyc, a, b, c)
        assert got[1] == label, f"image {i}: label {got[1]}, L02 golden {label}"
        assert cyc == e["out_valid"] - e["byte0"], f"image {i}: reported cycles {cyc} != observed"
        assert int(dut.done.value) == 0, f"image {i}: done still 1 after the result frame"
        leds = (int(dut.led_r.value), int(dut.led_g.value), int(dut.led_b.value))
        assert leds == LED[label], f"image {i}: LEDs {leds}, expected {LED[label]}"
        computes.add(c)
    assert len(computes) == 1, f"compute cycles differ between images: {sorted(computes)}"
    dut._log.info("%d images through SPI: label = L02 golden, cycles = observed, compute %d cycles",
                  NIMG, computes.pop())
