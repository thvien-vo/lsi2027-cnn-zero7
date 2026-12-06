"""cocotb test of rtl/top_logic.v: 10 images through SPI, following spec v5/v7 section 6.

clk_sys = 100 MHz from the testbench (the MMCM of clk_rst is not simulated). For each image:
  1. send the 3,072 bytes of img_XXX.hex at SCLK = clk_sys/4, bytes back to back (bit-level
     master of tb/test_spi.py);
  2. wait for done = 1 (done must be 0 while computing);
  3. read the 6-byte result frame at SCLK = clk_sys/8 (cocotbext-spi);
  4. check: byte 0 = 0x5A, label = label_XXX.txt, done back to 0, LEDs = label (spec section 7:
     cat red, dog green, deer blue, horse all three), and cycles:
       - cycles = t(cnn_core out_valid) - t(write of image byte 0), both seen by the monitor
         (spec v7 definition);
       - |cycles - (98,304 + 123,702)| <= 64, with the breakdown A = byte-0 write -> img_ok,
         B = img_ok -> first pixel accepted by conv1, C = first accept -> out_valid; C must equal
         the 123,702 compute cycles measured in M04 step 4.
Images: img_000..img_007, img_020, img_021 (all 4 labels). Environment: NIMG (first NIMG of
that list, default 10); IMAGES (comma-separated image numbers that replace the list, all of
them are run, e.g. IMAGES=3,5,10).
"""

import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

from stream_util import VEC, read_hex
from test_spi import Ext, bb_frame

# images 0..19 have no label 1: 20 and 21 are added so that all 4 labels (and LED patterns) occur
IMAGES = list(range(8)) + [20, 21]
CUSTOM = bool(os.environ.get("IMAGES"))
if CUSTOM:
    IMAGES = [int(v) for v in os.environ["IMAGES"].split(",")]
NIMG = len(IMAGES) if CUSTOM else int(os.environ.get("NIMG", "10"))
SPI_CYCLES = 3072 * 8 * 4                 # 98,304: image at SCLK = clk_sys/4
COMPUTE = 123_702                         # M04 step 4, reports/sim_cnn_core.log
TOL = 64
LED = {0: (1, 0, 0), 1: (0, 1, 0), 2: (0, 0, 1), 3: (1, 1, 1)}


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
            if self._wait_accept and (int(c.jv_dn.value) & int(c.jr_dn.value) & 1):
                self.ev["accept0"].append(self.cycle)
                self._wait_accept = False
            if int(c.out_valid.value):
                self.ev["out_valid"].append(self.cycle)


@cocotb.test()
async def test_ten_images(dut):
    dut.spi_cs_n.value = 1
    dut.spi_sclk.value = 0
    dut.spi_mosi.value = 1
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    dut.rst.value = 1
    for _ in range(20):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    mon = Monitor(dut)
    reader = Ext(dut, 80000)                 # result frames at clk_sys/8 (spec v5 recommendation)
    for _ in range(4):
        await RisingEdge(dut.clk_sys)
    assert (int(dut.led_r.value), int(dut.led_g.value), int(dut.led_b.value)) == (0, 0, 0), "LEDs on after reset"
    ok = 0
    labels_seen = set()
    for i in IMAGES[:NIMG]:
        img = read_hex(f"img_{i:03d}.hex")
        label = int((VEC / f"label_{i:03d}.txt").read_text().split()[0])
        miso = await bb_frame(dut, img, 40000)
        assert all(v == 0 for v in miso), f"image {i}: MISO not 0 during the image frame"
        assert int(dut.done.value) == 0, f"image {i}: done = 1 right after the image frame"
        for _ in range(3 * (SPI_CYCLES + COMPUTE)):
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
        seen = e["out_valid"] - e["byte0"]
        delta = cyc - (SPI_CYCLES + COMPUTE)
        dut._log.info("image %d: frame %s; label %d (golden %d); cycles %d = A %d + B %d + C %d; "
                      "98,304 + 123,702 = 222,006, delta %+d (A - 98,304 = %+d, B = %d, C - 123,702 = %+d)",
                      i, " ".join(f"{v:02X}" for v in got), got[1], label, cyc, a, b, c, delta,
                      a - SPI_CYCLES, b, c - COMPUTE)
        assert got[1] == label, f"image {i}: label {got[1]}, golden {label}"
        assert cyc == seen, f"image {i}: reported cycles {cyc} != observed {seen}"
        assert c == COMPUTE, f"image {i}: compute part {c} != {COMPUTE} measured in M04 step 4"
        assert abs(delta) <= TOL, f"image {i}: cycles {cyc} differs from 222,006 by {delta} (> {TOL})"
        assert int(dut.done.value) == 0, f"image {i}: done still 1 after the result frame"
        leds = (int(dut.led_r.value), int(dut.led_g.value), int(dut.led_b.value))
        assert leds == LED[label], f"image {i}: LEDs {leds}, expected {LED[label]} for label {label}"
        ok += 1
        labels_seen.add(label)
    dut._log.info("%d/%d images: 0x5A, label = golden, cycles = observed and within %d of 222,006, "
                  "done and LEDs correct; labels covered %s", ok, NIMG, TOL, sorted(labels_seen))
    if not CUSTOM and NIMG >= len(IMAGES):
        assert labels_seen == {0, 1, 2, 3}, f"labels covered {sorted(labels_seen)}, need all 4"
