"""cocotb test of rtl/spi_frame.v (with spi_slave, sync2ff) against spec section 6 (v5).

clk_sys = 100 MHz. SPI mode 0, MSB first. Two masters drive the pins:
  - cocotbext-spi SpiMaster (CS low for the whole frame, SCLK pauses between bytes);
  - a bit-level master written here from spec section 6 (bytes back to back without pauses,
    any start phase, frames cut inside a byte, extra bits); it also samples MISO on every
    rising SCLK edge.
Expected values come from the spec only:
  - image frame of exactly 3,072 complete bytes -> 3,072 buffer writes, address i = byte i,
    and one img_ok; every other frame length is dropped (no img_ok); after a dropped frame the
    next good frame is received completely;
  - result frame (done = 1) -> MISO bytes [0x5A, label, cycles[31:24], [23:16], [15:8], [7:0]]
    then 0x00; >= 6 bytes ends the read (done = 0), fewer keeps done = 1;
  - frames while computing are ignored; while done = 1 every frame is a result frame;
  - MISO = 0 outside result frames (checked on every clk_sys cycle with CE0 high, and on every
    bit of image or ignored frames). After CE0 rises MISO may keep its last value for up to
    MISO_IDLE_LAT = 3 clk_sys cycles: CE0 is seen through the 2-FF synchronizer.
Environment: RATES (comma list of SCLK periods in ps for test_rates, default 40000,53000,80000).
"""

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
from cocotbext.spi import SpiBus, SpiConfig, SpiMaster

NBYTES = 3072
CLK_PS = 10000
P4, P53, P8 = 40000, 53000, 80000          # clk_sys/4, clk_sys/5.3 (not a multiple), clk_sys/8
MISO_IDLE_LAT = 3                          # cycles: synchronizer (2) + edge register (1)
RATES = [int(v) for v in os.environ.get("RATES", f"{P4},{P53},{P8}").split(",")]


def result_bytes(label, cycles):
    return [0x5A, label, (cycles >> 24) & 0xFF, (cycles >> 16) & 0xFF, (cycles >> 8) & 0xFF, cycles & 0xFF]


class Monitor:
    """Records buffer writes, img_ok pulses and MISO != 0 while CE0 is high (after MISO_IDLE_LAT)."""

    def __init__(self, dut):
        self.dut = dut
        self.writes = []
        self.img_ok = 0
        self.miso_idle_bad = 0
        self.cs_high_cycles = 0
        cocotb.start_soon(self._run())

    async def _run(self):
        d = self.dut
        while True:
            await RisingEdge(d.clk_sys)
            if int(d.wr_en.value):
                self.writes.append((int(d.wr_addr.value), int(d.wr_data.value)))
            if int(d.img_ok.value):
                self.img_ok += 1
            self.cs_high_cycles = self.cs_high_cycles + 1 if int(d.spi_cs_n.value) else 0
            if self.cs_high_cycles > MISO_IDLE_LAT and int(d.spi_miso.value) != 0:
                self.miso_idle_bad += 1


async def bb_frame(dut, data, period_ps, extra_bits=0, cut_after_bits=None, lead_ps=None, gap_ps=None):
    """Bit-level SPI mode 0 frame: CE0 low, bits back to back, CE0 high. Returns MISO bytes."""
    lo = period_ps // 2
    hi = period_ps - lo
    bits = [(b >> (7 - k)) & 1 for b in data for k in range(8)] + [0] * extra_bits
    if cut_after_bits is not None:
        bits = bits[:cut_after_bits]
    dut.spi_mosi.value = bits[0] if bits else 1
    dut.spi_cs_n.value = 0
    await Timer(lead_ps if lead_ps is not None else period_ps, unit="ps")
    miso = []
    for b in bits:
        dut.spi_mosi.value = b                   # mode 0: MOSI changes while SCLK is low
        await Timer(lo, unit="ps")
        dut.spi_sclk.value = 1
        miso.append(int(dut.spi_miso.value))     # master samples MISO on the rising edge
        await Timer(hi, unit="ps")
        dut.spi_sclk.value = 0
    await Timer(period_ps, unit="ps")
    dut.spi_cs_n.value = 1
    dut.spi_mosi.value = 1
    await Timer(gap_ps if gap_ps is not None else 2 * period_ps, unit="ps")
    return [int("".join(map(str, miso[i:i + 8])), 2) for i in range(0, len(miso) - 7, 8)]


class Ext:
    """cocotbext-spi master at one SCLK period."""

    def __init__(self, dut, period_ps):
        self.period_ps = period_ps
        bus = SpiBus.from_prefix(dut, "spi", cs_name="cs_n")
        cfg = SpiConfig(word_width=8, sclk_freq=1e12 / period_ps, cpol=False, cpha=False,
                        msb_first=True, cs_active_low=True, frame_spacing_ns=0)
        self.m = SpiMaster(bus, cfg)

    async def frame(self, data):
        await self.m.write(list(data), burst=True)
        await Timer(2 * self.period_ps, unit="ps")
        return list(self.m.read_nowait())


async def settle(dut, n=8):
    for _ in range(n):
        await RisingEdge(dut.clk_sys)


async def start(dut):
    dut.spi_cs_n.value = 1
    dut.spi_sclk.value = 0
    dut.spi_mosi.value = 1
    dut.res_valid.value = 0
    dut.res_label.value = 0
    dut.res_cycles.value = 0
    cocotb.start_soon(Clock(dut.clk_sys, CLK_PS, unit="ps").start())
    dut.rst.value = 1
    await settle(dut, 20)
    dut.rst.value = 0
    await settle(dut, 4)
    return Monitor(dut)


async def give_result(dut, label, cycles):
    await RisingEdge(dut.clk_sys)
    dut.res_label.value = label
    dut.res_cycles.value = cycles
    dut.res_valid.value = 1
    await RisingEdge(dut.clk_sys)
    dut.res_valid.value = 0
    await settle(dut, 2)


async def send(dut, mon, send_fn, data, expect_ok, tag):
    """Send one frame, check buffer writes, img_ok and MISO = 0 for an image frame."""
    w0, ok0 = len(mon.writes), mon.img_ok
    miso = await send_fn(data)
    await settle(dut)
    writes, oks = mon.writes[w0:], mon.img_ok - ok0
    assert all(v == 0 for v in miso), f"{tag}: MISO not 0 during an image frame"
    if expect_ok:
        exp = list(enumerate(data))
        assert writes == exp, (f"{tag}: {len(writes)} writes, first difference at "
                               f"{next((i for i, (a, b) in enumerate(zip(writes, exp)) if a != b), min(len(writes), len(exp)))}")
        assert oks == 1, f"{tag}: img_ok {oks} times, expected 1"
        assert int(dut.done.value) == 0, f"{tag}: done = 1 while computing"
    else:
        assert oks == 0, f"{tag}: dropped frame gave img_ok"
    return writes


async def read_result(dut, read_fn, label, cycles, n=6, expect_done_after=0, tag=""):
    assert int(dut.done.value) == 1, f"{tag}: done = 0 before the result frame"
    got = await read_fn([0x00] * n)
    await settle(dut)
    exp = (result_bytes(label, cycles) + [0] * max(0, n - 6))[:len(got)]
    assert got == exp, f"{tag}: MISO bytes {[hex(v) for v in got]}, expected {[hex(v) for v in exp]}"
    assert int(dut.done.value) == expect_done_after, f"{tag}: done = {int(dut.done.value)} after the read"
    return got


def bb(dut, period_ps, **kw):
    return lambda data: bb_frame(dut, data, period_ps, **kw)


@cocotb.test()
async def test_rates(dut):
    """Image and result frames at SCLK = clk_sys/4, a non-multiple period (53 ns) and clk_sys/8."""
    mon = await start(dut)
    rng = random.Random(1)
    cases = []
    for p in RATES:
        cases.append((f"cocotbext-spi, SCLK period {p / 1000:g} ns", Ext(dut, p).frame))
    cases.append(("bit-level back to back, clk_sys/4, start phase +3.3 ns",
                  bb(dut, P4, lead_ps=P4 + 3300)))
    cases.append(("bit-level back to back, 53 ns, start phase +7.1 ns", bb(dut, P53, lead_ps=P53 + 7100)))
    for k, (tag, fn) in enumerate(cases):
        data = [rng.randrange(256) for _ in range(NBYTES)]
        await send(dut, mon, fn, data, True, tag)
        label, cycles = k % 4, rng.randrange(1 << 32)
        await give_result(dut, label, cycles)
        await read_result(dut, fn, label, cycles, tag=tag)
        dut._log.info("%s: 3,072 bytes written correctly, result frame %s", tag,
                      " ".join(f"{v:02X}" for v in result_bytes(label, cycles)))
    assert mon.miso_idle_bad == 0, f"MISO = 1 with CE0 high on {mon.miso_idle_bad} cycles"


@cocotb.test()
async def test_error_frames(dut):
    """Dropped frames (CE0 high mid-frame, short, long, extra bits); the next frame is received fully."""
    mon = await start(dut)
    rng = random.Random(2)
    send4 = bb(dut, P4)
    errors = [
        ("CE0 high mid-frame inside a byte (1,500 bytes + 3 bits)", NBYTES, {"cut_after_bits": 1500 * 8 + 3}),
        ("short frame, 3,071 bytes", NBYTES - 1, {}),
        ("empty frame, 0 bytes", 0, {}),
        ("long frame, 3,073 bytes", NBYTES + 1, {}),
        ("long frame, 4,000 bytes", 4000, {}),
        ("3,072 bytes + 3 extra bits", NBYTES, {"extra_bits": 3}),
    ]
    for k, (tag, n, kw) in enumerate(errors):
        bad = [rng.randrange(256) for _ in range(n)]
        await send(dut, mon, bb(dut, P4, **kw), bad, False, tag)
        assert int(dut.done.value) == 0, f"{tag}: done = 1 after a dropped frame"
        good = [rng.randrange(256) for _ in range(NBYTES)]
        buf = [None] * NBYTES
        for a, v in mon.writes:
            buf[a] = v
        writes = await send(dut, mon, send4, good, True, tag + ", next frame")
        for a, v in writes:
            buf[a] = v
        assert buf == good, f"{tag}: image buffer differs from the good frame"
        label, cycles = k % 4, rng.randrange(1 << 32)
        await give_result(dut, label, cycles)
        await read_result(dut, send4, label, cycles, tag=tag)
        dut._log.info("%s: dropped (no img_ok); next frame 3,072/3,072 bytes correct", tag)
    assert mon.miso_idle_bad == 0, f"MISO = 1 with CE0 high on {mon.miso_idle_bad} cycles"


@cocotb.test()
async def test_result_frames(dut):
    """Byte order of cycles, short/long result frames, frames while computing and while done = 1."""
    mon = await start(dut)
    rng = random.Random(3)
    send4 = bb(dut, P4)
    ext8 = Ext(dut, P8).frame
    readers = [("bit-level clk_sys/4, phase +3.3 ns", bb(dut, P4, lead_ps=P4 + 3300)),
               ("bit-level 53 ns", bb(dut, P53)),
               ("cocotbext-spi clk_sys/8", ext8),
               ("bit-level clk_sys/8", bb(dut, P8))]

    async def image():
        await send(dut, mon, send4, [rng.randrange(256) for _ in range(NBYTES)], True, "image")

    # 1. byte order of cycles: four different bytes, all-zero, all-one
    for (label, cycles), (rtag, rfn) in zip([(0, 0x12345678), (1, 0xA5C30F01), (2, 0x00000000), (3, 0xFFFFFFFF)],
                                            readers):
        await image()
        await give_result(dut, label, cycles)
        got = await read_result(dut, rfn, label, cycles, tag=f"cycles 0x{cycles:08X}, {rtag}")
        dut._log.info("result frame, %s: %s", rtag, " ".join(f"{v:02X}" for v in got))

    # 2. short result frames keep done = 1, the next read starts again from 0x5A
    await image()
    await give_result(dut, 2, 0x0BADF00D)
    await read_result(dut, send4, 2, 0x0BADF00D, n=3, expect_done_after=1, tag="3-byte read")
    got = await bb_frame(dut, [0] * 6, P4, cut_after_bits=5 * 8 + 5)
    await settle(dut)
    assert got == result_bytes(2, 0x0BADF00D)[:5], f"5 bytes + 5 bits read: {got}"
    assert int(dut.done.value) == 1, "done = 0 after a read cut inside byte 6"
    await read_result(dut, ext8, 2, 0x0BADF00D, tag="full read after two cut reads")
    dut._log.info("cut result frames (3 bytes, 5 bytes + 5 bits): done stays 1, next read from 0x5A")

    # 3. long result frame: bytes after the sixth are 0x00
    await image()
    await give_result(dut, 1, 0x00C0FFEE)
    await read_result(dut, send4, 1, 0x00C0FFEE, n=8, tag="8-byte read")
    dut._log.info("8-byte result frame: bytes 7 and 8 are 0x00, done = 0")

    # 4. frames while computing are ignored, also when the result arrives inside the frame
    await image()
    w0 = len(mon.writes)
    await send(dut, mon, send4, [rng.randrange(256) for _ in range(NBYTES)], False, "image frame while computing")
    assert len(mon.writes) == w0 and int(dut.done.value) == 0, "frame while computing was not ignored"
    task = cocotb.start_soon(bb_frame(dut, [0] * 100, P4))
    await Timer(50 * 8 * P4, unit="ps")
    await give_result(dut, 3, 0x89ABCDEF)
    miso = await task
    await settle(dut)
    assert all(v == 0 for v in miso), "MISO not 0 in a frame that started while computing"
    assert int(dut.done.value) == 1, "result lost, or cleared by a frame that started while computing"
    await read_result(dut, bb(dut, P53), 3, 0x89ABCDEF, tag="read after ignored frames")
    dut._log.info("frames while computing ignored (incl. result arriving mid-frame)")

    # 5. an image-length frame while done = 1 is a result frame: no write, result on MISO
    await image()
    await give_result(dut, 0, 0x01020304)
    w0, ok0 = len(mon.writes), mon.img_ok
    got = await bb_frame(dut, [rng.randrange(256) for _ in range(NBYTES)], P4)
    await settle(dut)
    assert len(mon.writes) == w0 and mon.img_ok == ok0, "image written while done = 1"
    assert got == result_bytes(0, 0x01020304) + [0] * (NBYTES - 6), "3,072-byte frame with done = 1"
    assert int(dut.done.value) == 0, "done = 1 after a 3,072-byte result frame"
    await image()
    dut._log.info("3,072-byte frame with done = 1 read as a result frame; next image accepted")
    assert mon.miso_idle_bad == 0, f"MISO = 1 with CE0 high on {mon.miso_idle_bad} cycles"
