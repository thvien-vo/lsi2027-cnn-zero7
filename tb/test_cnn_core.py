"""cocotb test of rtl/cnn_core.v (streaming chain conv1 .. fc_argmax, spec sections 2-4).

Junctions J0..J10 as in rtl/cnn_core.v. Every transfer at the 7 compare points is checked
against the golden vectors in tb/vectors (nothing is derived from the RTL):
  J1 conv1 bytes (HWC) = conv1_XXX.hex      J3 pool1 pixels = pool1_XXX.hex
  J4 conv2 bytes       = conv2_XXX.hex      J6 pool2 pixels = pool2_XXX.hex
  J7 conv3 bytes       = conv3_XXX.hex      J9 pool3 pixels = pool3_XXX.hex
  J10 label + 4 int32 logits = label_XXX.txt, fc_XXX.hex
Checks on every cycle (class Monitor):
  - protocol (spec v6, section 4) at J0..J10, on the producer and the consumer side: if valid
    was high without a transfer, valid must still be high and data unchanged;
  - watchdog: no transfer at any junction for WATCHDOG cycles -> table of valid/ready/stall of
    every junction and FAIL.
MODE=nostall (cnn_core STALL_TEST = 0): NA images one at a time, full rate; compute cycles =
  cycle of the first fc out_valid - cycle of the first conv1 accept; must be the same for every
  image, within +/-2% of the prediction written by scripts/pipe_model.py to
  reports/M04_pipe_prediction.log before the simulation, and <= 200,000.
MODE=stall (STALL_TEST = 1): NB images back to back with random dbg_stall on J1..J9, input gaps
  and out_ready = 0; data must stay bit-exact; every gate must have blocked at least once.
  test_watchdog holds dbg_stall[5] (J6) at 1: the watchdog must fire and name J6.
"""

import os
import random
import re
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from stream_util import VEC, pixels, read_hex

ROOT = Path(__file__).resolve().parent.parent
MODE = os.environ.get("MODE", "nostall")
NA = int(os.environ.get("NA", "50"))
NB = int(os.environ.get("NB", "10"))
WATCHDOG = 20_000
LIMIT = 200_000
NJ = 11
NAMES = ["J0 image->conv1", "J1 conv1->gather16", "J2 gather16->pool1", "J3 pool1->conv2",
         "J4 conv2->gather32", "J5 gather32->pool2", "J6 pool2->conv3", "J7 conv3->gather64",
         "J8 gather64->pool3", "J9 pool3->fc", "J10 fc->out"]
DATA = {0: "in_data", 1: "j1_data", 2: "j2_data", 3: "j3_data", 4: "j4_data", 5: "j5_data",
        6: "j6_data", 7: "j7_data", 8: "j8_data", 9: "j9_data"}
COMPARE = {1: "conv1", 3: "pool1", 4: "conv2", 6: "pool2", 7: "conv3", 9: "pool3", 10: "fc"}
TIMED = (0, 3, 6, 9, 10)


def s32(v):
    return v - (1 << 32) if v >= 1 << 31 else v


def bit(v, k):
    return (v >> k) & 1


def expected(i):
    """Golden stream of image i at each compare point."""
    e = {1: read_hex(f"conv1_{i:03d}.hex"), 3: pixels(read_hex(f"pool1_{i:03d}.hex"), 16),
         4: read_hex(f"conv2_{i:03d}.hex"), 6: pixels(read_hex(f"pool2_{i:03d}.hex"), 32),
         7: read_hex(f"conv3_{i:03d}.hex"), 9: pixels(read_hex(f"pool3_{i:03d}.hex"), 64)}
    label = int((VEC / f"label_{i:03d}.txt").read_text().split()[0])
    e[10] = [(label, [s32(v) for v in read_hex(f"fc_{i:03d}.hex")])]
    return e


def image(i):
    return pixels(read_hex(f"img_{i:03d}.hex"), 3)


def prediction():
    """Last PREDICTION line of reports/M04_pipe_prediction.log (written before the RTL run)."""
    text = (ROOT / "reports" / "M04_pipe_prediction.log").read_text(encoding="utf-8")
    m = re.findall(r"PREDICTION compute cycles .*? = ([\d,]+);", text)
    assert m, "no prediction in reports/M04_pipe_prediction.log: run scripts/pipe_model.py --log first"
    return int(m[-1].replace(",", ""))


class Monitor:
    def __init__(self, dut):
        self.dut = dut
        self.cycle = 0
        self.idle = 0
        self.error = None
        self.got = {k: [] for k in COMPARE}
        self.times = {k: [] for k in TIMED}
        self.blocked = [0] * NJ          # cycles with jv_up = 1 and jv_dn = 0 (gate holding)
        self.proto_checks = 0
        self._pend_up = 0                # producer side: valid & !ready in the last cycle
        self._pend_dn = 0                # consumer side: valid & !ready in the last cycle
        self._held = {}
        cocotb.start_soon(self._run())

    def data(self, k):
        d = self.dut
        if k == 10:
            v = int(d.out_logits.value)
            return (int(d.out_label.value), [s32((v >> (32 * o)) & 0xFFFFFFFF) for o in range(4)])
        return int(getattr(d, DATA[k]).value)

    def table(self):
        d = self.dut
        vu, ru, vd, rd = (int(getattr(d, n).value) for n in ("jv_up", "jr_up", "jv_dn", "jr_dn"))
        st = int(d.dbg_stall.value) << 1
        rows = [f"{'junction':22s} v_up r_up v_dn r_dn stall transfers"]
        for k in range(NJ):
            n = len(self.got[k]) if k in self.got else len(self.times[k]) if k in self.times else "-"
            rows.append(f"{NAMES[k]:22s} {bit(vu, k):4d} {bit(ru, k):4d} {bit(vd, k):4d} {bit(rd, k):4d} "
                        f"{bit(st, k):5d} {n}")
        rows.append(f"fc_argmax state_q = {int(d.u_fc.state_q.value)}")
        return "\n".join(rows)

    async def _run(self):
        d = self.dut
        while True:
            await ReadOnly()
            vu, ru, vd, rd = (int(getattr(d, n).value) for n in ("jv_up", "jr_up", "jv_dn", "jr_dn"))
            # protocol: valid held, data unchanged
            for k in range(NJ):
                for side, pend, v in (("producer", self._pend_up, vu), ("consumer", self._pend_dn, vd)):
                    if not bit(pend, k):
                        continue
                    self.proto_checks += 1
                    if self.error is not None:
                        continue
                    if not bit(v, k):
                        self.error = (f"protocol: {NAMES[k]} {side} valid dropped without a transfer "
                                      f"at cycle {self.cycle}")
                    elif self.data(k) != self._held[k]:
                        self.error = f"protocol: {NAMES[k]} data changed while waiting at cycle {self.cycle}"
            self._pend_up, self._pend_dn = vu & ~ru, vd & ~rd
            pend = self._pend_up | self._pend_dn
            self._held = {k: self.data(k) for k in range(NJ) if bit(pend, k)}
            xfer = vd & rd
            for k in range(1, 10):
                if bit(vu, k) and not bit(vd, k):
                    self.blocked[k] += 1
            for k in range(NJ):
                if bit(xfer, k):
                    if k in self.got:
                        self.got[k].append(self.data(k))
                    if k in self.times:
                        self.times[k].append(self.cycle)
            self.idle = 0 if xfer else self.idle + 1
            if self.idle > WATCHDOG and self.error is None:
                self.error = f"watchdog: no transfer for {WATCHDOG} cycles at cycle {self.cycle}\n" + self.table()
            await RisingEdge(d.clk_sys)
            self.cycle += 1


async def start(dut):
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.out_ready.value = 1
    dut.dbg_stall.value = 0
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    dut.rst.value = 1
    for _ in range(10):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    return Monitor(dut)


async def drive(dut, mon, pix, gap_prob, rng):
    """J0 driver: valid stays high with data unchanged until in_ready (spec v6)."""
    for p in pix:
        while rng.random() < gap_prob:
            dut.in_valid.value = 0
            await RisingEdge(dut.clk_sys)
        dut.in_valid.value = 1
        dut.in_data.value = p
        while True:
            await ReadOnly()
            acc = int(dut.in_ready.value)
            await RisingEdge(dut.clk_sys)
            if acc:
                break
        if mon.error:
            break
    dut.in_valid.value = 0


async def wait_outputs(dut, mon, n, max_cycles):
    for _ in range(max_cycles):
        if len(mon.got[10]) >= n or mon.error:
            break
        await RisingEdge(dut.clk_sys)
    assert mon.error is None, mon.error


async def wait_drain(dut, mon, idx, max_cycles=200_000):
    """The label can come out before the chain is empty: the last conv2 output row is dropped by
    pool2, so pool1 row 14 (conv1 rows 28-29) does not reach fc. Wait until every compare point
    has all the transfers of the images idx."""
    need = {k: 0 for k in COMPARE}
    for i in idx:
        for k, v in expected(i).items():
            need[k] += len(v)
    for _ in range(max_cycles):
        if mon.error or all(len(mon.got[k]) >= need[k] for k in COMPARE):
            break
        await RisingEdge(dut.clk_sys)
    assert mon.error is None, mon.error


def compare(mon, idx):
    """Compare every compare point with the golden streams of the images idx (in order)."""
    exp = {k: [] for k in COMPARE}
    for i in idx:
        for k, v in expected(i).items():
            exp[k] += v
    lines = []
    for k, name in COMPARE.items():
        got, e = mon.got[k], exp[k]
        bad = next((j for j, (a, b) in enumerate(zip(got, e)) if a != b), None)
        if bad is None and len(got) != len(e):
            bad = min(len(got), len(e))
        per = len(e) // len(idx)
        assert bad is None, (f"{NAMES[k]} ({name}): first mismatch at transfer {bad} = image "
                             f"{idx[bad // per]} item {bad % per}; {len(got)} transfers, expected {len(e)}")
        lines.append(f"{name} {len(got)}")
    return ", ".join(lines)


@cocotb.test(skip=MODE != "nostall")
async def test_nostall_cycles(dut):
    """NA images one at a time, full rate: 7 compare points bit-exact, compute cycles vs model."""
    mon = await start(dut)
    pred = prediction()
    rng = random.Random(0)
    cycles = []
    for i in range(NA):
        n0 = {k: len(v) for k, v in mon.times.items()}
        await drive(dut, mon, image(i), 0.0, rng)
        await wait_outputs(dut, mon, i + 1, 3 * pred)
        await wait_drain(dut, mon, list(range(i + 1)))      # next image starts from an empty chain
        t = {k: mon.times[k][n0[k]:] for k in TIMED}
        t0 = t[0][0]
        c = t[10][0] - t0                   # out_ready = 1: out_valid first high = transfer cycle
        cycles.append(c)
        if i == 0:
            dut._log.info("image 0 event cycles from the first conv1 accept: conv2 first accept %d, "
                          "conv3 first accept %d, fc first accept %d, fc last accept %d, fc out_valid %d",
                          t[3][0] - t0, t[6][0] - t0, t[9][0] - t0, t[9][-1] - t0, c)
    summary = compare(mon, list(range(NA)))
    assert mon.error is None, mon.error
    dev = (cycles[0] - pred) / pred * 100
    dut._log.info("%d images bit-exact at 7 points (transfers: %s); protocol checks %d, 0 violations",
                  NA, summary, mon.proto_checks)
    dut._log.info("compute cycles measured %d (all images: min %d max %d); prediction %d; deviation %+.3f%%; "
                  "limit %d", cycles[0], min(cycles), max(cycles), pred, dev, LIMIT)
    assert len(set(cycles)) == 1, f"compute cycles differ between images: {sorted(set(cycles))}"
    assert abs(dev) <= 2.0, f"deviation {dev:+.3f}% from the pipe_model prediction exceeds 2%"
    assert cycles[0] <= LIMIT, f"compute cycles {cycles[0]} > {LIMIT}"


@cocotb.test(skip=MODE != "stall")
async def test_stall_all_junctions(dut):
    """NB images back to back with random stalls at J1..J9, input gaps, out_ready = 0."""
    mon = await start(dut)
    rng = random.Random(7)
    state = {"run": True}

    async def stall_driver():
        burst = [0] * 9
        while state["run"]:
            v = 0
            for k in range(9):
                if burst[k] == 0 and rng.random() < 0.0005:
                    burst[k] = rng.randrange(200, 2001)
                if burst[k]:
                    burst[k] -= 1
                    v |= 1 << k
                elif rng.random() < 0.3:
                    v |= 1 << k
            dut.dbg_stall.value = v
            dut.out_ready.value = 0 if rng.random() < 0.5 else 1
            await RisingEdge(dut.clk_sys)
        dut.dbg_stall.value = 0
        dut.out_ready.value = 1

    cocotb.start_soon(stall_driver())
    pix = [p for i in range(NB) for p in image(i)]
    await drive(dut, mon, pix, 0.3, rng)
    await wait_outputs(dut, mon, NB, 6 * prediction() * NB)
    await wait_drain(dut, mon, list(range(NB)), 2_000_000)
    state["run"] = False
    summary = compare(mon, list(range(NB)))
    assert mon.error is None, mon.error
    assert all(mon.blocked[k] > 0 for k in range(1, 10)), f"a gate never blocked: {mon.blocked[1:10]}"
    dut._log.info("%d images back to back with stalls bit-exact at 7 points (transfers: %s); %d cycles; "
                  "blocked cycles J1..J9 %s; protocol checks %d, 0 violations",
                  NB, summary, mon.cycle, mon.blocked[1:10], mon.proto_checks)


@cocotb.test(skip=MODE != "stall")
async def test_watchdog(dut):
    """dbg_stall[5] (J6) held at 1: the chain must stop and the watchdog must report J6."""
    mon = await start(dut)
    dut.dbg_stall.value = 1 << 5
    cocotb.start_soon(drive(dut, mon, image(0), 0.0, random.Random(1)))
    for _ in range(200_000):
        if mon.error:
            break
        await RisingEdge(dut.clk_sys)
    assert mon.error and mon.error.startswith("watchdog"), f"watchdog did not fire: {mon.error}"
    row = next(r for r in mon.error.splitlines() if r.startswith("J6 ")).split()
    # columns: J6, pool2->conv3, v_up, r_up, v_dn, r_dn, stall, transfers
    assert (row[2], row[4], row[6]) == ("1", "0", "1"), f"J6 should hold valid behind the stall: {row}"
    dut._log.info("watchdog fired as expected:\n%s", mon.error)
