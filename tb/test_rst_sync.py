"""cocotb test of rtl/rst_sync.v (spec section 5: rst held >= 16 cycles after the MMCM locks).

locked is driven asynchronously (changes between clock edges). Checks:
  - rst = 1 from configuration while locked = 0;
  - after locked rises, rst stays 1 for at least 16 cycles, then 0 and stays 0;
  - locked falling (2-cycle drop) brings rst back to 1 within 3 cycles, then again >= 16 cycles.
"""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

HOLD = 16


async def cycles_until_low(dut, limit=100):
    for n in range(1, limit):
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        if int(dut.rst.value) == 0:
            return n
    return None


@cocotb.test()
async def test_lock_and_relock(dut):
    dut.locked.value = 0
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    for _ in range(20):
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        assert int(dut.rst.value) == 1, "rst = 0 while locked = 0"
    await Timer(3, unit="ns")                     # asynchronous edge
    dut.locked.value = 1
    n = await cycles_until_low(dut)
    assert n is not None and n >= HOLD, f"rst low {n} cycles after locked, need >= {HOLD}"
    dut._log.info("locked -> rst low after %d clock edges (>= %d)", n, HOLD)
    for _ in range(50):
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        assert int(dut.rst.value) == 0, "rst rose while locked stayed 1"
    await Timer(4, unit="ns")
    dut.locked.value = 0
    await RisingEdge(dut.clk_sys)
    await RisingEdge(dut.clk_sys)
    await Timer(2, unit="ns")
    dut.locked.value = 1
    seen = None
    for k in range(1, 5):
        await RisingEdge(dut.clk_sys)
        await ReadOnly()
        if int(dut.rst.value) == 1:
            seen = k
            break
    assert seen is not None and seen <= 3, "rst did not rise within 3 cycles of losing lock"
    n = await cycles_until_low(dut)
    assert n is not None and n >= HOLD - 1, f"after re-lock rst low after {n} cycles"
    dut._log.info("lock lost for 2 cycles -> rst high after %d edges, low again %d edges later", seen, n)
