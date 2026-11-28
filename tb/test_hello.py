import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge


@cocotb.test()
async def test_hello_counter(dut):
    """Spec: synchronous reset to 0; en=1 counts +1 per cycle; en=0 holds; 255 wraps to 0."""
    cocotb.start_soon(Clock(dut.clk_sys, 50, unit="ns").start())  # 20 MHz
    dut.rst.value = 1
    dut.en.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    await RisingEdge(dut.clk_sys)
    assert int(dut.count_q.value) == 0, "must be 0 after reset"

    dut.rst.value = 0
    dut.en.value = 1
    model = 0
    for i in range(300):  # past the wrap-around point
        await RisingEdge(dut.clk_sys)
        model = (model + 1) & 0xFF
        await cocotb.triggers.ReadOnly()
        assert int(dut.count_q.value) == model, f"cycle {i}: {int(dut.count_q.value)} != {model}"
        await cocotb.triggers.NextTimeStep()

    dut.en.value = 0
    await RisingEdge(dut.clk_sys)
    await cocotb.triggers.ReadOnly()
    held = int(dut.count_q.value)
    await cocotb.triggers.NextTimeStep()
    for _ in range(5):
        await RisingEdge(dut.clk_sys)
    await cocotb.triggers.ReadOnly()
    assert int(dut.count_q.value) == held, "en=0 must hold the value"
