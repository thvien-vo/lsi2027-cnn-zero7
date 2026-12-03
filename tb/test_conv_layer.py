import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly

VEC = Path(__file__).resolve().parent / "vectors"
LAYER = os.environ.get("LAYER", "conv1")
NVEC = int(os.environ.get("NVEC", "50"))
# input and output of each layer in tb/vectors: (input file, H=W, C_IN, C_OUT)
SHAPE = {"conv1": ("img", 32, 3, 16), "conv2": ("pool1", 15, 16, 32), "conv3": ("pool2", 6, 32, 64)}
SRC, HW, C_IN, C_OUT = SHAPE[LAYER]
OHW = HW - 2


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


def load(idx):
    tag = f"{idx:03d}"
    x = pixels(read_hex(f"{SRC}_{tag}.hex"), C_IN)
    y = pixels(read_hex(f"{LAYER}_{tag}.hex"), C_OUT)
    assert len(x) == HW * HW and len(y) == OHW * OHW
    return x, y


async def reset(dut):
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.in_data.value = 0
    dut.out_ready.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk_sys)
    dut.rst.value = 0
    await RisingEdge(dut.clk_sys)


async def run(dut, frames, gap_prob, stall_prob):
    """Send frames back to back (random idle cycles on the input, random out_ready = 0).
    Returns the output pixels and the cycle count of each frame (first input to last output)."""
    got = []
    stamps = []
    state = {"cycle": 0, "done": False}

    async def monitor():
        # out_ready is chosen right after an edge; in the read-only phase of the same cycle
        # out_valid/out_ready are sampled, the transfer happens at the next edge
        while not state["done"]:
            dut.out_ready.value = 0 if random.random() < stall_prob else 1
            await ReadOnly()
            if int(dut.out_valid.value) and int(dut.out_ready.value):
                got.append(int(dut.out_data.value))
                stamps.append(state["cycle"])
            await RisingEdge(dut.clk_sys)
            state["cycle"] += 1

    mon = cocotb.start_soon(monitor())
    starts = []
    for x in frames:
        first = True
        for pix in x:
            while random.random() < gap_prob:
                dut.in_valid.value = 0
                await RisingEdge(dut.clk_sys)
            dut.in_valid.value = 1
            dut.in_data.value = pix
            while True:
                await ReadOnly()
                acc = int(dut.in_ready.value)      # in_ready of this cycle
                await RisingEdge(dut.clk_sys)       # transfer at this edge if acc
                if acc:
                    break
            if first:
                starts.append(state["cycle"])
                first = False
        dut.in_valid.value = 0
    total = len(frames) * OHW * OHW
    for _ in range(200000):
        if len(got) >= total:
            break
        await RisingEdge(dut.clk_sys)
    state["done"] = True
    await RisingEdge(dut.clk_sys)
    cycles = [stamps[(f + 1) * OHW * OHW - 1] - starts[f] for f in range(len(frames)) if len(stamps) >= (f + 1) * OHW * OHW]
    return got, cycles


def check(dut, got, exp, tag):
    assert len(got) == len(exp), f"{tag}: {len(got)} output pixels, expected {len(exp)}"
    for i, (g, e) in enumerate(zip(got, exp)):
        if g != e:
            f, p = divmod(i, OHW * OHW)
            r, c = divmod(p, OHW)
            gb = [(g >> (8 * o)) & 0xFF for o in range(C_OUT)]
            eb = [(e >> (8 * o)) & 0xFF for o in range(C_OUT)]
            bad = [o for o in range(C_OUT) if gb[o] != eb[o]]
            raise AssertionError(f"{tag}: frame {f} pixel (row {r}, col {c}) channel {bad[0]}: "
                                 f"got {gb[bad[0]]} golden {eb[bad[0]]}")


@cocotb.test()
async def test_vectors_streaming(dut):
    """All test vectors back to back, full rate: output == golden layer output (tb/vectors)."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    data = [load(i) for i in range(NVEC)]
    got, cycles = await run(dut, [x for x, _ in data], 0.0, 0.0)
    check(dut, got, [p for _, y in data for p in y], LAYER)
    dut._log.info("%s: %d vectors, %d output pixels bit-exact; cycles per frame min %d max %d",
                  LAYER, NVEC, len(got), min(cycles), max(cycles))
    print(f"CONV_CYCLES {LAYER} {min(cycles)} {max(cycles)}")


@cocotb.test()
async def test_vectors_with_gaps_and_stalls(dut):
    """A few vectors with random input gaps and random out_ready = 0: still bit-exact."""
    cocotb.start_soon(Clock(dut.clk_sys, 10, unit="ns").start())
    await reset(dut)
    random.seed(5)
    idx = [0, 20, 37, 49][: max(1, min(4, NVEC))]
    data = [load(i) for i in idx]
    got, _ = await run(dut, [x for x, _ in data], 0.3, 0.3)
    check(dut, got, [p for _, y in data for p in y], LAYER + " gaps/stalls")
    dut._log.info("%s: vectors %s with gaps and stalls bit-exact", LAYER, idx)
