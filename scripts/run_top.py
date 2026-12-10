"""M04.5: cocotb tests of rtl/rst_sync.v, rtl/img_buffer.v and rtl/top_logic.v (10 images via SPI).

Usage: python scripts/run_top.py [--quick]        (--quick: 2 images instead of 10)
clk_rst.v / top_zero7.v (MMCME2_BASE) are not simulated; they are checked with Vivado in step 6.
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent
rtl = root / "rtl"
mem = (rtl / "mem").as_posix() + "/"
TOP = ["top_logic.v", "img_buffer.v", "spi_frame.v", "spi_slave.v", "sync2ff.v", "cnn_core.v",
       "stream_stall.v", "chan_gather.v", "maxpool2x2.v", "fc_argmax.v", "conv3x3.v", "window3x3.v",
       "line_buffer.v", "mac_array.v", "requant.v"]


def run(tag, top, sources, params, module, env):
    os.environ.update(env)
    build = root / "reports" / f"sim_{tag}"
    runner = get_runner("icarus")
    runner.build(sources=[rtl / f for f in sources], hdl_toplevel=top, build_dir=build, always=True,
                 parameters=params, timescale=("1ns", "1ps"))
    res = runner.test(hdl_toplevel=top, test_module=module, test_dir=str(root / "tb"), build_dir=build)
    r = ET.parse(res).getroot()
    n = len(r.findall(".//testcase"))
    fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
    print(f"RESULT {tag}: TESTS={n} PASS={n - fails} FAIL={fails}")
    return fails


fails = run("rst_sync", "rst_sync", ["rst_sync.v"], {}, "test_rst_sync", {})
fails += run("img_buffer", "img_buffer", ["img_buffer.v"], {}, "test_img_buffer", {})
fails += run("top_logic", "top_logic", TOP, {"MEM_DIR": f'"{mem}"'}, "test_top",
             {"NIMG": "2" if "--quick" in sys.argv else "10"})
sys.exit(1 if fails else 0)
