"""L02-P - cocotb test of rtl/l02p/lgnp_core.v against python/l02_golden.py.
Usage: python scripts/run_lgnp_core.py [--json NET.json] [--n N] [--par 1|2] [--mutate TREE:BIT]
  --json  : exported padded network (default rtl/mem/l02p/lgnp.json); packed into the build directory
  --n     : images in the back-to-back test (default 4)
  --par   : trees / head gates per cycle, as python/l02p_pack.py --par (default 2)
  --mutate: flip bit BIT of tree word TREE in the packed tree memory; the test must FAIL
"""

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from cocotb_tools.runner import get_runner

root = Path(__file__).resolve().parent.parent


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


js = Path(opt("--json", root / "rtl" / "mem" / "l02p" / "lgnp.json")).resolve()
nvec, mut, par = int(opt("--n", "4")), opt("--mutate"), opt("--par", "2")
build = root / "reports" / ("sim_lgnp_core_mut" if mut else "sim_lgnp_core")
mem = build / "mem"
mem.mkdir(parents=True, exist_ok=True)
out = subprocess.run([sys.executable, str(root / "python" / "l02p_pack.py"), "--json", str(js), "--out", str(mem), "--par", par],
                     check=True, capture_output=True, text=True).stdout
print(out, end="")
cyc = int(out.split("total ~")[1].split()[0])
if mut:
    t, b = (int(v) for v in mut.split(":"))
    npar = int(out.split("PAR ")[1].split(";")[0])
    f = mem / f"lgnp_tree{t % npar}.mem"                      # tree t: file t % PAR, word t // PAR
    lines = f.read_text().split()
    nd = len(lines[0])
    lines[t // npar] = f"{int(lines[t // npar], 16) ^ (1 << b):0{nd}x}"
    f.write_text("\n".join(lines) + "\n")
os.environ.update(NVEC=str(nvec), L02P_JSON=str(js), L02P_CYCLES=str(int(cyc * 1.2) + 2000))
runner = get_runner("icarus")
runner.build(sources=[root / "rtl" / "l02p" / "lgnp_mem.v", mem / "lgnp_enc.v", root / "rtl" / "l02p" / "lgnp_core.v"],
             includes=[mem], hdl_toplevel="lgnp_core", build_dir=build, always=True, timescale=("1ns", "1ps"),
             parameters={f"{k.upper()}{e}_FILE": f'"{mem / f"lgnp_{k}{e}.mem"}"' for k in ("tree", "head") for e in (0, 1)})
res = runner.test(hdl_toplevel="lgnp_core", test_module="test_lgnp_core", test_dir=str(root / "tb"), build_dir=build)
r = ET.parse(res).getroot()
fails = len(r.findall(".//failure")) + len(r.findall(".//error"))
n = len(r.findall(".//testcase"))
tag = (" MUTATED " + mut if mut else "") + " json=" + js.name + " " + out.split(";")[0].split()[-2] + "=" + out.split(";")[0].split()[-1]
print(f"RESULT lgnp_core images={nvec}{tag}: TESTS={n} PASS={n - fails} FAIL={fails}")
sys.exit(1 if fails else 0)
