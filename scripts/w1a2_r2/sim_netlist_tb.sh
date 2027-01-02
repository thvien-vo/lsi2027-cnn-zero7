#!/bin/bash
# Runs tb_netlist on the RTL (fast), to check the testbench itself before the slow netlist run.
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
python3 scripts/w1a2_r2/check_inputs.py --count 5 || exit 1
here="$PWD"; log="$here/reports/W1A2_R2/logs"; mkdir -p "$log" || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
cp rtl/w1a2_r2/*.v rtl/w1a2_r2/layers.vh rtl/mem/w1a2_r2/*.mem tb/w1a2_r2/vec/*.mem tb/w1a2_r2/sim_*.v tb/w1a2_r2/tb_netlist.sv "$tmp" || exit 1
cd "$tmp" || exit 1
sed -i '/PROCASSINIT/d' rst_sync.v
sed -i 's/MMCME2_BASE/MMCM_STUB/' clk_rst.v
sed -i -E 's/\.\\acc_q_reg\[([0-9])\]\[([0-9]+)\] \.Q/.acc_q[\1][\2]/' tb_netlist.sv
echo 'module BUFG(input I, output O); assign O = I; endmodule' > bufg.v
{ verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_netlist *.v tb_netlist.sv &&
  make -j 2 -C obj_dir -f Vtb_netlist.mk OPT_FAST=-O1 OPT_SLOW=-O0; } > build.log 2>&1 || { grep -i error build.log | head; exit 1; }
./obj_dir/Vtb_netlist | tee "$here/reports/W1A2_R2/logs/tb_netlist_on_rtl.log"

grep -q "^NETLIST_PASS 2 images" "$log/tb_netlist_on_rtl.log"
