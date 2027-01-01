#!/bin/bash
# W1A2-R3 core regression with Verilator. Usage: [N=12] [GAP=32] bash scripts/w1a2_r3/sim.sh [modes...]
set -uo pipefail
cd "$(dirname "$0")/../.."; here="$PWD"; log="$here/reports/W1A2_R3/logs"; mkdir -p "$log"; tmp=$(mktemp -d)
cp rtl/w1a2_r3/{w1a2r3_core,w1a2r3_pe,img_ram_r3}.v rtl/w1a2_r3/*.vh rtl/w1a2_r2/{rom_bank,feat_ram}.v rtl/mem/w1a2_r3/*.mem \
   tb/w1a2_r3/vec/*.mem tb/w1a2_r2/sim_carry4.v tb/w1a2_r3/tb_core_r3.sv "$tmp"; cd "$tmp"
one() {
  n=mode$1_gap${GAP:-32}${TAG:-}
  { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_core_r3 -GMODE=$1 -GN=${N:-58} -GGAP=${GAP:-32} ${EXTRA:-} --Mdir o$1 *.v tb_core_r3.sv &&
    make -j 2 -C o$1 -f Vtb_core_r3.mk OPT_FAST=-O2 OPT_SLOW=-O0; } > "$log/build_$n.log" 2>&1 || { grep -m5 -i error "$log/build_$n.log"; return 1; }
  ./o$1/Vtb_core_r3 > "$log/core_$n.log" 2>&1; r=$?
  grep -E 'PASS|FAIL|atal' "$log/core_$n.log" | head -3; return $r
}
p=(); for m in ${@:-0 1 2 3 4}; do one $m & p+=($!); [ ${#p[@]} -ge ${JOBS:-2} ] && { wait ${p[0]} || e=1; p=("${p[@]:1}"); }; done
for x in ${p[@]}; do wait $x || e=1; done; rm -rf "$tmp"; exit ${e:-0}
