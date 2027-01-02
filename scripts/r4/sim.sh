#!/bin/bash
# W1A2-R4 core regression with Verilator. Usage: [N=12] [GAP=32] bash scripts/r4/sim.sh [modes...]
# GAP: clk_sys cycles per image byte (1 = as fast as possible, 36 = 150 MHz with SCLK 33.3 MHz, 0 = random)
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
here="$PWD"; log="$here/reports/r4/logs"; mkdir -p "$log" || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
cp rtl/r4/{w1a2r4_core,w1a2r4_pe,add3_r4,rom_bank_r4,feat_ram_r4}.v rtl/r3/img_ram_r3.v rtl/r4/*.vh \
   rtl/mem/r3/{w*,stem_t,head_b}.mem rtl/mem/r4/*.mem tb/r3/vec/*.mem tb/r3/sim_carry4.v tb/r4/sim_lut6_2.v \
   tb/r4/tb_core_r4.sv "$tmp" || exit 1
cd "$tmp" || exit 1
one() {
  [[ $1 =~ ^[0-4]$ ]] || { echo "MODE must be 0..4"; return 1; }
  n=mode$1_gap${GAP:-32}${TAG:-}
  { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_core_r4 -GMODE=$1 -GN=${N:-50} -GGAP=${GAP:-32} ${EXTRA:-} --Mdir o$1 *.v tb_core_r4.sv &&
    make -j 2 -C o$1 -f Vtb_core_r4.mk OPT_FAST=-O2 OPT_SLOW=-O0; } > "$log/build_$n.log" 2>&1 || { grep -m5 -i error "$log/build_$n.log"; return 1; }
  ./o$1/Vtb_core_r4 > "$log/core_$n.log" 2>&1; r=$?
  grep -E 'PASS|FAIL|atal' "$log/core_$n.log" | head -3
  [ "$r" = 0 ] && grep -q "^CORE_PASS mode $1 gap ${GAP:-32} images ${N:-50}," "$log/core_$n.log"
}
p=(); for m in ${@:-0 1 2 3 4}; do one $m & p+=($!); [ ${#p[@]} -ge ${JOBS:-2} ] && { wait ${p[0]} || e=1; p=("${p[@]:1}"); }; done
for x in ${p[@]}; do wait $x || e=1; done; exit ${e:-0}
