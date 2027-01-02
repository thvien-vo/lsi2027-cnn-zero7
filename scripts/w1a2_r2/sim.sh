#!/bin/bash
# Core regression with Verilator, all modes in parallel. Usage (inside WSL): [N=12] bash sim.sh [modes...]
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
python3 scripts/w1a2_r2/check_inputs.py --count "${N:-71}" || exit 1
here="$PWD"; log="$here/reports/W1A2_R2/logs"; mkdir -p "$log" || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
cp rtl/w1a2_r2/{w1a2_core,w1a2_pe,rom_bank,feat_ram,img_ram}.v rtl/w1a2_r2/layers.vh rtl/mem/w1a2_r2/*.mem tb/w1a2_r2/vec/*.mem tb/w1a2_r2/sim_*.v tb/w1a2_r2/tb_core.sv "$tmp" || exit 1
cd "$tmp" || exit 1
one() {
  [[ $1 =~ ^[0-4]$ ]] || { echo "MODE must be 0..4"; return 1; }
  v="verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_core -GMODE=$1 -GN=${N:-71} --Mdir o$1"
  { $v *.v tb_core.sv && make -j 2 -C o$1 -f Vtb_core.mk OPT_FAST=-O1 OPT_SLOW=-O0; } > "$here/reports/W1A2_R2/logs/core_build$1.log" 2>&1 || { grep -m5 -i error "$here/reports/W1A2_R2/logs/core_build$1.log"; return 1; }
  b=$SECONDS; ./o$1/Vtb_core > "$here/reports/W1A2_R2/logs/core_mode$1.log" 2>&1; r=$?
  echo "mode $1: build $b s, run $((SECONDS-b)) s"; grep -E 'PASS|FAIL|Fatal' "$here/reports/W1A2_R2/logs/core_mode$1.log" | head -3
  [ "$r" = 0 ] && grep -q "^CORE_PASS mode $1 images ${N:-71}," "$log/core_mode$1.log"
}
modes=("$@")
if [ ${#modes[@]} -eq 0 ]; then modes=(0 1 2 3 4); fi
e=0; p=()
for m in "${modes[@]}"; do
  one "$m" & p+=($!)
  if [ ${#p[@]} -ge 2 ]; then wait "${p[0]}" || e=1; p=("${p[@]:1}"); fi
done
for pid in "${p[@]}"; do wait "$pid" || e=1; done
exit "$e"
