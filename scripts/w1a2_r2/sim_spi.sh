#!/bin/bash
# SPI top regression with Verilator (inside WSL): 12 images, clk_sys 100 and 120 MHz, four jobs in parallel.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
python3 scripts/w1a2_r2/check_inputs.py --spi --count 12 || exit 1
here="$PWD"; log="$here/reports/W1A2_R2/logs"; mkdir -p "$log" || exit 1
tmp=$(mktemp -d) || exit 1
trap 'rm -rf -- "$tmp"' EXIT
cp rtl/w1a2_r2/{w1a2_core,w1a2_pe,rom_bank,feat_ram,img_ram,spi_frame,spi_slave,sync2ff,top_logic_w1a2}.v rtl/w1a2_r2/layers.vh rtl/mem/w1a2_r2/*.mem tb/w1a2_r2/vec/*.mem tb/w1a2_r2/sim_*.v tb/w1a2_r2/tb_spi.sv "$tmp" || exit 1
cd "$tmp" || exit 1
one() {
  n=$1_$2; l="$here/reports/W1A2_R2/logs/spi_$n.log"
  { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_spi -GCLKPS=$1 -GFIRST=$2 --Mdir o$n *.v tb_spi.sv &&
    make -j 2 -C o$n -f Vtb_spi.mk OPT_FAST=-O1 OPT_SLOW=-O0; } > "$log/build_spi_$n.log" 2>&1 || { grep -m5 -i error "$log/build_spi_$n.log"; return 1; }
  ./o$n/Vtb_spi > "$l" 2>&1; r=$?; cat "$l"
  [ "$r" = 0 ] && grep -Fxq "SPI_PASS images $2..$(($2 + 5)) clk_sys period $1 ps" "$l"
}
e=0
for c in 10000 8333; do
  p=()
  for f in 0 6; do one "$c" "$f" & p+=($!); done
  for pid in "${p[@]}"; do wait "$pid" || e=1; done
done
exit "$e"
