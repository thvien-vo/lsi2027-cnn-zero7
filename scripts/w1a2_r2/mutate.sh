#!/bin/bash
# Each mutation must make the core test fail (inside WSL). Two jobs at a time.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
python3 scripts/w1a2_r2/check_inputs.py --count 71 || exit 1
here="$PWD"; log="$here/reports/W1A2_R2/logs"; mkdir -p "$log" || exit 1
out=$(mktemp -d) || exit 1
trap 'rm -rf -- "$out"' EXIT
run() {  # number, name, mode, images, command applied to the copied sources
  tmp=$(mktemp -d) || return 1
  trap 'rm -rf -- "$tmp"' EXIT
  cp rtl/w1a2_r2/{w1a2_core,w1a2_pe,rom_bank,feat_ram,img_ram}.v rtl/w1a2_r2/layers.vh rtl/mem/w1a2_r2/*.mem tb/w1a2_r2/vec/*.mem tb/w1a2_r2/sim_*.v tb/w1a2_r2/tb_core.sv "$tmp" || exit 1
  cd "$tmp" || exit 1
  a=$(cat *.v *.mem | sha256sum); eval "$5" || return 1; b=$(cat *.v *.mem | sha256sum)
  if [ "$a" = "$b" ]; then echo "$2: NOT APPLIED"
  elif ! { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_core -GMODE=$3 -GN=$4 *.v tb_core.sv &&
           make -j 2 -C obj_dir -f Vtb_core.mk OPT_FAST=-O1 OPT_SLOW=-O0; } > build.log 2>&1; then echo "$2: BUILD ERROR"
  elif ./obj_dir/Vtb_core > run.log 2>&1; then echo "$2: SURVIVED"
  elif why=$(grep -m1 -o -E '(TRACE|SCORE|VIEW|LABEL|PASSES|RULE) FAIL.*|valid after .*|trace word count.*|cycle count depends.*|result not held.*|timeout.*' run.log); then
    echo "$2: detected, $why"
  else echo "$2: RUN ERROR (unexpected failure)"; fi > "$out/$1"
}
bit() { echo "python3 -c \"
t=open('$1').read().split(); w=len(t[$2]); t[$2]=f'{int(t[$2],16)^1:0{w}x}'; open('$1','w').write('\n'.join(t)+'\n')\""; }
C=w1a2_core.v; i=0
m() { i=$((i+1)); run $(printf %02d $i) "$@" & [ $((i % 2)) = 0 ] && wait; }
m "weight bit, first conv"      0 4 "$(bit w00.mem 3)"
m "weight bit, last conv"       4 12 "$(bit w23.mem 100)"
m "head weight bit"             0 4 "$(bit head_w.mem 5)"
m "threshold >= to >"           0 4 "sed -i 's/acc_q >= cut_q\[12:0\]/acc_q > cut_q[12:0]/' w1a2_pe.v"
m "threshold bit 12 of the stem" 0 4 "sed -i 's/cut_q  <= {thr\[38\]/cut_q  <= {1\\x27b0/' w1a2_pe.v"
m "pair carry lost"             0 4 "sed -i 's/pair\[k\] = {co\[1\]/pair[k] = {1\\x27b0/' w1a2_pe.v"
m "average rounding"            0 4 "sed -i \"s/4'd2 : psum_q/4'd1 : psum_q/\" $C"
m "shortcut padding clear"      0 4 "sed -i 's/wire        sc_clr = sc/wire        sc_clr = 1\\x27b0/' $C"
m "flip off"                    2 4 "sed -i 's/ ^ {5{view_q\[1\] ^ view_q\[0\]}}//' $C"
m "flipl1 edge not repeated"    4 4 "sed -i 's/(view_q\[1\] \&\& rx0 != 5.d0)/(view_q[1] \&\& (rx0 != 5\\x27d0 || !view_q[0]))/' $C"
m "r1 edge not repeated"        4 4 "sed -i 's/(view_q\[1\] \&\& rx0 != 5.d0)/(view_q[1] \&\& (rx0 != 5\\x27d0 || view_q[0]))/' $C"
m "margin >= to >"              3 71 "sed -i 's/margin_q >= (view/margin_q > (view/' $C"
m "M1 one too low"              3 71 "sed -i 's/M2 : M1)/M2 : M1 - 18\\x27d1)/' $C"
m "M2 two too low"              3 71 "sed -i 's/M2 : M1)/M2 - 18\\x27d2 : M1)/' $C"
m "bias not added"              0 4 "sed -i 's/|| h_bias)/)/' $C"
m "bias added twice"            0 4 "sed -i \"s/wire        h_bias = /wire        h_bias = (state_q == S_GO \&\& layer_q == 0) || /\" $C"
m "bias added in view 0 only"   3 12 "sed -i \"s/(state_q == S_HEAD) \&\& (cnt_q == 2'd3)/(state_q == S_HEAD) \&\& (cnt_q == 2'd3) \&\& view_q == 0/\" $C"
m "tie takes the higher class"  0 71 "sed -i 's/rank > best_q/rank >= best_q/' $C"
m "second best not updated"     3 71 "sed -i 's/end else if (rank > second_q) begin/end else if (1\\x27b0) begin/' $C"
m "sums not cleared at start"   0 4 "sed -i 's/if (start) acc_q\[i\] <= 18.sd0;//' $C"
wait
cat "$out"/* | tee "$log/mutation.log" || exit 1
n=$(grep -c ': detected,' "$log/mutation.log")
echo "$n of $i detected" | tee -a "$log/mutation.log"
[ "$n" = "$i" ]
