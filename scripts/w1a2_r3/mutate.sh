#!/bin/bash
# W1A2-R3: each injected fault must make the core test fail. JOBS (default 2) run at a time.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
python3 scripts/w1a2_r3/check_inputs.py --count 9 || exit 1
here="$PWD"; log="$here/reports/W1A2_R3/logs"; mkdir -p "$log" || exit 1
out=$(mktemp -d) || exit 1
trap 'rm -rf -- "$out"' EXIT
ties() { # all classes get the weights, the bias and the expected scores of class 0
  python3 - <<'PY'
t=open('t2.mem').read().split(); t[896:]=[f'0{r[-2:]*4}' for r in t[896:]]; open('t2.mem','w').write('\n'.join(t)+'\n')
b=open('head_b.mem').read().split(); open('head_b.mem','w').write('\n'.join(b[:1]*4)+'\n')
g=open('gold.mem').read().split(); open('gold.mem','w').write('\n'.join(g[i//4*4] for i in range(len(g)))+'\n')
PY
}
run() {  # number, name, mode, images, gap, extra parameters, command applied to the copied sources
  tmp=$(mktemp -d) || return 1; cp rtl/w1a2_r3/{w1a2r3_core,w1a2r3_pe,img_ram_r3}.v rtl/w1a2_r3/*.vh rtl/w1a2_r2/{rom_bank,feat_ram}.v rtl/mem/w1a2_r3/*.mem \
    tb/w1a2_r3/vec/*.mem tb/w1a2_r2/sim_carry4.v tb/w1a2_r3/tb_core_r3.sv "$tmp" || return 1
  cd "$tmp" || return 1
  [[ "$6" == *TIES* ]] && ties; x=${6/TIES/}
  a=$(cat *.v *.vh *.mem | md5sum); eval "$7"; b=$(cat *.v *.vh *.mem | md5sum)
  if [ "$a" = "$b" ] && [ "$2" != "no fault, ties" ]; then echo "$2: NOT APPLIED"
  elif ! { verilator -O3 -Wno-fatal --cc --exe --main --timing --top-module tb_core_r3 -GMODE=$3 -GN=$4 -GGAP=$5 $x *.v tb_core_r3.sv &&
           make -j 2 -C obj_dir -f Vtb_core_r3.mk OPT_FAST=-O1 OPT_SLOW=-O0; } > build.log 2>&1; then echo "$2: BUILD ERROR"
  elif ./obj_dir/Vtb_core_r3 > run.log 2>&1; then
    if grep -q "^CORE_PASS mode $3 gap $5 images $4," run.log; then echo "$2: SURVIVED"
    else echo "$2: RUN ERROR (no PASS marker)"; fi
  elif why=$(grep -m1 -o -E '(TRACE|SCORE|VIEW|LABEL|PASSES|RULE) FAIL.*|valid after .*|trace word count.*|cycle count depends.*|result not held.*|timeout.*' run.log); then
    echo "$2: detected, $why"
  else echo "$2: RUN ERROR (unexpected failure)"; fi > "$out/$1"
  cd "$here"; rm -rf "$tmp"
}
bit() { echo "python3 -c \"
t=open('$1').read().split(); w=len(t[$2]); t[$2]=f'{int(t[$2],16)^$3:0{w}x}'; open('$1','w').write('\n'.join(t)+'\n')\""; }
C=w1a2r3_core.v; P=w1a2r3_pe.v; i=0; p=()
m() { i=$((i+1)); [ -n "${ONLY:-}" ] && [ "$i" != "$ONLY" ] && return; run $(printf %02d $i) "$@" & p+=($!); [ ${#p[@]} -ge ${JOBS:-2} ] && { wait ${p[0]}; p=("${p[@]:1}"); }; }
. tb/w1a2_r3/vec/limits.sh || exit 1
L="-GCHECK_INFO=0 -GM1=$LIM1 -GM2=$LIM2"; L1="-GCHECK_INFO=0 -GM1=$((LIM1 + 1)) -GM2=$((LIM2 + 1))"
m "weight bit, first conv"       0 2 1 "" "$(bit w00.mem 3 1)"
m "stem plane bit, group A"      0 2 1 "" "$(bit w23.mem 210 1)"
m "stem plane bit, group B"      0 2 1 "" "$(bit w23.mem 212 8)"
m "stem weight words not reused" 0 2 1 "" "sed -i 's/wire        w_back  = stem/wire        w_back  = 1\\x27b0/' $C"
m "stem shift by two"            0 2 1 "" "sed -i 's/{acc_q\[15:0\], 1.b0}/{acc_q[14:0], 2\\x27b00}/' $P"
m "stem threshold window"        0 2 1 "" "sed -i \"s/STEM_HI = 4'd6;/STEM_HI = 4'd5;/\" r3_layers.vh"
m "stem padding value"           0 2 1 "" "sed -i \"s/6'h2A/6'h00/\" $C"
m "threshold >= to >"            0 2 1 "" "sed -i 's/acc_q\[12:0\] >= cut_q\[12:0\]/acc_q[12:0] > cut_q[12:0]/' $P"
m "pair carry lost"              0 2 1 "" "sed -i 's/pair\[k\] = {co\[1\]/pair[k] = {1\\x27b0/' $P"
m "average rounding"             0 2 1 "" "sed -i \"s/4'd2 : psum_q/4'd1 : psum_q/\" $C"
m "head weight bit"              0 2 1 "" "$(bit t2.mem 901 1)"
m "head weights one channel off" 0 2 1 "" "sed -i \"s/{5'b10111, oc_q\[6:0\]}/{5'b10111, oc_q[6:0] + 7'd1}/\" $C"
m "head digit shift lost"        0 2 1 "" "sed -i 's/(part_q <<< 2)/part_q/' $C"
m "bias not added"               0 2 1 "" "sed -i 's/addend = h_bias ? /addend = h_bias ? 19\\x27sd0 : 1\\x27b0 ? /' $C"
m "sums not cleared"             0 2 1 "" "sed -i \"s/acc_q\[i\] <= 19'sd0/acc_q[i] <= acc_q[i]/\" $C"
m "rows not waited for"          0 2 32 "" "sed -i 's/rows_ok_q  <= .*/rows_ok_q  <= 1\\x27b1;/' $C"
m "row counter not restarted"    0 3 32 "" "sed -i \"s/wpix = (wr_addr == 12'd0) ? 11'd0 : wpix_q/wpix = wpix_q/\" img_ram_r3.v"
m "band starts two rows late"    0 2 32 "" "sed -i \"s/{band_prev - {3'd0, layer_q\[1:0\]}, 1'b0}/{band_prev - {3'd0, layer_q[1:0]} + 5'd2, 1'b0}/\" $C"
m "band ends one row too far"    0 2 32 "" "sed -i \"s/row_end(band_q) - 5'd1 - /row_end(band_q) - /\" $C"
m "commit ignored"               0 1 1 "" "sed -i 's/(!stop || full_q)/(1\\x27b1)/' $C"
m "abort ignored"                0 2 1 "" "sed -i 's/clr_q <= rst || abort/clr_q <= rst/' $C"
m "flip off"                     2 2 1 "" "sed -i 's/ ^ {5{view_q\[1\] ^ view_q\[0\]}}//' $C"
m "shifted view edge"            4 2 1 "" "sed -i 's/(view_q\[1\] \&\& rx0 != 5.d0)/(view_q[1] \&\& (rx0 != 5\\x27d0 || !view_q[0]))/' $C"
m "margin >= to >"               3 9 1 "$L" "sed -i 's/margin_q >= (view/margin_q > (view/' $C"
m "M1 one too low"               3 9 1 "$L1" "sed -i 's/M2 : M1)/M2 : M1 - 19\\x27d1)/' $C"
m "M2 one too low"               3 9 1 "$L1" "sed -i 's/M2 : M1)/M2 - 19\\x27d1 : M1)/' $C"
m "second best not updated"      3 9 1 "" "sed -i 's/end else if (rank > second_q) begin/end else if (1\\x27b0) begin/' $C"
m "tie takes the higher class"   3 2 1 "-GCHECK_INFO=0 TIES" "sed -i 's/rank > best_q/rank >= best_q/' $C"
n=$i; m "no fault, ties"         3 2 1 "-GCHECK_INFO=0 TIES" ":"
wait; cat "$out"/* | tee "$log/mutation.log"; d=$(grep -c detected "$log/mutation.log")
grep -q "no fault, ties: SURVIVED" "$log/mutation.log" && t=ok || t=BAD
echo "$d of $n faults detected, unchanged design with four equal scores: $t" | tee -a "$log/mutation.log"; [ "$d" = "$n" ] && [ $t = ok ]
