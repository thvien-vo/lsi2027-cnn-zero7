#!/bin/bash
# L02 phase 4: new levers at the deployed size (trees 64/128/256, head 2,048/1,024).
#  enc  : YCoCg-R colour transform (adders only in RTL) + per-channel quantile thresholds
#         (distributive thermometer, DWN ICML 2024) instead of 7 equal steps on R, G, B
#  lut  : kernel = 2 learnable 6-input table nodes (one LUT6 each) + 1 gate, 12 leaves instead
#         of 8 (DWN / BitLogic LUT nodes), trained with exact lookup + finite-difference gradient
#  pad  : the paper's layout, 4 zero-padded blocks 32 -> 16 -> 8 -> 4 -> 2 (trees 64/128/256/512,
#         about 7,400 LUT by Yosys on a random network) instead of 3 unpadded blocks
#         32 -> 15 -> 6 -> 2, which lose the image border at every block
#  cand : learnable wiring, 4 candidate wires per leaf / head input (already in l02_lgn, never
#         run on the GPU)
# Reference: p3_tau14 (same size, tree kernels, uniform RGB thermometer) in summary_p3.txt.
# Run from the repo root on the GPU:  bash scripts/l02_p4.sh   (about 3 hours)
# Each run appends a line to python/out/sweep/summary_p4.txt.
set -u
cd "$(dirname "$0")/.."
D=python/out/sweep
mkdir -p $D
C="--device cuda --half bf16 --cosine --print-every 10 --epochs 80 --teacher python/out/l02_teacher.pt"
S="--k 64 128 256 --head 2048 1024 --tau 14"
ENC="--color ycocg --thr quantile"
P4="--pad --k 64 128 256 512 --head 2048 1024 --tau 14"

run() {
  name=$1; shift
  if grep -q "^$name " $D/summary_p4.txt 2>/dev/null; then echo "skip $name"; return; fi
  echo "=== $name: $*"
  python3 python/l02_lgn.py train $C --ckpt $D/$name.pt "$@" 2>&1 | tee $D/$name.log
  r=$(grep RESULT $D/$name.log | tail -1)
  [ -n "$r" ] && echo "$name $r | $*" >> $D/summary_p4.txt
}

run p4_pad      $P4 $ENC
run p4_pad_tree $P4
run p4_enc      $S $ENC
run p4_pad_lut  $P4 $ENC --node lut
run p4_lut      $S --node lut
run p4_lut_enc  $S --node lut $ENC
run p4_cand     $S --cand-conv 4 --cand-head 4 $ENC
run p4_lut_h8k  --k 64 128 256 --head 8192 4096 --tau 28 --node lut $ENC
echo "--- $D/summary_p4.txt"
cat $D/summary_p4.txt
grep -h "^p3_tau14 " $D/summary_p3.txt 2>/dev/null
