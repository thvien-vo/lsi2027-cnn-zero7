#!/bin/bash
# L02 phase 6: the wide networks of phase 5 trained longer (p5_long gained 1.5 points over
# p5_learn with 200 instead of 80 epochs). Both sizes fit the BRAM-programmed core
# (rtl/l02p, about 40 of 45 BRAM36 for w128 with the top level).
# Run from the repo root on the GPU:  bash scripts/l02_p6.sh   (about 4.5 hours)
# Each run appends a line to python/out/sweep/summary_p6.txt.
set -u
cd "$(dirname "$0")/.."
D=python/out/sweep
mkdir -p $D
C="--device cuda --half bf16 --cosine --print-every 10 --teacher python/out/l02_teacher.pt --bs 64"
LEARN="--color ycocg --thr learn"

run() {
  name=$1; shift
  if grep -q "^$name " $D/summary_p6.txt 2>/dev/null; then echo "skip $name"; return; fi
  echo "=== $name: $*"
  python3 python/l02_lgn.py train $C --ckpt $D/$name.pt "$@" 2>&1 | tee $D/$name.log
  r=$(grep RESULT $D/$name.log | tail -1)
  [ -n "$r" ] && echo "$name $r | $*" >> $D/summary_p6.txt
}

run p6_w128_long --pad --k 128 512 2048 4096 --head 8192 4096 --tau 28 $LEARN --epochs 160
run p6_w96_long  --pad --k 96 384 1536 3072 --head 8192 4096 --tau 28 $LEARN --epochs 160
echo "--- $D/summary_p6.txt"
cat $D/summary_p6.txt
grep -h "^p5_w" $D/summary_p5.txt 2>/dev/null
