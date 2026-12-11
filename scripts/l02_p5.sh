#!/bin/bash
# L02 phase 5: is the network too small, or badly trained?
# p4_pad reaches 63.7% on its own training images (61.4% test): it underfits. Every run so far
# also stops near the same loss, and the really wide networks without shared wiring never
# trained (out of GPU memory in phase 2). Phase 5 answers that question:
#  learn : learned thermometer thresholds (WARP logic networks, arXiv 2602.03527), integer at
#          export, so the hardwired core is unchanged (CPU check: 49.7% vs 48.0% quantile)
#  w96 / w128 : padded 4-block networks 4x to 8x wider than p4_pad, unshared wiring, head
#          8,192 / 4,096. Too big for hardwired LUT logic; they would need the BRAM-programmed
#          L02 core (weights in BRAM, one tree on a whole row of pixels per cycle), which has
#          the time: the core needs ~1,200 of the ~99,000 cycles an image takes over SPI.
#  long  : p5_learn trained 200 epochs instead of 80 (underfitting -> more steps?)
# Run from the repo root on the GPU:  bash scripts/l02_p5.sh   (about 5 hours; w128 longest)
# A run that runs out of GPU memory is retried with half the batch and --ckpt-blocks.
# Each run appends a line to python/out/sweep/summary_p5.txt.
set -u
cd "$(dirname "$0")/.."
D=python/out/sweep
mkdir -p $D
C="--device cuda --half bf16 --cosine --print-every 10 --teacher python/out/l02_teacher.pt"
P4="--pad --k 64 128 256 512 --head 2048 1024 --tau 14"
LEARN="--color ycocg --thr learn"

run() {
  name=$1; bs=$2; shift 2
  if grep -q "^$name " $D/summary_p5.txt 2>/dev/null; then echo "skip $name"; return; fi
  for try in 1 2; do
    echo "=== $name (bs $bs): $*"
    python3 python/l02_lgn.py train $C --bs $bs --ckpt $D/$name.pt "$@" 2>&1 | tee $D/$name.log
    r=$(grep RESULT $D/$name.log | tail -1)
    if [ -n "$r" ]; then echo "$name $r | bs $bs $*" >> $D/summary_p5.txt; return; fi
    grep -q "OutOfMemory" $D/$name.log || return
    bs=$((bs / 2)); set -- "$@" --ckpt-blocks
  done
}

run p5_learn  128 $P4 $LEARN --epochs 80
run p5_w96     64 --pad --k 96 384 1536 3072 --head 8192 4096 --tau 28 $LEARN --epochs 80
run p5_w128    64 --pad --k 128 512 2048 4096 --head 8192 4096 --tau 28 $LEARN --epochs 80
run p5_long   128 $P4 $LEARN --epochs 200
echo "--- $D/summary_p5.txt"
cat $D/summary_p5.txt
grep -h "^p4_pad " $D/summary_p4.txt 2>/dev/null
