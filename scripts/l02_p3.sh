#!/bin/bash
# L02 phase 3: is the classification head the bottleneck? (The paper's smallest CIFAR-10 model,
# LogicTreeNet-S, has a head of 40,960 / 20,480 / 10,240 gates and 1,024 output bits per class;
# L02 has 2,048 / 1,024 gates and 256 bits per class.) Temperature: tau ~ sqrt(bits per class),
# times sqrt(2) with a teacher (arXiv 2411.04732, appendix A.2): 256 -> 14, 1,024 -> 28.
# Run from the repo root on the GPU:  bash scripts/l02_p3.sh   (about 1.5 hours)
# Each run appends a line to python/out/sweep/summary_p3.txt.
set -u
cd "$(dirname "$0")/.."
D=python/out/sweep
mkdir -p $D
C="--device cuda --half bf16 --cosine --print-every 10 --epochs 80 --teacher python/out/l02_teacher.pt"

run() {
  name=$1; shift
  if grep -q "^$name " $D/summary_p3.txt 2>/dev/null; then echo "skip $name"; return; fi
  echo "=== $name: $*"
  python3 python/l02_lgn.py train $C --ckpt $D/$name.pt "$@" 2>&1 | tee $D/$name.log
  r=$(grep RESULT $D/$name.log | tail -1)
  [ -n "$r" ] && echo "$name $r | $*" >> $D/summary_p3.txt
}

run p3_tau14  --k 64 128 256 --head 2048 1024 --tau 14                       # only the temperature rule
run p3_h8k    --k 64 128 256 --head 8192 4096 --tau 28                       # 4x head, fully parallel
run p3_hs4    --k 64 128 256 --head 2048 1024 --head-share 4 --tau 28        # 4x head, 4 phases, one wiring
run p3_c4     --k 32 128 512 --head 2048 1024 --head-share 4 --tau 28        # paper channel ratio 1:4:16
run p3_big    --k 128 512 2048 --share 4 --head 2048 1024 --head-share 4 --tau 28 --ckpt-blocks --bs 64
echo "--- $D/summary_p3.txt"
cat $D/summary_p3.txt
