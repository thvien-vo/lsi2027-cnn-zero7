#!/bin/bash
# L02 v2 - training sweep on the PC GPU (RTX 4050, 6 GB). Run from the repo root:
#   bash scripts/l02_gpu_sweep.sh 0      # stronger teacher: ResNet-18, about 30 min
#   bash scripts/l02_gpu_sweep.sh 1      # recipe comparison at the current L02 size (10 runs x 60 epochs)
#   bash scripts/l02_gpu_sweep.sh 2      # wider networks with the KD recipe (6 runs x 100 epochs)
#                                        # share S: S trees per wiring = 1 physical tree in the
#                                        # time-multiplexed core (python/l02_gen_rtl.py --tm)
#   bash scripts/l02_gpu_sweep.sh all    # 0, 1 and 2 one after the other (leave it overnight)
# Every run writes python/out/sweep/NAME.log and appends one line to python/out/sweep/summary.txt:
#   NAME RESULT val <hard val %> test <hard test %> ckpt <file> | <options>
# A finished run is skipped, so the script can be stopped (Ctrl+C) and restarted.
# EPOCHS=... changes the length, RECIPE="..." adds options to every phase-2 run.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OUTD=python/out/sweep
mkdir -p "$OUTD"
TEACHER=python/out/l02_teacher.pt
M01=python/out/float_best_w2.pt
COMMON="--device cuda --half bf16 --cosine --print-every 5"

run() {
  name=$1; shift
  if grep -q "^$name RESULT" "$OUTD/summary.txt" 2>/dev/null; then echo "skip $name (done)"; return; fi
  echo "=== $name: $*"
  $PY python/l02_lgn.py train $COMMON --ckpt "$OUTD/$name.pt" "$@" 2>&1 | tee "$OUTD/$name.log"
  r=$(grep RESULT "$OUTD/$name.log" | tail -1)
  [ -n "$r" ] && echo "$name $r | $*" >> "$OUTD/summary.txt"
}

phase0() {
  [ -f $TEACHER ] && { echo "skip teacher ($TEACHER exists)"; return; }
  $PY python/l02_teacher.py --device cuda --epochs ${EPOCHS:-100} 2>&1 | tee "$OUTD/teacher.log"
}

phase1() {
  E=${EPOCHS:-60}
  B="--epochs $E --k 64 128 256 --head 2048 1024"
  K="--teacher $TEACHER"
  run p1_raw            $B
  run p1_light          $B --param light
  run p1_res2           $B --res 2
  run p1_kdm01          $B --teacher $M01
  run p1_kd             $B $K
  run p1_kdx            $B $K --kd-extra 1.0
  run p1_kdx_res2       $B $K --kd-extra 1.0 --res 2
  run p1_kdx_gumbel     $B $K --kd-extra 1.0 --sampling gumbel --res 1
  run p1_kdx_cand4      $B $K --kd-extra 1.0 --cand-conv 4 --cand-head 4
  run p1_kdx_light      $B $K --kd-extra 1.0 --param light
}

phase2() {
  E=${EPOCHS:-100}
  R="--epochs $E --teacher $TEACHER --kd-extra 1.0 ${RECIPE:-}"
  run p2_k128           $R --k 128 256 512 --head 2048 1024
  run p2_k256           $R --k 256 512 1024 --head 2048 1024 --ckpt-blocks
  run p2_k256_share4    $R --k 256 512 1024 --head 2048 1024 --share 4 --ckpt-blocks
  run p2_k128_h4k       $R --k 128 256 512 --head 4096 2048
  run p2_k128_t15       $R --k 128 256 512 --head 2048 1024 --t 15
  run p2_k512_share8    $R --k 512 1024 2048 --head 2048 1024 --share 8 --ckpt-blocks --bs 64
}

case "${1:-1}" in
  0) phase0 ;;
  1) phase1 ;;
  2) phase2 ;;
  all) phase0; phase1; phase2 ;;
  *) echo "usage: $0 0|1|2|all"; exit 1 ;;
esac
echo "--- summary ($OUTD/summary.txt)"
cat "$OUTD/summary.txt" 2>/dev/null
