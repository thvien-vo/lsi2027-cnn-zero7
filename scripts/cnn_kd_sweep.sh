#!/bin/bash
# Directions 2 and 3 on the PC GPU (run from the repo root, after python/out/l02_teacher.pt exists):
#   bash scripts/cnn_kd_sweep.sh 2     # the M01/M02 int8 CNN (same RTL) retrained with the ResNet-18 teacher
#   bash scripts/cnn_kd_sweep.sh 3     # small CNNs that could replace it: CIFAR ResNet-8/20 and FINN CNV 1/2-bit
#   bash scripts/cnn_kd_sweep.sh all
# Logs: python/out/cnn_kd/*.log; summary lines: python/out/cnn_kd/summary.txt
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python3}
D=python/out/cnn_kd
T=python/out/l02_teacher.pt
mkdir -p "$D"
[ -f "$T" ] || { echo "missing $T (bash scripts/l02_gpu_sweep.sh 0)"; exit 1; }

d2() {
  # control: same long schedule without the teacher, then QAT (separates "longer training" from "teacher")
  $PY python/train_float.py --width-mult 2 --epochs 150 --tag _w2_long 2>&1 | tee $D/d2_float_long.log
  $PY python/qat.py --float-ckpt python/out/float_best_w2_long.pt --epochs 30 \
      --out python/out/qat_best_w2_long.pt 2>&1 | tee $D/d2_qat_long.log
  # distillation in both steps
  $PY python/train_float.py --width-mult 2 --epochs 150 --teacher $T --tag _w2_kd 2>&1 | tee $D/d2_float_kd.log
  $PY python/qat.py --float-ckpt python/out/float_best_w2_kd.pt --epochs 30 --teacher $T \
      --out python/out/qat_best_w2_kd.pt 2>&1 | tee $D/d2_qat_kd.log
  for n in long kd; do
    echo "d2_$n $(grep QAT_DONE $D/d2_qat_$n.log | tail -1)" >> $D/summary.txt
  done
}

d3() {
  $PY python/r3_small_resnet.py --device cuda --epochs 120 --arch r8_w16 r20_w8 r20_w16 2>&1 | tee $D/d3_resnet.log
  $PY python/r3_small_resnet.py --device cuda --epochs 200 \
      --arch cnv_x05_w1a1 cnv_x05_w2a2 cnv_x1_w1a1 cnv_x1_w2a2 2>&1 | tee $D/d3_cnv.log
  grep -h "R3_RESULT" $D/d3_resnet.log $D/d3_cnv.log | sed 's/^/d3 /' >> $D/summary.txt
}

case "${1:-all}" in
  2) d2 ;;
  3) d3 ;;
  all) d2; d3 ;;
  *) echo "usage: $0 2|3|all"; exit 1 ;;
esac
echo "--- $D/summary.txt"
cat $D/summary.txt
