#!/usr/bin/env bash
# Z7 recipe steps 2-6 and the side experiments, one block per step (run the blocks you need).
# Usage: bash scripts/z7_steps.sh <step>   with step in: cinic | teacher | kd | augmix | sweep | c10 | seeds | z7l
# CINIC=path to the 4-class extra set (ImageNet part of CINIC-10, e.g. cinic10_imagenet_4cls.npz).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CINIC=${CINIC:-python/out/z7/cinic10_imagenet_4cls.npz}
T4=${T4:-python/out/z7/teacher_r18_c4.pt}                # ResNet-18, 4-class, same split
# get it with: git show origin/l02-clgn:python/out/l02_teacher.pt > python/out/z7/teacher_r18_c4.pt
T10=${T10:-python/out/z7/teacher_wrn16_4_c10.pt}
Z=python/out/z7

case "${1:-}" in
  cinic)    # step 2: + CINIC-10 (val/test duplicates removed and logged)
    $PY python/z7/train.py float --arch z7m --seed 2027 --epochs 100 --cinic "$CINIC"
    $PY python/z7/train.py qat --init $Z/float_z7m_32-64-96_cinic_s2027/best.pt --seed 2027 --cinic "$CINIC" --epochs 40 ;;
  teacher)  # step 3a: 10-class WideResNet-16-4 teacher (4-class val never trains it)
    $PY python/z7/teacher.py --arch wrn --classes 10 --epochs 200 --out "$T10" ;;
  kd)       # step 3b: KD from the 4-class and the 10-class teacher; compare with the tuned no-KD baseline
    $PY python/z7/train.py float --arch z7m --seed 2027 --epochs 150 --teacher "$T4" --run float_z7m_32-64-96_kd4_s2027
    $PY python/z7/train.py float --arch z7m --seed 2027 --epochs 150 --teacher "$T10" --run float_z7m_32-64-96_kd10_s2027
    for k in kd4 kd10; do $PY python/z7/train.py qat --init $Z/float_z7m_32-64-96_${k}_s2027/best.pt --seed 2027; done ;;
  augmix)   # step 5: light AugMix on 30% of each batch (keep only if clean test drops <= 0.3 points)
    $PY python/z7/train.py float --arch z7m --seed 2027 --epochs 150 --augmix 0.3
    $PY python/z7/train.py qat --init $Z/float_z7m_32-64-96_am0.3_s2027/best.pt --seed 2027 --augmix 0.3 ;;
  sweep)    # width sweep (priority list of the task), seed 2027
    for w in "24 48 64" "32 64 64" "48 96 128"; do
      $PY python/z7/train.py float --arch z7m --widths $w --seed 2027 --epochs 150
      r=float_z7m_${w// /-}_s2027
      $PY python/z7/train.py qat --init $Z/$r/best.pt --seed 2027
    done ;;
  c10)      # side experiment: train on 10 classes, deploy the 4 animal outputs
    $PY python/z7/train.py float --arch z7m --classes 10 --seed 2027 --epochs 150
    $PY python/z7/train.py qat --init $Z/float_z7m_32-64-96_c10_s2027/best.pt --seed 2027 ;;
  seeds)    # step 6: 3 seeds of the final recipe; WIDTHS picks the config, EXTRA = options shared by
            # both stages (--cinic FILE, --teacher FILE, --augmix P); float-only options go in FEXTRA
    W=${WIDTHS:-32 64 96}; t=${W// /-}; EXTRA=${EXTRA:-}
    for s in 2027 2028 2029; do
      $PY python/z7/train.py float --arch z7m --widths $W --seed $s --epochs 150 $EXTRA ${FEXTRA:-} --run final_float_${t}_s$s
      $PY python/z7/train.py qat --init $Z/final_float_${t}_s$s/best.pt --seed $s $EXTRA --run final_qat_${t}_s$s
      $PY python/z7/final_test.py --run $Z/final_qat_${t}_s$s
    done
    $PY python/z7/report.py ;;
  z7l)      # optional: Z7-M + residual block (float + fake-quant only; no integer export yet)
    $PY python/z7/train.py float --arch z7l --seed 2027 --epochs 150
    $PY python/z7/train.py qat --init $Z/float_z7l_32-64-96_s2027/best.pt --seed 2027 ;;
  *) echo "usage: $0 cinic|teacher|kd|augmix|sweep|c10|seeds|z7l"; exit 1 ;;
esac
