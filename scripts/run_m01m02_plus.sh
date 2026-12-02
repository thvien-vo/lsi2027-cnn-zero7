#!/usr/bin/env bash
# M01+/M02+ experiment sweep (python/train_kd.py, python/qat_plus.py), width_mult = 2.
# Every run writes python/out/plus/<name>.json; python/summarize_plus.py builds the tables.
# Usage (repo root):  bash scripts/run_m01m02_plus.sh [JOBS]      JOBS parallel runs (default 1)
set -euo pipefail
cd "$(dirname "$0")/../python"
JOBS=${1:-1}
O=out/plus
mkdir -p $O
T=$O/teacher_w4_s2027.pt
SEEDS="2027 1"

# 0. teacher: float width_mult = 4 (wider network, same recipe)
[ -f $T ] || python train_kd.py --width-mult 4 --epochs 60 --out $T

cmds=()
# 1. M01: float baseline vs float + KD (60 epochs, width_mult = 2)
for s in $SEEDS; do
  cmds+=("python train_kd.py --width-mult 2 --epochs 60 --seed $s --out $O/float_base_s$s.pt")
  cmds+=("python train_kd.py --width-mult 2 --epochs 60 --seed $s --teacher $T --out $O/float_kd_s$s.pt")
done
# 2. M02: QAT from the M01 float checkpoint, 4 weight formats, without and with KD (+dampening for 4 bit)
for s in $SEEDS; do
  for f in int8 int4 pot4 apot4; do
    d=0.1; [ $f = int8 ] && d=0
    cmds+=("python qat_plus.py --wfmt $f --seed $s --tag ${f}_base_s$s")
    cmds+=("python qat_plus.py --wfmt $f --seed $s --teacher $T --damp $d --tag ${f}_kd_s$s")
  done
done
# 3. ablation: KD without dampening (4-bit formats, one seed)
for f in int4 pot4 apot4; do
  cmds+=("python qat_plus.py --wfmt $f --seed 2027 --teacher $T --tag ${f}_kdnodamp_s2027")
done
printf '%s\n' "${cmds[@]}" | OMP_NUM_THREADS=$((2 / JOBS > 0 ? 2 / JOBS : 1)) xargs -P "$JOBS" -I{} bash -c '{} > /dev/null 2>&1 || echo "FAILED: {}"'

# 4. full pipeline: QAT from the KD float student of the same seed + KD during QAT
for s in $SEEDS; do
  for f in int8 int4 pot4 apot4; do
    d=0.1; [ $f = int8 ] && d=0
    python qat_plus.py --float-ckpt $O/float_kd_s$s.pt --wfmt $f --seed $s --teacher $T --damp $d \
        --tag ${f}_full_s$s > /dev/null 2>&1 || echo "FAILED full $f $s"
  done
done
python summarize_plus.py
