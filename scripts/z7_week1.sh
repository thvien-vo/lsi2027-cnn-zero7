#!/usr/bin/env bash
# Z7 first report: float baseline + LSQ W4A8 of Z7-S and Z7-M, seed 2027, with logs.
# Run from the repository root:  bash scripts/z7_week1.sh
# Every run folder is python/out/z7/<run>/ (train.log, result.json, best.pt; test.log after the test).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
SEED=${SEED:-2027}

$PY python/z7/selftest.py                                   # must end with Z7_SELFTEST_PASS

# 1. float baselines (label smoothing 0.1, cosine one-cycle, flip, shift up to 4 px)
$PY python/z7/train.py float --arch z7s --seed $SEED --epochs 150
$PY python/z7/train.py float --arch z7m --seed $SEED --epochs 150
# same Z7-M with AdamW, to check the float baseline is tuned (keep the better one by val)
$PY python/z7/train.py float --arch z7m --seed $SEED --epochs 150 --opt adamw --lr 3e-3 --wd 0.05 \
    --run float_z7m_32-64-96_adamw_s$SEED

# 2. LSQ QAT W8 / W4A8 / W4A8 / W8, checkpoint chosen by the val accuracy of the exact integer model
$PY python/z7/train.py qat --init python/out/z7/float_z7s_16-32-64_s$SEED/best.pt --seed $SEED --epochs 60
$PY python/z7/train.py qat --init python/out/z7/float_z7m_32-64-96_s$SEED/best.pt --seed $SEED --epochs 60

# 3. open the test set once per final run (integer export, golden check, confusion matrix, vectors)
$PY python/z7/final_test.py --run python/out/z7/qat_z7s_16-32-64_s$SEED
$PY python/z7/final_test.py --run python/out/z7/qat_z7m_32-64-96_s$SEED

# 4. numbers for tasks/Z7_tables_<date>.md
$PY python/z7/report.py
