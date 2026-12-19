# Z7: larger int8 CNN with W4A8 middle layers (training only)

Training, integer export and golden model for the Z7 networks. No RTL here.
Everything writes to `python/out/z7/<run>/` (git-ignored): `train.log`, `config.json`,
`history.json`, `best.pt`, `result.json`, and after the test `test.log`, `test_result.json`,
`export/` (M02-style `.mem` files) and `vectors/` (50 test vectors).

| Config | Layers | Weight bits | MACs |
|---|---|---|---|
| Z7-S | F0 layout: 3->16->32->64 valid, fc 256->4 | 103,808 | 1,463,488 |
| Z7-M | 3->32->64->96 same, fc 1536->4 | 350,976 | 9,148,416 |
| Z7-L | Z7-M + residual 64->64 at 8x8 (float + fake-quant only) | 645,888 | 13,867,008 |

Quantization: conv1 W8, conv2 W4, conv3 W4 (per output channel), fc W8 (one shared scale),
activations uint8 after ReLU, int32 bias, requantization `(acc*M + 2^(n-1)) >> n` as in M02.
Weight ranges are symmetric (-127..127, -7..7); `--full-range` allows -128 / -8.
All configs must stay under 0.9 Mbit of weights (checked before training).

## Data
- Same 4-class split as M01 (`python/data.py`, seed 2027): train 18,000, val 2,000, test 4,000.
- Model selection uses val only. `final_test.py` is the only script that evaluates the test set
  and it refuses to run twice on a run (`--force` reopens and is logged).
- `--cinic FILE`: extra 4-class images (ImageNet part of CINIC-10). Exact and near duplicates
  of the CIFAR val and test images are removed and the counts are logged.
- `--classes 10`: train on all CIFAR-10 classes except the 4-class val images; the deployed
  network keeps the 4 animal outputs of fc.

## Commands
```bash
python3 python/z7/selftest.py                     # Z7_SELFTEST_PASS (CPU, ~30 s, synthetic data)
bash scripts/z7_week1.sh                          # float + LSQ W4A8 of Z7-S and Z7-M, test, report
bash scripts/z7_steps.sh cinic|teacher|kd|augmix|sweep|c10|seeds|z7l
python3 python/z7/report.py                       # tasks/Z7_tables_<date>.md (git-ignored)
python3 python/z7/webcam.py --root PHOTOS --eval-run python/out/z7/<qat run>
```

## Files
- `models.py`: float model, LSQ quantized model (BN folded first), size counter
- `z7data.py`: splits, 10-class split, extra data with duplicate removal
- `augment.py`: flip, shift, light AugMix
- `teacher.py`: ResNet-18 (L02 teacher format) and WideResNet teachers
- `train.py`: `float` and `qat` stages
- `intmodel.py`: integer export, numpy golden model, PyTorch integer model
- `final_test.py`: one-time test, bit-exact check golden vs PyTorch integer model on every
  layer, confusion matrix, accumulator widths, 50 test vectors
- `report.py`, `webcam.py`, `selftest.py`
