# W4A8 quantization-aware training (experiment, fake quantization)

Weights int4, activations uint8, same network as the INT8 baseline (width_mult = 2, 24,496 weights). Script: `python/qat_w4a8.py`. This is **QAT only**: the forward pass rounds weights and activations to their integer grids but computes in float32. There is no int4 golden model, no `.mem` export and no spec change yet.

Run on 01/12/2026, CPU only (2 threads), PyTorch 2.15.0, Brevitas 0.13.4. CIFAR-10 python batches downloaded from a GitHub mirror, all 7 files checked against the official MD5 sums used by torchvision; the 37 test images in `tb/vectors` match this copy pixel for pixel. Because `python/out/` is not in the repository, the float and INT8 checkpoints were retrained here with the unchanged repository scripts, so the INT8 numbers below are this run's, not the 29/11 run's.

## Main result (same 4,000 test images, same evaluation code)

| Metric | INT8 baseline (W8A8) | W4A8 (E1, same recipe as INT8) | W4A8 (E2, selected by validation) |
|---|---|---|---|
| Test accuracy | 81.40% | 81.03% | 80.92% |
| Validation accuracy (best epoch) | 82.60% | 81.75% | 82.10% |
| Test loss | 0.4766 | 0.4927 | 0.4873 |
| Weight precision | INT8 [-127, 127] | INT4 [-8, 7] | INT4 [-8, 7] |
| Activation precision | UINT8 | UINT8 | UINT8 |
| Number of parameters | 24,496 weights + 116 biases | same | same |
| Weight storage | 195,968 bits | 97,984 bits | 97,984 bits |
| Per-class (cat / dog / deer / horse) | 77.6 / 72.8 / 88.1 / 87.1% | 70.3 / 80.4 / 87.0 / 86.4% | 70.5 / 80.7 / 87.1 / 85.4% |

Reference points from the same run: float (M01 recipe, retrained) 81.48%; INT8 golden model `golden.py` with the committed `rtl/mem` files 81.65% (3266/4000, re-run 01/12, same as the 29/11 report).

**Conclusion:** going from INT8 to INT4 weights costs about 0.1 to 1.0 accuracy points on this network. The standard error of a 4,000-image accuracy near 81% is about 0.6 points, so the W4A8 runs and the INT8 baseline are not clearly separable; the cost of W4 is small.

## All W4A8 runs

All runs: init from the folded float checkpoint, seed 2027, batch 128, Adam, cosine schedule, augmentation and uint8 input grid as in `qat.py`. Selection is by validation accuracy (the test set is only reported).

| Run | Weight scale | Int4 range | Epochs | LR | Val (best) | Test | Best epoch |
|---|---|---|---|---|---|---|---|
| E1 | max\|w\|/8 every step (as INT8) | [-8, 7] | 20 | 3e-4 | 81.75% | 81.03% | 16 |
| **E2** | learned (LSQ-style) | [-8, 7] | 20 | 3e-4 | **82.10%** | 80.92% | 20 |
| E3 | max\|w\|/8 | [-7, 7] | 20 | 3e-4 | 81.60% | 80.35% | 13 |
| E4 | learned | [-8, 7] | 60 | 3e-4 | 81.60% | 81.23% | 45 |
| E5 | learned | [-8, 7] | 20 | 1e-3 | 81.70% | 81.33% | 20 |

Observations:
- The techniques recommended for 4-bit QAT in the literature (learned step size as in LSQ, longer training, higher learning rate) did not give a clear gain on this small network: all runs are within about 1 point.
- The symmetric range [-7, 7] (E3) was the lowest on test (80.35%), consistent with losing one of the 16 levels.
- The cat/dog split moves a lot between runs (cat 70 to 75%, dog 73 to 81%) while the total stays near 81%: this pair remains the main error source.

## Quantizer configuration and check

| Item | Setting |
|---|---|
| Conv weights | signed int4, per output channel (16 / 32 / 64 scales), zero-point 0, range [-8, 7] (`narrow_range = False`) |
| fc weights | signed int4, one per-tensor scale (spec v3), zero-point 0, range [-8, 7] |
| Activations | `Uint8ActPerTensorFloat` (unchanged from INT8): uint8 [0, 255], per-tensor learned scale, zero-point 0 |
| Bias, accumulator | float in QAT; int32 only in a future integer pipeline |
| Quantizer definition | the INT8 Brevitas injectors with `bit_width = 4` and `narrow_range = False`; `--scale learned` adds `scaling_impl_type = PARAMETER_FROM_STATS` |

`verify_quantizers` in `qat_w4a8.py` runs after every training and asserts, from the quantized tensors themselves: bit width 4 and signed; zero-point 0; integer values inside the range; dequantized value = integer x scale; number of scales (per channel for conv, 1 for fc); activation outputs on the integer grid of their scale (max error about 1e-5) and inside [0, 255]. All asserts passed for E1 to E5. It was also checked to fail on a wrong configuration ([-8, 7] weights checked as [-7, 7], an INT8 model passed as W4).

Brevitas behaviour verified before training (not assumed from the parameter names):
- `bit_width = 4, narrow_range = True` gives [-7, 7]; `narrow_range = False` gives [-8, 7] with scale = max|w| / 8, so the largest positive weight is clipped to 7.
- The learned scale is initialised to max|w| / 8 at the first training forward pass, i.e. after the float weights are copied in, and is restored unchanged when a checkpoint is loaded.

Weights in E2 use all 16 levels in every layer; the share of weights at -8 / +7 is 2.8% / 3.7% in conv1, 1.4% / 1.3% in conv2, 0.6% / 0.8% in conv3 and 0.4% / 2.4% in fc.

## Commands

```
python python/data.py
python python/train_float.py --width-mult 2 --epochs 60          # only if python/out/float_best_w2.pt is missing
python python/qat.py --float-ckpt python/out/float_best_w2.pt --epochs 20   # INT8 baseline, only if missing
python python/qat_w4a8.py --float-ckpt python/out/float_best_w2.pt --epochs 20                   # E1
python python/qat_w4a8.py --float-ckpt python/out/float_best_w2.pt --epochs 20 --scale learned   # E2
python python/qat_w4a8.py --eval-only --ckpt python/out/qat_w4a8_best_w2.pt                      # re-evaluate
```

Each run writes the checkpoint, a JSON file (configuration, per-epoch train loss / val loss / val accuracy, test result, quantizer check) and a Markdown report; `--ckpt`, `--result` and `--report` choose the paths.

## Open points

- Fake quantization only. The integer pipeline for int4 weights (golden model, bias and (M, n) export, `.mem` format with 4-bit weights) is not done and needs an approved spec change (spec section 3 still says int8 [-127, 127]).
- Runs were on CPU with one seed. The differences between runs are about the size of the seed-to-seed noise; a second seed per configuration would be needed to rank them.
- The checkpoints of this run are not the team's 29/11 checkpoints; the INT8 baseline was retrained here (fake-quant 81.40% vs 81.62% on 29/11).
- `[-8, 7]` is not symmetric: -8 has no positive counterpart. If the RTL ever negates a weight, use the [-7, 7] variant (E3, about 0.7 points lower in this run).
