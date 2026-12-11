# M02 - Quantization and integer golden model

Network: baseline width_mult = 2 (channels 16/32/64, 24,496 weights, spec v2). fc weights use one shared per-tensor scale (spec v3); conv weights are per output channel.

## Pipeline
| Step | Script | Result |
|---|---|---|
| 2.1 QAT (Brevitas, int8 weights, uint8 activations, 20 epochs from `float_best_w2.pt`) | `python/qat.py` | best epoch 13, val 81.95%, fake-quant test accuracy 81.62% |
| 2.2 Export | `python/export.py` | 15 files in `rtl/mem/` (`*_w.mem`, `*_b.mem`, `*_m.mem`, `*_n.mem`, `quant_params.json`) |
| 2.3 Integer golden model | `python/golden.py` | test accuracy 81.65% (3266/4000) |
| 2.4 Golden vs fake-quant | `python/compare_golden.py` | label agreement 99.90% (3996/4000) |
| 2.5 Test vectors | `python/make_vectors.py` | 50 vectors, 451 files in `tb/vectors/` |

## Accuracy (4,000 test images)
| Model | Accuracy |
|---|---|
| Float, width_mult = 2 (M01) | 81.40% |
| Fake-quant (Brevitas) | 81.65% (81.62% printed by `qat.py`) |
| Integer golden model | 81.65% |

## Longer training (December 2026): same network and RTL, new weights
Float 150 epochs (`python/train_float.py --width-mult 2 --epochs 150 --tag _w2_long`), then QAT
30 epochs (`python/qat.py --float-ckpt python/out/float_best_w2_long.pt --epochs 30 --out
python/out/qat_best_w2_long.pt`), exported with `python/export.py`, `python/pack_weights.py`,
`python/make_vectors.py --ckpt python/out/qat_best_w2_long.pt`. One seed (2027).

| Run (4,000 test images) | Float | Fake-quant | Integer golden |
|---|---|---|---|
| Deployed before (M01 60 epochs + QAT 20) | 81.40% | 81.65% | 81.65% |
| **Long (150 + 30 epochs)** | 82.88% | 83.45% | **83.40%** (golden = fake-quant labels on 99.83%) |
| Long + distillation from the L02 ResNet-18 teacher (93.6%), alpha 0.9, T 4 | 82.40% | 82.42% | |

The ResNet-18 teacher did not help this small network (the gap between a 93.6% teacher and a
6,488-weight student is large); the gain comes from the longer schedule. `rtl/mem` and
`tb/vectors` now hold the long-trained network; `scripts/run_cnn_core.py`: 50 images bit-exact at
all 7 points, with and without stalls.

## Requantization parameters (`rtl/mem/quant_params.json`)
| Layer | M range | n range | max relative error of M/2^n | accumulator bound (< 2^31) |
|---|---|---|---|---|
| conv1 | 35499 - 63363 | 23 - 26 | 1.09e-05 | 414,075 |
| conv2 | 32801 - 63303 | 23 - 24 | 1.41e-05 | 1,629,439 |
| conv3 | 34888 - 64808 | 24 - 25 | 1.32e-05 | 2,998,729 |
| fc | shared weight scale 0.003468 | - | - | 2,490,869 |

## Golden vs fake-quant, per layer
| Layer | Differing activation values |
|---|---|
| conv1 | 15,212 of 57,600,000 (0.0264%) |
| conv2 | 48,780 of 21,632,000 (0.2255%) |
| conv3 | 60,224 of 4,096,000 (1.4703%) |

The differences come from the fixed-point multiplier M/2^n versus the float scale used by fake-quant; the golden model is the reference for the RTL.

## Test vectors (`tb/vectors/`)
20 random test images, 8 strongly saturating test images, 4 images where golden and fake-quant labels differ, 5 smallest logit margins, 13 synthetic images (all 0, all 255, checkerboards, alternating columns, noise, gradients, single colour channel at 255). Over the 50 vectors: conv1 has 1,663 values equal to 255 and 348,636 equal to 0; conv2 578 and 166,072; conv3 89 and 35,361. Each vector includes image, conv1, pool1, conv2, pool2, conv3, pool3, fc logits and label; a read-back check re-runs the golden model from the hex files and matches.

## Success criteria
| # | Criterion | Target | Result |
|---|---|---|---|
| 1 | Golden int8 accuracy | drop <= 2 points vs float | PASS: 81.65% vs 81.40% |
| 2 | Label agreement golden vs fake-quant | >= 99.5% | PASS: 99.90% |
| 3 | Golden uses integer operations only | no float in inference path | PASS: dtype asserts in `golden.infer` |
| 4 | 50 test vectors with every layer output | yes | PASS: 451 files |
| 5 | One conv1 point checked by hand against golden | owner confirms | PENDING owner confirmation |
