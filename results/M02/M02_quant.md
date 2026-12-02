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
| 2.6 Verification | `python/verify_m02.py` | 63/63 checks PASS (01/12/2026), see "Verification" below |

## Accuracy (4,000 test images)
| Model | Accuracy |
|---|---|
| Float, width_mult = 2 (M01) | 81.40% |
| Fake-quant (Brevitas) | 81.65% (81.62% printed by `qat.py`) |
| Integer golden model | 81.65% |

The two fake-quant numbers differ by one image (3266 vs 3265 of 4000): `qat.py` evaluates on the training device (GPU), `compare_golden.py` on the CPU. Not re-checked, the QAT checkpoint is not in the repository.

## Requantization parameters (`rtl/mem/quant_params.json`)
| Layer | M range | n range | max relative error of M/2^n | worst-case accumulator max(sum\|w\|*255 + \|b\|) |
|---|---|---|---|---|
| conv1 | 35499 - 63363 | 23 - 26 | 1.09e-05 | 414,075 |
| conv2 | 32801 - 63303 | 23 - 24 | 1.41e-05 | 1,629,439 |
| conv3 | 34888 - 64808 | 24 - 25 | 1.32e-05 | 2,998,729 |
| fc | shared weight scale 0.003468 | - | - | 2,490,869 |

All worst-case accumulators are below 2^31; they are also below 2^22, so every accumulator fits in 23 signed bits (note for M03, the spec still says int32).

## Golden vs fake-quant, per layer
| Layer | Differing activation values |
|---|---|
| conv1 | 15,212 of 57,600,000 (0.0264%) |
| conv2 | 48,780 of 21,632,000 (0.2255%) |
| conv3 | 60,224 of 4,096,000 (1.4703%) |

The differences come from the fixed-point multiplier M/2^n versus the float scale used by fake-quant; the golden model is the reference for the RTL.

## Test vectors (`tb/vectors/`)
20 random test images, 8 strongly saturating test images, 4 images where golden and fake-quant labels differ, 5 smallest logit margins, 13 synthetic images (all 0, all 255, checkerboards, alternating columns, noise, gradients, single colour channel at 255). Over the 50 vectors: conv1 has 1,663 values equal to 255 and 348,636 equal to 0; conv2 578 and 166,072; conv3 89 and 35,361. Each vector includes image, conv1, pool1, conv2, pool2, conv3, pool3, fc logits and label; a read-back check re-runs the golden model from the hex files and matches.

## Verification (M02.6, 01/12/2026)

`python python/verify_m02.py` needs only NumPy (no dataset, no checkpoint). Result: **63 checks, 63 PASS, 0 FAIL**; `--full-python` (pure-Python reference on all 50 vectors) also passes.

| Group | What is checked | Result |
|---|---|---|
| `.mem` files | 15 files; line count, hex width and value range of every file; weights in [-127, 127] (no -128); biases, M and n equal `quant_params.json`; `golden.load_params` reads the same values | PASS |
| (M, n) | M = round(r * 2^n) with the largest n keeping M < 2^16, r = s_in * s_w / s_out; relative error <= 0.5/M; scale chain s_out(k) = s_in(k+1), conv1 s_in = 1/255; fc scale shared by the 4 outputs | PASS |
| Accumulator | worst-case bound recomputed from the `.mem` files equals `acc_bound` and is < 2^31 | PASS |
| Requantization | `golden.requant` vs exact round-half-up with fractions on 4,828 cases: every real (M, n) pair, random and int32-extreme accumulators, exact halves, negatives, saturation above 255, n = 0; 48-bit product without wrap-around | PASS |
| FC / argmax | int32 logits; ties pick the smallest index (4 tie cases) | PASS |
| Overflow guard | an accumulator above 2^31 - 1 in conv1 and in fc raises an assertion instead of wrapping | PASS |
| Integer only | output dtypes (uint8 / int32) and a static scan of `conv3x3`, `requant`, `maxpool2`, `infer` for `/`, float literals and float casts | PASS |
| Independent reference | model rewritten from the spec (shifted slices instead of `sliding_window_view`/`einsum`, floor division instead of `>>`; and a pure-Python integer version) equals `golden.infer` on every layer of 50/50 vectors (pure Python: 7 vectors by default, 50 with `--full-python`) | PASS |
| Vectors | every layer file and fc logits of 50/50 vectors equal `golden.infer`; label files equal manifest; wire byte order; saturation counts above | PASS |
| Hand check | see criterion 5 | PASS |

The checker itself was tested by injecting faults into a copy of the code: no rounding, round toward zero, argmax picking the last index, clamp at 127, 32-bit product wrap-around, wrong fc flatten order, missing fc bias, and one conv2 weight changed by +1 in `conv2_w.mem`. All 8 were reported as FAIL.

Not re-run on 01/12/2026: `qat.py`, `export.py`, `golden.py` (4,000 images), `compare_golden.py` and `make_vectors.py`. They need CIFAR-10 and `python/out/qat_best_w2.pt`, which are not in the repository (`python/out/` is ignored by git). The accuracy and agreement numbers above are from the run of 29/11/2026.

Spec note (no change made): spec section 3 says to add 2^(n-1) before the shift; for n = 0 this is not an integer. `golden.py` and `export.py` add 0 when n = 0. No layer uses n = 0 (n is 23..26), so the result is not affected. A clarification in the spec needs owner approval.

## Success criteria
| # | Criterion | Target | Result |
|---|---|---|---|
| 1 | Golden int8 accuracy | drop <= 2 points vs float | PASS (run 29/11): 81.65% vs 81.40%. Re-run pending: needs CIFAR-10 + checkpoint |
| 2 | Label agreement golden vs fake-quant | >= 99.5% | PASS (run 29/11): 99.90%. Re-run pending: needs CIFAR-10 + checkpoint |
| 3 | Golden uses integer operations only | no float in inference path | PASS: dtype asserts in `golden.infer` + static scan in `verify_m02.py` |
| 4 | 50 test vectors with every layer output | yes | PASS: 451 files, 50/50 re-derived from `rtl/mem` and checked against an independent reference (01/12) |
| 5 | One conv1 point checked by hand against golden | owner confirms | PENDING: vector 000, channel 3, row 12, col 10: hand 75 = golden 75 = `conv1_000.hex` 75, see [`M02_conv1_hand_check.md`](M02_conv1_hand_check.md). Owner sign-off pending |
