# M01+/M02+ - Better training (KD) and 4-bit weight formats (INT4, PoT4, APoT4)

Network: Cnn4 width_mult = 2 (24,496 weights, spec v2). Everything is measured on the 4,000
test images; checkpoints are chosen by validation accuracy. Each number is the **integer golden
model** (`golden.infer`, int32 accumulation, (M, n) requantization) on the exported `.mem`
files, mean ± std over 2 training seeds (2027 and 1). The standard error of a single
4,000-image accuracy near 82 % is about 0.6 points, so differences below ~0.5 points are noise.

Scripts: `python/train_kd.py` (M01+), `python/qat_plus.py` (M02+), `scripts/run_m01m02_plus.sh`
(whole sweep), `python/summarize_plus.py` (tables). Run on CPU (2 threads), PyTorch 2.15.0.
`rtl/mem`, `golden.py`, `qat.py` and `export.py` are not changed.

## 1. Main result

| Pipeline | Weights | Integer golden test | vs current INT8 |
|---|---|---|---|
| Current M02 (Brevitas QAT, `rtl/mem`, 1 seed) | INT8 | 81.65 % | - |
| QAT baseline re-implemented here (LSQ) | INT8 | 81.26 % ± 0.19 | -0.4 |
| **KD float + KD QAT (full pipeline)** | **INT8** | **82.49 % ± 0.14** | **+0.8** |
| **KD float + KD QAT** | **INT4** [-8, 7] | **82.27 % ± 0.38** | **+0.6, half the weight memory** |
| KD float + KD QAT | APoT4 (2 shifts + 1 add) | 82.10 % ± 0.15 | +0.5, no multiplier |
| KD float + KD QAT + dampening | PoT4 (1 shift) | 80.60 % ± 0.23 | -1.1, no multiplier |

- The 4-bit INT4 and APoT4 networks trained with the full pipeline are **more accurate than the
  current INT8 network** while storing 97,984 instead of 195,968 weight bits.
- Golden vs fake-quant label agreement is >= 99.6 % in every run (M02 criterion: >= 99.5 %).

## 2. What was tried and where it comes from

| Technique | Applied to | Source |
|---|---|---|
| Knowledge distillation from a wider teacher (width_mult = 4, 95,072 weights, float test 85.17 %), `alpha = 0.7`, `T = 4` | M01 float training and M02 QAT | Hinton et al. 2015, [arXiv:1503.02531](https://arxiv.org/abs/1503.02531); He et al., Bag of Tricks, CVPR 2019, [arXiv:1812.01187](https://arxiv.org/abs/1812.01187) |
| QAT with a full-precision teacher | M02 | Zhao & Zhao, SQAKD, AISTATS 2024, [arXiv:2403.11106](https://arxiv.org/abs/2403.11106); Rehman et al., ACML 2025, [arXiv:2509.20854](https://arxiv.org/abs/2509.20854) |
| Learned step size (weights per channel, fc per tensor, activations per tensor) | M02 | Esser et al., LSQ, ICLR 2020, [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) |
| Oscillation dampening, `lambda` ramped 0 -> 0.1 | M02, 4-bit formats | Nagel et al., ICML 2022, [arXiv:2203.11086](https://arxiv.org/abs/2203.11086) |
| PoT4 weights {0, ±1, ±2, ..., ±64}: one shift per weight | M02 | Przewlocka-Rus et al. 2022, [arXiv:2203.05025](https://arxiv.org/abs/2203.05025); FPGA shift-PE: Saha et al., PoTAcc 2026, [arXiv:2605.06082](https://arxiv.org/abs/2605.06082) |
| APoT4 weights {0, ±1, ±4, ±8, ±9, ±12, ±16, ±24}: two shifts + one add | M02 | Li, Dong, Wang, APoT, ICLR 2020, [arXiv:1909.13144](https://arxiv.org/abs/1909.13144) |

All weight formats store integers that fit in int8, so the golden model and the `.mem` format
stay as they are; only the value set changes (4-bit code: 1 sign bit + 3 bits).

## 3. M01: float network

| Recipe (60 epochs, same augmentation and schedule) | Test | Val |
|---|---|---|
| Baseline (`train_float.py` recipe) | 81.62 % ± 1.05 | 82.50 % ± 0.15 |
| **+ KD from the width_mult = 4 teacher** | **82.61 % ± 0.29** | 82.88 % ± 0.82 |

KD gives about +1.0 point and a smaller seed-to-seed spread.

## 4. M02: effect of each technique (integer golden test)

QAT starts from the baseline float checkpoint `float_best_w2.pt` unless "full" (KD float of the
same seed). 20 epochs, Adam 3e-4, cosine, batch 128.

| Format | QAT | + KD (+ dampening for 4 bit) | Full pipeline |
|---|---|---|---|
| INT8 | 81.26 % ± 0.19 | 81.40 % ± 0.15 | **82.49 % ± 0.14** |
| INT4 | 80.91 % ± 0.11 | 81.11 % ± 0.11 | **82.27 % ± 0.38** |
| PoT4 | 78.96 % ± 0.54 | 80.11 % ± 0.24 | 80.60 % ± 0.23 |
| APoT4 | 80.95 % ± 0.15 | 80.73 % ± 0.22 | **82.10 % ± 0.15** |

Dampening ablation (seed 2027, QAT + KD):

| Format | without dampening | with dampening |
|---|---|---|
| INT4 | 81.35 % | 81.23 % |
| PoT4 | 79.10 % | **80.35 %** |
| APoT4 | 81.05 % | 80.95 % |

Observations:
- Most of the gain comes from the **better float starting point (M01 KD)**; KD during QAT
  alone adds only ~0.1-0.2 points for INT8 / INT4.
- PoT4 is the format that profits from KD (+1.2) and from oscillation dampening (+1.25): its
  grid is coarse at large magnitudes, so weights flip between distant levels, which is the case
  dampening targets. For INT4 / APoT4 dampening does not help (within noise).
- PoT4 still loses about 1.9 points vs INT8; APoT4 recovers almost all of it (-0.4) with one
  extra shift and add.

## 5. Hardware view (per weight, for M03)

| Format | Weight bits | Operation per weight | Weight storage (24,496 weights) |
|---|---|---|---|
| INT8 | 8 | 8x8 multiply (DSP48E1) | 195,968 bits |
| INT4 | 4 | 4x8 multiply | 97,984 bits |
| APoT4 | 4 | 2 shifts + 1 add | 97,984 bits |
| PoT4 | 4 | 1 shift (Hernandez Morales et al. 2026, [arXiv:2604.16113](https://arxiv.org/abs/2604.16113): a variable signed shift needs 1.5x fewer LUTs than a multiplier) | 97,984 bits |

## 6. Recommendation

1. Adopt the M01 KD recipe for the float network (+1 point, no hardware change).
2. For INT8 hardware: export `int8_full` (82.49 %).
3. If memory or DSPs are tight: **INT4 full** (82.27 %) or **APoT4 full** (82.10 %, multiplier
   free). Both need a spec change (section 3 says int8 [-127, 127]); the `.mem` format is unchanged.
4. PoT4 only if LUTs are the binding constraint and -1.9 points are acceptable.

## 7. Known issue found

`golden.load_params(mem_dir)` reads `quant_params.json` from `mem_dir` but the `.mem` files
from the module-level `golden.MEM` (`rtl/mem`), because `_read_mem` ignores `mem_dir`.
`qat_plus.py` works around it (it points `golden.MEM` at its own directory while loading);
fixing `_read_mem` to take `mem_dir` is a one-line change left to the owner.

## 8. Reproduce

```
python python/data.py
bash scripts/run_m01m02_plus.sh 2          # teacher, M01 and M02 sweeps, 2 runs in parallel
python python/summarize_plus.py            # -> python/out/plus/summary.md
```

Single runs:
```
python python/train_kd.py --width-mult 4 --epochs 60 --out python/out/plus/teacher_w4_s2027.pt
python python/train_kd.py --width-mult 2 --epochs 60 --teacher python/out/plus/teacher_w4_s2027.pt \
    --out python/out/plus/float_kd_s2027.pt
python python/qat_plus.py --float-ckpt python/out/plus/float_kd_s2027.pt --wfmt int4 \
    --teacher python/out/plus/teacher_w4_s2027.pt --damp 0.1 --tag int4_full_s2027
```
Each QAT run writes `python/out/plus/qat_<tag>.pt`, `qat_<tag>.json` and the integer export
`mem_<tag>/` (same files as `rtl/mem`); copying a `mem_<tag>/` into `rtl/mem` is the owner's
decision.
