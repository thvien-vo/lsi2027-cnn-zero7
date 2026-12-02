# lsi2027-cnn-zero7

A small convolutional neural network that classifies 32x32 RGB images into four classes (**cat, dog, deer, horse**), implemented on an **AMD Spartan-7 XC7S25** FPGA (`xc7s25csga225-1`) on the **ZERO7** board, which plugs onto a **Raspberry Pi 5** as a HAT. The Raspberry Pi sends images over SPI and reads back the predicted label and the cycle count.

This repository is an entry for the **30th LSI Design Contest** (Class 1, image classification). Work is in progress: the float network (M01) and the int8 quantization with its bit-exact integer golden model (M02) are done; the convolution RTL (M03) has started.

## Status

| Milestone | Status | Evidence |
|---|---|---|
| M00 – Environment and board bring-up | In progress | toolchain check (`scripts/check_tools.ps1`), `rtl/hello_counter.v` with a cocotb test (`scripts/run_hello.py`); board bring-up not yet in the repository |
| M01 – Dataset and float network | Done | [`results/M01/M01_float.md`](results/M01/M01_float.md) |
| M02 – Quantization and integer golden model | Done; pending: owner sign-off of the hand check, re-run of the 4,000-image numbers | [`results/M02/M02_quant.md`](results/M02/M02_quant.md): golden int8 81.65%, 99.90% label agreement with fake-quant, `verify_m02.py` 63/63 PASS |
| M03 – Convolution RTL | In progress | M03.1: `rtl/line_buffer.v`, `rtl/window3x3.v`, `tb/test_window3x3.py` |
| M04 – Pooling, fully connected layer, SPI and top level | Not started | |
| M05 – Running on the board | Not started | |
| M06 – Place-and-route sweep | Not started | |
| M07 – Resource predictor | Not started | |
| M08 – Architecture co-search | Exploration (L01) | `python/logic_count.py`, `python/gen_logic_tree.py`, `rtl/l01/`: resource estimates for logic-gate networks, coefficients still assumed |
| M09 – Real images and camera | Not started | |
| M10 – Report and demo | Not started | |

## Target

| Item | Value |
|---|---|
| Task | 4-class image classification (CIFAR-10 subset) |
| Input | 32x32x3, uint8 |
| Classes | 0 = cat, 1 = dog, 2 = deer, 3 = horse |
| FPGA | AMD Spartan-7 XC7S25 (~14,600 LUT, ~29,200 FF, 80 DSP48E1, 45 BRAM36) |
| Board / host | ZERO7 + Raspberry Pi 5, SPI link (mode 0), 20 MHz board clock |
| Design flow | Python (training, integer golden model) → Verilog-2001 RTL → Vivado → Raspberry Pi test |

### Baseline network

Spec v2: width_mult = 2 (the width_mult = 1 network with 8/16/32 channels was the M01 starting point). Source of truth: [`spec/system_spec.md`](spec/system_spec.md).

| Layer | Operation | Output |
|---|---|---|
| conv1 | 3x3, 3→16, no padding, ReLU | 30x30x16 |
| pool1 | max 2x2, stride 2 | 15x15x16 |
| conv2 | 3x3, 16→32, ReLU | 13x13x32 |
| pool2 | max 2x2, stride 2 (last row/column dropped) | 6x6x32 |
| conv3 | 3x3, 32→64, ReLU | 4x4x64 |
| pool3 | max 2x2, stride 2 | 2x2x64 |
| fc | 256→4, no ReLU | 4 int32 logits |
| argmax | smallest index on ties | label 0–3 |

24,496 weights (conv + fc). BatchNorm is placed before ReLU during training and folded into the convolution weights and biases for deployment; the input mean and standard deviation are folded into conv1.

### Number format (spec section 3)

- Input uint8 (scale 1/255), weights int8 symmetric in [-127, 127] (per output channel for conv, one shared scale for fc), biases int32, int32 accumulation.
- Requantization after each conv: `y = clamp((acc * M + 2^(n-1)) >> n, 0, 255)`, M uint16 and n per output channel, stored in `rtl/mem/`.
- `python/golden.py` is the bit-exact integer reference for the RTL.

## Repository layout

```
python/       Dataset, model, training, QAT, export, integer golden model, verification
rtl/          Synthesizable Verilog-2001; rtl/mem/ holds the exported int8 weights, biases, M and n
rtl/l01/      Generated logic-tree benchmarks for the L01 resource study
tb/           cocotb testbenches; tb/vectors/ holds 50 golden test vectors (every layer)
scripts/      Vivado Tcl, simulation and helper scripts
results/      Published results, one folder per milestone (results/M01, results/M02, ...)
spec/         System specification (data format, number format, SPI protocol)
reports/      Generated reports and logs (not tracked)
```

## Setup

```
python -m pip install -r requirements.txt
```

Python 3.12 and a CUDA-capable GPU are recommended for training (training runs on CPU too, just slower). The first run downloads CIFAR-10 (about 170 MB) into `python/out/cifar_raw/`. `python/out/` (dataset and checkpoints) is not tracked by git.

RTL simulation uses cocotb with Icarus Verilog; synthesis uses Vivado with part `xc7s25csga225-1` (the contest recommends Vivado 2025.2).

## Running M01 (float baseline)

```
python python/data.py                 # build the 4-class split and print set sizes
python python/model.py                # print layer shapes and the weight count
python python/train_float.py --width-mult 1 --epochs 60
python python/train_float.py --width-mult 2 --epochs 60
python python/eval_float.py --ckpt python/out/float_best.pt --ckpt python/out/float_best_w2.pt
```

- Data: the CIFAR-10 classes cat, dog, deer and horse are relabeled 0–3. The 20,000 training images are split 90/10 (seed 2027) into 18,000 train / 2,000 validation; the 4,000 official test images (1,000 per class) are used only for the final report.
- Training: Adam, cosine learning-rate schedule, 60 epochs, random horizontal flip, 32x32 crop with 4-pixel padding, and a mild brightness change. The checkpoint with the best validation accuracy is kept.
- A 60-epoch run takes about 80 seconds on an RTX 3060 Laptop GPU.
- `eval_float.py` writes `reports/M01_float.md` and the figures; copies of the published results are in `results/M01/`.

## Running M02 (quantization and golden model)

```
python python/qat.py --float-ckpt python/out/float_best_w2.pt --epochs 20   # QAT -> python/out/qat_best_w2.pt
python python/export.py               # int8 weights, int32 biases, (M, n) -> rtl/mem/
python python/golden.py               # integer golden model on the 4,000 test images
python python/compare_golden.py       # golden vs fake-quant, label agreement and per-layer differences
python python/make_vectors.py         # 50 test vectors -> tb/vectors/
python python/verify_m02.py           # M02 verification, NumPy only (no dataset, no checkpoint)
```

`verify_m02.py` checks the `rtl/mem` files, the requantization and argmax rules, the integer-only inference path and all 50 vectors against an independent reference, and writes the conv1 hand check to `results/M02/M02_conv1_hand_check.md`. Add `--full-python` to run the pure-Python reference on all 50 vectors.

## Results: M01 float baseline

Test set, 4,000 images (1,000 per class). Source: [`results/M01/M01_float.md`](results/M01/M01_float.md).

| Model | Weights (conv + fc) | Test accuracy |
|---|---|---|
| width_mult = 1 (8/16/32 channels) | 6,488 | **76.15%** |
| width_mult = 2 (16/32/64 channels, baseline from spec v2) | 24,496 | **81.40%** |

Per-class accuracy:

| Class | width_mult = 1 | width_mult = 2 |
|---|---|---|
| cat | 71.0% | 72.9% |
| dog | 71.6% | 76.5% |
| deer | 81.6% | 89.9% |
| horse | 80.4% | 86.3% |

The most confused pair is cat/dog (331 test images for width_mult = 1).

| width_mult = 1 | width_mult = 2 |
|---|---|
| ![confusion matrix, width 1](results/M01/M01_confusion_w1.png) | ![confusion matrix, width 2](results/M01/M01_confusion_w2.png) |
| ![loss, width 1](results/M01/M01_loss_w1.png) | ![loss, width 2](results/M01/M01_loss_w2.png) |

## Results: M02 int8 quantization

Test set, 4,000 images, width_mult = 2. Source: [`results/M02/M02_quant.md`](results/M02/M02_quant.md).

| Model | Test accuracy |
|---|---|
| Float (M01) | 81.40% |
| Fake-quant (Brevitas QAT) | 81.65% |
| Integer golden model (`golden.py`) | **81.65%** |

Label agreement golden vs fake-quant: 99.90% (3996/4000). The golden model reads exactly the files in `rtl/mem/` and is the reference for the RTL.

## License

MIT, see [LICENSE](LICENSE).
