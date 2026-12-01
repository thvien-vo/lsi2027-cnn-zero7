# lsi2027-cnn-zero7

A small convolutional neural network that classifies 32x32 RGB images into four classes (**cat, dog, deer, horse**), implemented on an **AMD Spartan-7 XC7S25** FPGA (`xc7s25csga225-1`) on the **ZERO7** board, which plugs onto a **Raspberry Pi 5** as a HAT. The Raspberry Pi sends images over SPI and reads back the predicted label and the cycle count.

This repository is an entry for the **30th LSI Design Contest**. Work is in progress; the float baseline (M01) is done, quantization and RTL come next.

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

| Layer | Operation | Output |
|---|---|---|
| conv1 | 3x3, 3→8, no padding, ReLU | 30x30x8 |
| pool1 | max 2x2, stride 2 | 15x15x8 |
| conv2 | 3x3, 8→16, ReLU | 13x13x16 |
| pool2 | max 2x2, stride 2 | 6x6x16 |
| conv3 | 3x3, 16→32, ReLU | 4x4x32 |
| pool3 | max 2x2, stride 2 | 2x2x32 |
| fc | 128→4 | 4 logits |

6,488 weights (conv + fc). BatchNorm is placed before ReLU during training so it can be folded into the convolution weights and biases for deployment.

## Repository layout

```
python/       Dataset, model, training and evaluation (PyTorch); integer golden model (planned)
rtl/          Synthesizable Verilog-2001
tb/           cocotb testbenches
scripts/      Vivado Tcl, simulation and helper scripts
results/      Published results, one folder per module (results/M01, results/M02, ...)
spec/         System specification (data format, number format, SPI protocol)
reports/      Generated reports and logs (not tracked)
```

## Setup

```
python -m pip install -r requirements.txt
```

Python 3.12 and a CUDA-capable GPU are recommended for training (training runs on CPU too, just slower). The first run downloads CIFAR-10 (about 170 MB) into `python/out/cifar_raw/`.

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

## Results: M01 float baseline

Test set, 4,000 images (1,000 per class). Source: [`results/M01/M01_float.md`](results/M01/M01_float.md).

| Model | Weights (conv + fc) | Test accuracy |
|---|---|---|
| width_mult = 1 (spec network) | 6,488 | **76.15%** |
| width_mult = 2 (16/32/64 channels) | 24,496 | 81.40% |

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

## Experiment: M02.2 W4A8 QAT (int4 weights, uint8 activations)

Fake-quantization only (float arithmetic on rounded values); no int4 golden model, `.mem` export or spec change yet. Script: `python/qat_w4a8.py`. Source: [`results/M02/M02_w4a8_qat.md`](results/M02/M02_w4a8_qat.md), per-run reports and JSON logs in [`results/M02/w4a8/`](results/M02/w4a8/).

```
python python/qat_w4a8.py --float-ckpt python/out/float_best_w2.pt --epochs 20                   # E1
python python/qat_w4a8.py --float-ckpt python/out/float_best_w2.pt --epochs 20 --scale learned   # E2
```

Test set, 4,000 images, width_mult = 2 (single seed, CPU run of 01/12/2026):

| Model | Weight storage | Test accuracy |
|---|---|---|
| INT8 baseline (W8A8) | 195,968 bits | 81.40% |
| W4A8, same recipe (E1) | 97,984 bits | 81.03% |
| W4A8, learned scale, selected by validation (E2) | 97,984 bits | 80.92% |

Halving the weight bits costs about 0.1 to 1.0 points here, which is within the roughly 0.6-point standard error of a 4,000-image test set.

## Roadmap

- M00 – Environment and board bring-up
- M01 – Dataset and float network (done)
- M02 – Quantization and integer golden model
- M03 – Convolution RTL
- M04 – Pooling, fully connected layer, SPI and top level
- M05 – Running on the board
- M06 – Place-and-route sweep
- M07 – Resource predictor
- M08 – Architecture co-search
- M09 – Real images and camera
- M10 – Report and demo

## License

MIT, see [LICENSE](LICENSE).
