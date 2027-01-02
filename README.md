# lsi2027-cnn-zero7

A small convolutional neural network that classifies 32x32 RGB images into four classes (**cat, dog, deer, horse**), implemented on an **AMD Spartan-7 XC7S25** FPGA (`xc7s25csga225-1`) on the **ZERO7** board, which plugs onto a **Raspberry Pi 5** as a HAT. The Raspberry Pi sends images over SPI and reads back the predicted label and the cycle count.

This repository is an entry for the **30th LSI Design Contest**. It has two networks: **F0**, an int8 network that runs on the board, and **W1A2-R3**, a more accurate network with 1-bit weights that is verified in simulation and has not run on the board yet. The live camera demo is not done yet.

The board-verified int8 safety tier is also published as a standalone project: https://github.com/thvien-vo/cnn-zero7-rasp5

## Current status

State of 2 January 2027.

| | F0, int8 (safety tier) | W1A2-R3, 1-bit weights (breakthrough tier) |
|---|---|---|
| Status | **runs on the ZERO7 board** | RTL bit-exact in simulation, routed; **not run on the board yet** |
| Test accuracy, 4,000 images | 81.65% (3,266/4,000), measured on the board; 4,000/4,000 labels equal the golden model | 93.67% (3,747/4,000), integer golden model, one training seed |
| Latency, image transfer to label | 2.241 ms on the FPGA at 100 MHz; 2.311 ms round trip on the Raspberry Pi (medians) | about 2.0 ms round trip, mean, estimated (target < 1.5 ms, **missed**) |
| SPI | image 25 MHz, result 12.5 MHz, 0 errors | same protocol, simulated |
| LUT / DSP48E1 / BRAM36 | 6,748 / 29 / 12 | 8,345 / 0 / 37 (target < 35 BRAM36, **missed**) |
| WNS after routing | +1.122 ns at 100 MHz | +0.585 ns at 120 MHz |
| Source | [`results/M05/M05_board.md`](results/M05/M05_board.md) | [`docs/r3.md`](docs/r3.md) |

**W1A2-R4** is the R3 network with the same weights and results on a smaller and faster core: 7,084 LUT, 0 DSP48E1, 32 BRAM36, WNS +0.741 ns at 150 MHz, and a mean latency of about 1.56 ms with SPI at 25 MHz or 1.33 ms at 33.3 MHz (estimates; 33.3 MHz not measured); it is verified in simulation and **not run on the board yet**: [`docs/r4.md`](docs/r4.md).

A third part, **Z7**, is training code only and has no results yet: [`docs/z7_train.md`](docs/z7_train.md).

## Target

| Item | Value |
|---|---|
| Task | 4-class image classification (CIFAR-10 subset) |
| Input | 32x32x3, uint8 |
| Classes | 0 = cat, 1 = dog, 2 = deer, 3 = horse |
| FPGA | AMD Spartan-7 XC7S25 (~14,600 LUT, ~29,200 FF, 80 DSP48E1, 45 BRAM36) |
| Board / host | ZERO7 + Raspberry Pi 5, SPI link (mode 0), 20 MHz board clock |
| Design flow | Python (training, integer golden model) → Verilog-2001 RTL → Vivado → Raspberry Pi test |

### System architecture

<p align="center">
  <img src="results/figures/arch_system.png" alt="System overview: Raspberry Pi 5 and the streaming CNN on the ZERO7 Spartan-7 XC7S25" width="900">
</p>

The Raspberry Pi 5 sends a 32×32 RGB image over SPI; on the FPGA, `cnn_core` streams it through three conv / gather / pool stages and `fc_argmax`, and the label goes back over SPI and to the LEDs.

<p align="center">
  <img src="results/figures/arch_conv.png" alt="One conv3x3 layer: line buffer, 3x3 window, broadcast to 8 DSP48E1 MAC lanes, requantization and output FIFO" width="900">
</p>

Each conv3x3 layer broadcasts one window input at a time to P = 8 DSP48E1 MAC lanes, then requantizes the 25-bit sums to uint8 through a 16-entry output FIFO.

Sources: [`figures/arch_system.tex`](figures/arch_system.tex), [`figures/arch_conv.tex`](figures/arch_conv.tex) and the combined [`figures/architecture.tex`](figures/architecture.tex), which share [`figures/arch_style.tex`](figures/arch_style.tex) (TikZ, built with pdflatex and pdftocairo; build commands at the top of each file).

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
python/       Dataset, model, training and evaluation (PyTorch); integer golden model; r3/ and z7/ for the other networks
rtl/          Synthesizable Verilog-2001; r3/ for W1A2-R3
tb/           cocotb testbenches; r3/ for W1A2-R3 (SystemVerilog, simulation only)
constraints/  Pins and timing constraints of the board
board/        Smoke test of the board
pi/           SPI client and benchmark for the Raspberry Pi
scripts/      Vivado Tcl, simulation and helper scripts
results/      Published results, one folder per module (results/M01, ...)
spec/         System specification (data format, number format, SPI protocol)
docs/         Notes on the networks W1A2-R3 and Z7, with the R3 figures
figures/      TikZ sources of the F0 figures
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

## Running M03 (convolution RTL)

The `conv3x3` block computes P output channels in parallel and reads P weights per cycle from one wide ROM. The packed weight files are derived from the files written by `export.py`; run this after every export:

```
python python/pack_weights.py           # rtl/mem/convL_w.mem -> rtl/mem/convL_w_p{P}.mem, then unpack and compare
python python/pack_weights.py --check   # only verify the existing packed files
```

Packed line `g*K + k` (K = 9 * C_IN) holds the weights of output channels `g*P .. g*P+P-1` at position `k`, lane 0 in the low byte. Generated P values: conv1 1, 2, 4, 8, 16; conv2 and conv3 1, 2, 4, 8, 16, 32.

Simulation of `rtl/conv3x3.v` against the golden vectors (Icarus Verilog, cocotb):

```
python scripts/run_conv3x3.py --layer conv1 --p 8 --nvec 50
```

The test streams the vectors with random idle cycles and output back-pressure, compares every output byte with `tb/vectors/convL_XXX.hex` and every accumulator with `golden.conv3x3`, checks that every accumulator fits in 25-bit signed (spec v4), and reports the cycle count of one image.

## Results: M03 convolution RTL

`rtl/conv3x3.v` computes one 3x3 conv layer with P output channels in parallel (P MAC lanes in DSP48E1, one requant). conv1, conv2 and conv3 are bit-exact with the integer golden model on all 50 test vectors at P = 8, also with random input gaps and output stalls; lint is clean (verible + verilator `-Wall`). Source: [`results/M03/M03_conv.md`](results/M03/M03_conv.md).

| Layer, P = 8 | Cycles per image (simulated) | Vivado OOC, routed at 100 MHz: LUT / FF / BRAM36 / DSP48E1 / WNS |
|---|---|---|
| conv1 | 50,540 | 326 / 502 / 1 / 9 / +3.241 ns |
| conv2 | 97,754 | 798 / 1,444 / 2 / 9 / +1.425 ns |
| conv3 | 36,932 | 1,366 / 2,615 / 8 / 9 / +1.241 ns |
| Total | 185,226 (+ 98,304 for the SPI image transfer) | 2,490 / 4,561 / 11 / 27 |

Cycle formula derived from the RTL: MAC/P + H x W + (H - 2)(W - 2) + P + 8, within 1 cycle of the simulation for all 17 configurations of the P sweep.

```
python scripts/lint_conv3x3.py          # verible + verilator, 18 runs
python scripts/sweep_conv_ooc.py        # Vivado OOC, 17 configurations -> reports/M03_ooc_summary.csv
python scripts/cycles_conv3x3.py        # cycle table from the simulation logs -> reports/M03_cycles.csv
```

## Running M04 (pooling, fully connected layer, SPI, top level)

```
python scripts/pipe_model.py            # cycle prediction of the streaming chain (123,688)
python scripts/run_maxpool.py           # pool1..pool3, 50 vectors each
python scripts/run_fc.py                # fc_argmax, 50 vectors and 21 tie cases
python scripts/run_spi.py               # SPI slave and frame logic
python scripts/run_cnn_core.py [--quick]  # whole chain, 50 images (about 30 min) or 5 + 3 images
python scripts/run_top.py               # top_logic, 10 images through SPI
python scripts/lint_m04.py              # verible + verilator, 18 runs
vivado -mode batch -nojournal -nolog -source scripts/synth_m04.tcl -tclargs <core|stall1|top>
```

## Results: M04 streaming network and top level

The three conv layers, three pooling layers, channel gathering and the fully connected layer run as one valid/ready streaming chain (`rtl/cnn_core.v`), bit-exact with the integer golden model at 7 points of the chain. `rtl/top_zero7.v` adds the SPI slave, a 1024 x 24 image buffer, an MMCM (20 -> 100 MHz), the cycle counter and the LEDs; 10/10 images through SPI give the golden label. Source: [`results/M04/M04_top.md`](results/M04/M04_top.md).

| Quantity | Value | Source |
|---|---|---|
| Compute cycles (first pixel -> label) | 123,702 = 1,237.02 us at 100 MHz (prediction 123,688; conv layers one after another: 185,226) | `results/M04/M04_cycles.csv` |
| `cycles` of spec section 6 (SCLK = clk_sys/4) | 221,983 = 2,219.83 us | `results/M04/M04_cycles.csv` |
| `cnn_core`, routed OOC at 100 MHz | 6,618 LUT (45.33%) / 7,606 FF / 11 BRAM36 / 29 DSP48E1, WNS +1.201 ns | `results/M04/M04_resources_timing.csv` |
| `top_zero7`, routed at 100 MHz | 6,749 LUT (46.23%) / 7,761 FF / 12 BRAM36 / 29 DSP48E1, WNS +0.576 ns | `results/M04/M04_resources_timing.csv` |

<p align="center">
  <img src="results/figures/predictions_grid.png" alt="RTL predictions on 16 test vectors: true / predicted labels" width="634">
</p>

The grid shows 16 of the 50 test vectors (four per true class), each labelled "true / predicted" with the label that the RTL returns through SPI in the top-level simulation (it equals the golden model label for all 16); a red border marks a wrong prediction (2 of 16, images 10 and 11), and the selection is made to show every class and some errors, so it is not an accuracy measurement.

```
IMAGES=$(python scripts/make_readme_figure.py --select) python scripts/run_top.py > reports/sim_top_grid.log 2>&1
python scripts/make_readme_figure.py    # -> results/figures/predictions_grid.png
```

## Results: M05 on the ZERO7 board

The bitstream of `rtl/top_zero7.v` runs on the ZERO7 board at 100 MHz, with the Raspberry Pi 5 sending the test images over SPI (`pi/bench.py`). Over the whole test set there are 0 label mismatches against the integer golden model and 0 protocol errors, at 1 MHz and at the fastest setting tested. The live camera demo is not done yet. Source: [`results/M05/M05_board.md`](results/M05/M05_board.md).

| Quantity | Value | Source |
|---|---|---|
| Labels equal to the golden model (image 25 MHz, result 12.5 MHz) | 4,000/4,000 | `results/M05/M05_bench.csv` |
| Test accuracy on the board (int8, width_mult = 2) | 3,266/4,000 = 81.65% | `results/M05/M05_bench.csv` |
| Round trip seen by the Pi, median / p99 | 2.311 ms / 2.314 ms (image transfer 1.080 ms, wait for done 1.200 ms, result read 0.031 ms) | `results/M05/M05_bench.csv` |
| FPGA cycle counter at 25 MHz, image byte 0 to label, median | 224,128 cycles = 2.241 ms at 100 MHz | `results/M05/M05_bench.csv` |
| SPI speeds without a label mismatch or protocol error (requested) | image frames up to 25 MHz, result frames up to 12.5 MHz; higher speeds not tested | `results/M05/M05_spi_sweep.csv` |
| `top_zero7`, routed at 100 MHz with the board pins | 6,748 LUT (46.22%) / 7,761 FF / 12 BRAM36 / 29 DSP48E1, WNS +1.122 ns | `results/M05/M05_board.md` |

## More networks

Both are additions to the int8 network above, which stays the network verified on the board.

### W1A2-R3

A ResNet with 1-bit weights and 2-bit activations, built on the W1A2-R2 network. It uses no DSP: a convolution is an XNOR and a popcount. Details, limits and commands: [`docs/r3.md`](docs/r3.md).

<p align="center">
  <img src="docs/figures/r3_network.png" alt="W1A2-R3 network: a real 32×32 test image of a cat as a pixel matrix, first layer with 4-bit weights, six residual blocks drawn as volumes from 32×32×48 to 4×4×128, int8 head and label, and the structure of the identity and downsampling blocks" width="900">
</p>

Follow the colored volumes: the image area shrinks from 32×32 to 4×4 while the number of channels grows from 48 to 128. In the two lower diagrams, the skip value (thick violet line) is not added: it selects one of four sets of three thresholds. The input is the cat or dog image with the smallest index in the test set that the integer golden model classifies correctly (CIFAR-10: Krizhevsky, 2009).

<p align="center">
  <img src="docs/figures/r3_system.png" alt="W1A2-R3 system overview: the seven numbered steps of one image through the SPI receiver, image RAM, tile loader, 16 processing elements, weight, threshold and feature memories, head, view sum, stop rule and result" width="900">
</p>

Follow the thick line and the numbers 1 to 7, the way of one image through the FPGA; the loop between steps 3 and 4 is repeated until all layers are done.

1. **SPI receiver:** takes the 3,072 bytes of one 32×32 RGB image from the Raspberry Pi.
2. **Image RAM:** stores the image as 1,024 words of 24 bits, one word per pixel.
3. **Tile loader:** reads the input of a layer for 16 output pixels at a time, and flips or shifts the image for the extra views.
4. **PEs and feature RAM:** the 16 processing elements compute the layer and write the 2-bit activations to the feature RAM, where the next layer reads them.
5. **Head:** sums each of the 128 channels over the 4×4 positions and multiplies the sums by the int8 weights to get four scores.
6. **View sum and stop rule:** adds the scores of the views, and either accepts the label or starts the next view.
7. **Result:** sends the label and the cycle count back over SPI and shows the label on the LEDs.

<p align="center">
  <img src="docs/figures/r3_pe.png" alt="One W1A2-R3 processing element, one of 16: window cache, 72 XNOR products, popcount, accumulator and three comparators, with the weight, threshold and feature memories and a worked example with four products" width="900">
</p>

Read the front layer of the stack from left to right, then the same steps with small numbers in the worked example: 72 products per cycle become one sum and then a 2-bit output, without a DSP.

<p align="center">
  <img src="docs/figures/r3_stop_rule.png" alt="Adaptive view stop rule: one view if the margin is at least 5,000, two views if it is at least 10,000, otherwise four views, with a real test image for each branch and bars for 3,769, 110 and 121 test images" width="900">
</p>

Each color is one branch, from the view to the label and the bar: 3,769 of the 4,000 test images (94.2%) stop after one view, 110 (2.8%) after two, and only 121 (3.0%) need all four views. The examples are not selected by hand: each is the image with the smallest index in its branch, with the margins of the integer golden model; the one with four views, a deer, is classified wrongly (CIFAR-10: Krizhevsky, 2009).

| Quantity | Value | Target |
|---|---|---|
| Test accuracy, 4,000 images, integer golden model, one seed | 93.67% (3,747/4,000) | > 92%, met |
| DSP48E1 / BRAM36 | 0 / 37 | < 60, met / < 35, **missed** |
| LUT, WNS at 120 MHz | 8,345, +0.585 ns | |
| Round trip, mean, estimated from simulation and the SPI times of F0 | about 2.0 ms | < 1.5 ms, **missed** |
| Run on the board | not done | |

The LUT count is from the build of the authors. The WNS is from the build with the constraints of this repository, which has 8,346 LUT. Source: [`docs/r3.md`](docs/r3.md).

The model files and the bitstream are on Hugging Face: https://huggingface.co/thvienvo/lsi2027-w1a2-r3. The script checks their SHA-256:

```
python scripts/fetch_r3_artifacts.py --repo thvienvo/lsi2027-w1a2-r3
```

Figure sources: [`docs/figures/r3_network.tex`](docs/figures/r3_network.tex), [`docs/figures/r3_system.tex`](docs/figures/r3_system.tex), [`docs/figures/r3_pe.tex`](docs/figures/r3_pe.tex) and [`docs/figures/r3_stop_rule.tex`](docs/figures/r3_stop_rule.tex), with the style of the figures above ([`figures/arch_style.tex`](figures/arch_style.tex)), built with [`docs/figures/build.sh`](docs/figures/build.sh).

### Z7

Training code for a larger int8 network with 4-bit middle layers. No results yet. See [`docs/z7_train.md`](docs/z7_train.md).

### Stopped: CLGN

The logic-gate network (CLGN) was an earlier candidate. Work on it has stopped, and W1A2-R3 is used instead. Its code and results stay in the branches `l02-clgn`, `clgn-baseline` and `clgn-k256-ens2` and are not part of `main`.

## Roadmap

- M00 – Environment and board bring-up
- M01 – Dataset and float network (done)
- M02 – Quantization and integer golden model (done: 81.65% on the test set, [`results/M02/M02_quant.md`](results/M02/M02_quant.md))
- M03 – Convolution RTL (done: bit-exact in simulation, 100 MHz in Vivado OOC)
- M04 – Pooling, fully connected layer, SPI and top level (done: bit-exact in simulation, 100 MHz after place and route)
- M05 – Running on the board (F0 done: 4,000/4,000 test images match the golden model; still open: live camera demo, W1A2-R3 on the board)
- M06 – Place-and-route sweep
- M07 – Resource predictor
- M08 – Architecture co-search
- M09 – Real images and camera
- M10 – Report and demo

## Credits

- **Vo Nguyen Thanh Vien**: project lead, integration
- **Nguyen Dinh Tuan Phong**: W1A2-R3, Z7 training code
- **Dang** (GitHub `vipersa007`): W1A2-R2, the network and hardware on which R3 is built

## License

MIT, see [LICENSE](LICENSE).
