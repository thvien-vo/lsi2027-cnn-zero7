# ZERO7 — CNN reference and CLGN baseline

FPGA image classification for the **30th LSI Design Contest**, targeting the
**ZERO7 / AMD Spartan-7 XC7S25** (`xc7s25csga225-1`). The task is to classify
**32 × 32 RGB images into cat, dog, deer and horse**.

**This branch develops L02: a logic-native CLGN baseline.** It contains the trained
model, independent Python golden model, Python-to-RTL generator, streaming Verilog
core, verification fixtures and archived post-route reports. The complete M04
INT8 CNN foundation from main is also retained as a separate reference.

| Flow | Purpose | Current evidence |
|---|---|---|
| **L02 CLGN — current branch focus** | Boolean logic-tree image classifier | Frozen B0 and KD models, bit-exact core simulation and archived routed core results |
| M01–M04 INT8 CNN — reference | Arithmetic CNN with MAC, requantization, max pooling and FC | Existing golden/RTL/SPI/top simulation and routed reports from main |
| L01 — feasibility reference | Earlier logic-gate experiments | Preserved for reference; not the current CLGN baseline |

The existing `top_logic` / `top_zero7` still instantiate the **INT8** `cnn_core`.
CLGN is currently a separately verified core; CLGN SPI/board deployment is pending.

**Start here:** [CLGN architecture](#clgn-architecture) ·
[Results](#clgn-results) · [Run it](#run-the-clgn-baseline) ·
[Verification](#clgn-verification-and-status) · [Files](#clgn-source-map) ·
[Detailed report](results/CLGN_BASELINE/README.md).

## L02 CLGN baseline

CLGN uses convolutional logic-gate networks inspired by LogicTreeNet. Instead of
the multiply-accumulate convolution in the INT8 reference, each spatial filter
is a small tree of two-input Boolean gates. Training selects the gate functions;
the exported model fixes both gates and connections. A generator translates that
frozen model into synthesizable RTL, which FPGA tools map to LUTs and registers.

This is a **four-class contest adaptation**, not an exact reproduction of a
published ten-class CIFAR-10 model. B0 is the baseline; KD is a separate
teacher–student candidate with the same inference architecture. The teacher is
used only during training and is not part of the FPGA core.

### CLGN architecture

```mermaid
flowchart TD
    A["32 x 32 RGB image, uint8"] --> B["Thermometer encoder: 3 thresholds per color, 9 bits per pixel"]
    B --> C["Four blocks: padded 3x3 logic-tree convolution, then 2x2 OR pooling"]
    C --> D["Flatten 2 x 2 x 512 bits; logic head 8192 -> 4096 -> 2048"]
    D --> E["GroupSum / popcount: 512 votes for each of 4 classes"]
    E --> F["Argmax: class label and four class counts"]
```

| Stage | Operation | Output per image |
|---|---|---|
| Encoder | Compare each R/G/B value with 64, 128 and 192 | 32 × 32 × 9 bits |
| Block 1 | 3×3 logic-tree conv, padding 1, then 2×2 OR pool | 16 × 16 × 16 bits |
| Block 2 | 3×3 logic-tree conv, padding 1, then 2×2 OR pool | 8 × 8 × 64 bits |
| Block 3 | 3×3 logic-tree conv, padding 1, then 2×2 OR pool | 4 × 4 × 256 bits |
| Block 4 | 3×3 logic-tree conv, padding 1, then 2×2 OR pool | 2 × 2 × 512 bits |
| Flatten | Pixel-major order | 2,048 bits |
| Logic head | Three Boolean layers | 8,192 → 4,096 → 2,048 bits |
| Classifier | Four groups of 512 votes, then argmax | Four 10-bit counts and one 2-bit label |

Each convolution tree has eight leaf inputs and seven two-input gates in three
levels. OR pooling combines each 2×2 binary neighborhood. The head is also Boolean
logic, rather than the INT8 reference's arithmetic FC. The final popcount counts
active votes per class; argmax chooses the largest count, using the lowest class
index on a tie. Class order is **0 cat / 1 dog / 2 deer / 3 horse**.

The streaming core accepts a pixel on `in_valid && in_ready` and holds a result
stable while `out_valid && !out_ready`. It supports one frame in flight and a
synchronous active-high reset. See the [model and interface contract](results/CLGN_BASELINE/README.md#model-contract)
for byte/bit packing, padding and count layout.

### CLGN results

Checkpoints are selected using **hard validation accuracy**. Test accuracy below
is on the separate **4,000-image test set**; it is not the RTL fixture pass rate.
The training split uses 18,000 training images and 2,000 validation images.

| Model | Role | Selected epoch / budget | Hard validation | Hard test |
|---|---|---:|---:|---:|
| **B0 CE, tau ≈ 14.142** | **Primary frozen baseline** | 181 / 200 | **60.40%** | **60.000%** |
| CE, tau 20 | Matched control for KD | 75 / 200 | 55.65% | 55.375% |
| KD, tau 20 | Separate teacher–student candidate | 72 / 200 | 60.00% | 60.975% |

KD improves test accuracy by **5.600 percentage points over its matched CE tau20
control**. B0 used a different training protocol and is not that matched control.
These are single-seed results (seed 2027); they do not establish a CLGN accuracy
ceiling or a seed-robust improvement. The earlier 63.125% head/wire-optimized model
is outside this baseline package.

**Archived post-route core results**, Vivado 2022.2, `xc7s25csga225-1`, 100 MHz:

| Core | LUT | FF | DSP | BRAM | Setup WNS | Hold WHS |
|---|---:|---:|---:|---:|---:|---:|
| B0 CE epoch181 | 9,906 | 15,360 | 0 | 0 | +0.899 ns | +0.046 ns |
| KD epoch72 | 8,953 | 13,439 | 0 | 0 | +0.911 ns | +0.074 ns |

LUT use includes distributed memory / SRLs. These are **standalone core OOC
measurements from the archived source runs**, not new measurements after merging
main and not full-board utilization or I/O timing closure. Core simulation gives
a steady period of **1,243 cycles/result** and first-input-to-result latency of
**1,207 cycles** without stalls; SPI transfer time is not included.

Sources: [B0 accuracy](results/CLGN_BASELINE/b0/source_summary.json),
[CE/KD test comparison](results/CLGN_BASELINE/ce_kd_tau20/test_comparison.json),
[B0 route utilization](results/CLGN_BASELINE/b0/archived_ooc/route_util.rpt),
[B0 timing](results/CLGN_BASELINE/b0/archived_ooc/route_timing.rpt),
[KD utilization](results/CLGN_BASELINE/ce_kd_tau20/archived_ooc/route_util.rpt),
[KD timing](results/CLGN_BASELINE/ce_kd_tau20/archived_ooc/route_timing.rpt).

### Run the CLGN baseline

Run commands from the repository root. **No retraining, dataset download, GPU or
teacher is needed to check the bundled inference model.**

| Task | Requirements |
|---|---|
| Describe model, Python golden, generate RTL | Python 3.10+ and NumPy |
| Verify the optional PyTorch checkpoint | Install PyTorch and [restore the weights](models/clgn/README.md) |
| Simulate CLGN RTL | Add Icarus Verilog (`iverilog` and `vvp` on PATH, or `IVERILOG` / `VVP`) |
| Repeat core placement and routing | Vivado 2022.2 with Spartan-7 device support |

```text
python -m pip install numpy
python python/l02_lgn.py describe
python python/l02_golden.py
python python/l02_gen_rtl.py
python scripts/run_lgn_core.py --mutation
python scripts/check_clgn_contracts.py
```

`describe` prints the frozen architecture. `l02_golden.py` produces reference
counts/labels for the bundled fixtures. `l02_gen_rtl.py` writes a generated copy
to `reports/L02/generated/clgn_core.v`; it does not replace the checked-in core.
The RTL runner compares the checked-in B0 core against the independent golden
model; the contract runner also exercises count 512 and argmax ties.

For the optional PyTorch check, [restore the baseline checkpoint](models/clgn/README.md) and run the following command after installing PyTorch.

```text
python python/l02_lgn.py verify
```

All default commands select **B0**. To check the separate KD candidate:

```text
python scripts/clgn.py golden --model models/clgn/kd_scratch_ep72/model.json
python scripts/run_clgn_core.py --model models/clgn/kd_scratch_ep72/model.json --core rtl/l02/variants/kd_scratch_ep72/clgn_core.v --out reports/L02/kd_rtl --mutation
```

Optional Vivado core runs, writing fresh reports separately:

```text
vivado -mode batch -source scripts/lgn_core_ooc.tcl -tclargs b0_ep181
vivado -mode batch -source scripts/clgn_ooc.tcl -tclargs kd_scratch_ep72
```

The full repository dependencies for the INT8, training and cocotb flows are in
`requirements.txt`. CLGN's stage-checking RTL runner uses an Icarus/SystemVerilog
harness; it does not require cocotb. The M04 reference tests below use cocotb.

### CLGN verification and status

| Work item | Status and evidence |
|---|---|
| Frozen model, golden, generator and RTL | Included; B0 is the default, KD is explicitly selected |
| Core correctness after main synchronization | B0 and KD each pass 16 images × 2 modes, stage/count/label, valid/ready, stalls, reset and mutation checks |
| Boundary contracts | Diagnostic models check count 512 and lowest-index argmax ties |
| INT8 reference regression after main synchronization | FC; gather C16/32/64; CNN quick (5 full-rate + 3 stalled images, watchdog); top quick (2 SPI images): PASS |
| Routed CLGN core | Archived B0 and KD setup/hold reports included |
| CLGN connected to ZERO7 SPI/top and tested on board | Pending; the existing top remains the INT8 reference |

The 16 fixtures comprise four validation images and twelve synthetic patterns;
**they check implementation correctness, not accuracy**. Mutation testing
deliberately changes a gate in a temporary core and verifies that the comparison
detects it. The fixed baseline is preserved.

See [integration evidence](results/CLGN_BASELINE/integration_checks.json),
[post-merge checks and logs](results/CLGN_BASELINE/main_sync/README.md),
[B0 RTL checks](results/CLGN_BASELINE/main_sync/b0_rtl.json),
[KD RTL checks](results/CLGN_BASELINE/main_sync/kd_rtl.json) and
[fixture provenance](tb/fixtures/clgn/provenance.json).

### CLGN source map

| Path | Purpose |
|---|---|
| [`rtl/mem/l02/lgn.json`](rtl/mem/l02/lgn.json) | Frozen B0 gate functions, wiring and configuration |
| [`models/clgn/b0_ep181/`](models/clgn/b0_ep181/) | Bundled B0 checkpoint and fixed train/validation split |
| [`python/clgn/`](python/clgn/) | Model, independent golden, RTL generator, verification and optional CE training |
| [`rtl/l02/clgn_core.v`](rtl/l02/clgn_core.v) | Current B0 streaming CLGN core |
| [`rtl/l02/`](rtl/l02/) | CLGN padding, window and OR-pool helpers; separate KD RTL variant |
| [`models/clgn/kd_scratch_ep72/`](models/clgn/kd_scratch_ep72/) | Separate frozen KD model |
| [`tb/fixtures/clgn/`](tb/fixtures/clgn/) | Portable correctness fixtures and their provenance |
| [`results/CLGN_BASELINE/`](results/CLGN_BASELINE/) | Detailed report, training provenance, accuracy, archived PPA and integration evidence |

Use the supplied runners to select exactly one `clgn_core` definition; do not
compile every file under `rtl/` together. The earlier three-block L02 remains in
Git history; **the active L02 is this four-block CLGN**. L01 stays as a feasibility
reference. Optional CE training reproduction and its data-cache requirements are
documented in the [detailed report](results/CLGN_BASELINE/README.md#optional-training-reproduction-not-run-during-integration).

## INT8 reference retained from main

The following sections retain the shared target, M01–M04 arithmetic CNN flow,
figures and results. Its max pooling, arithmetic FC and DSP-based convolution
describe the **INT8 reference**, independently of the CLGN results above.

## Target

| Item | Value |
|---|---|
| Task | 4-class image classification (CIFAR-10 subset) |
| Input | 32x32x3, uint8 |
| Classes | 0 = cat, 1 = dog, 2 = deer, 3 = horse |
| FPGA | AMD Spartan-7 XC7S25 (~14,600 LUT, ~29,200 FF, 80 DSP48E1, 45 BRAM36) |
| Board / host | ZERO7 + Raspberry Pi 5, SPI link (mode 0), 20 MHz board clock |
| Design flow | Python (training, integer golden model) → Verilog-2001 RTL → Vivado → Raspberry Pi test |

### M04 INT8 reference system architecture

<p align="center">
  <img src="results/figures/arch_system.png" alt="System overview: Raspberry Pi 5 and the streaming CNN on the ZERO7 Spartan-7 XC7S25" width="900">
</p>

The Raspberry Pi 5 sends a 32×32 RGB image over SPI; on the FPGA, `cnn_core` streams it through three conv / gather / pool stages and `fc_argmax`, and the label goes back over SPI and to the LEDs.

<p align="center">
  <img src="results/figures/arch_conv.png" alt="One conv3x3 layer: line buffer, 3x3 window, broadcast to 8 DSP48E1 MAC lanes, requantization and output FIFO" width="900">
</p>

Each conv3x3 layer broadcasts one window input at a time to P = 8 DSP48E1 MAC lanes, then requantizes the 25-bit sums to uint8 through a 16-entry output FIFO.

Sources: [`figures/arch_system.tex`](figures/arch_system.tex), [`figures/arch_conv.tex`](figures/arch_conv.tex) and the combined [`figures/architecture.tex`](figures/architecture.tex), which share [`figures/arch_style.tex`](figures/arch_style.tex) (TikZ, built with pdflatex and pdftocairo; build commands at the top of each file).

### Float/INT8 CNN reference network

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
python/       Dataset, PyTorch training, INT8 golden model and L02 CLGN model/golden/generator
rtl/          Synthesizable Verilog-2001
tb/           cocotb testbenches and CLGN fixtures (L02 SV harness generated by its runner)
scripts/      Vivado Tcl, simulation and helper scripts
results/      Published results, one folder per module (results/M01, ...)
spec/         System specification (data format, number format, SPI protocol)
reports/      Generated reports and logs (not tracked)
```

## Setup

```
python -m pip install -r requirements.txt
```

Python 3.12 and a CUDA-capable GPU are recommended for training (training runs on CPU too, just slower). For the M01/INT8 commands below, the first dataset run downloads CIFAR-10 (about 170 MB) into `python/out/cifar_raw/`; CLGN fixture checks above do not download it.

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
| `cnn_core`, routed OOC at 100 MHz | 6,618 LUT (45.33 %) / 7,606 FF / 11 BRAM36 / 29 DSP48E1, WNS +1.201 ns | `results/M04/M04_resources_timing.csv` |
| `top_zero7`, routed at 100 MHz | 6,749 LUT (46.23 %) / 7,761 FF / 12 BRAM36 / 29 DSP48E1, WNS +0.576 ns | `results/M04/M04_resources_timing.csv` |

<p align="center">
  <img src="results/figures/predictions_grid.png" alt="RTL predictions on 16 test vectors: true / predicted labels" width="634">
</p>

The grid shows 16 of the 50 test vectors (four per true class), each labelled "true / predicted" with the label that the RTL returns through SPI in the top-level simulation (it equals the golden model label for all 16); a red border marks a wrong prediction (2 of 16, images 10 and 11), and the selection is made to show every class and some errors, so it is not an accuracy measurement.

```
IMAGES=$(python scripts/make_readme_figure.py --select) python scripts/run_top.py > reports/sim_top_grid.log 2>&1
python scripts/make_readme_figure.py    # -> results/figures/predictions_grid.png
```

## Roadmap

- M00 – Environment and board bring-up
- M01 – Dataset and float network (done)
- M02 – Quantization and integer golden model
- M03 – Convolution RTL (done: bit-exact in simulation, 100 MHz in Vivado OOC)
- M04 – Pooling, fully connected layer, SPI and top level (done: bit-exact in simulation, 100 MHz after place and route)
- M05 – Running on the board
- M06 – Place-and-route sweep
- M07 – Resource predictor
- M08 – Architecture co-search
- M09 – Real images and camera
- M10 – Report and demo

- L01 – Logic gate feasibility reference.
- L02 – CLGN four-block B0 baseline and separate KD candidate; model/golden/RTL and archived post-route results. Previous L02 remains in Git history. CLGN board/SPI integration remains pending.

## License

MIT, see [LICENSE](LICENSE).
