# L02 - Convolutional logic gate network (no int8, no MAC, no DSP)

L02 follows the L01 feasibility study with a trained network, a bit-exact golden model and generated RTL for the whole network core. There are no weights, no int8 and no multipliers. Every node is one of the 16 two-input Boolean functions, learned through a differentiable relaxation.

References:
- Petersen et al., *Convolutional Differentiable Logic Gate Networks*, NeurIPS 2024, arXiv 2411.04732: logic tree kernels, OR pooling, residual initialization.
- Petersen et al., *Deep Differentiable Logic Gate Networks*, NeurIPS 2022, arXiv 2210.08277: gate relaxation (Table 1) and group-sum head.
- Gerlach et al., arXiv 2511.01908: CLGN on FPGA with 0 DSP.
- Wormald et al., arXiv 2605.04109: a narrow last layer reduces LUTs and latency.
- Bührer et al., *BitLogic*, arXiv 2602.07400: design-space comparison of LUT networks.

## Network
| Stage | Shape | Logic |
|---|---|---|
| Input | 32x32x3 uint8 | thermometer, T = 7 thresholds per colour (32, 64, ..., 224) -> 21 bits per pixel |
| Block 1 | 32x32x21 -> 30x30x64 -> OR pool -> 15x15x64 | 64 trees, depth 3 (7 gates, 8 leaves from a 3x3 window of 2 channels) |
| Block 2 | 15x15x64 -> 13x13x128 -> OR pool -> 6x6x128 | 128 trees (last row/column dropped by the pool, as in M04) |
| Block 3 | 6x6x128 -> 4x4x256 -> OR pool -> 2x2x256 | 256 trees |
| Head | 1,024 -> 2,048 -> 1,024 bits | 2 layers of random 2-input gates |
| Output | 4 x 256 bits | popcount per class, argmax (smallest index on ties) |

Differences from the paper (LogicTreeNet, CIFAR-10):
- No padding and 3 blocks, so the stream sizes match the M04 CNN and `rtl/window3x3.v` can be reused.
- Smaller widths and a smaller head, sized for the XC7S25.
- Thermometer input without edge detectors.
- No teacher network.

Residual initialization (z_A = 5) and AdamW (lr 0.02, weight decay 0.002, batch 128) follow the paper. Training uses random flips and crops.

## Training (`python/l02_lgn.py`)
- Run: 30 epochs on the CPU of the build sandbox (2 cores, about 2 minutes per epoch, about 61 minutes in total).
- Model selection: best hard (discretized) validation accuracy, reached at epoch 25.
- Training history: `results/L02/L02_train_hist.json`.

| Set | Accuracy (hard network = the hardware) |
|---|---|
| Validation (2,000 images) | 57.70% |
| Test (4,000 images, 1,000 per class) | **57.05%** (2,282 / 4,000) |

Reference: the int8 CNN of M02 reaches 81.65% on the same test set.

Most gates are still the pass-through gate "a" from the residual initialization: 328 of 448 gates in block 1 and 1,452 of 2,048 in head layer 1. That is expected after only 30 epochs. It also lowers the LUT count, because synthesis removes those gates.

Accuracy is limited by the training budget, not by the hardware:
- The paper trains for hundreds of epochs on a GPU.
- The core uses about a third of the LUTs, so wider blocks still fit.

Command for a GPU run, which regenerates every downstream file:
```
python python/l02_lgn.py train --device cuda --epochs 200 --k 64 128 256 --head 2048 1024
python python/l02_lgn.py export && python python/l02_golden.py && python python/l02_gen_rtl.py
python scripts/run_lgn_core.py
```

## Hardware (`python/l02_gen_rtl.py` -> `rtl/l02/lgn_core.v`)
The core is a streaming ("folded") design.
- Each block builds its K trees once and evaluates them on one window per accepted pixel. A tree is depth-3 logic with 8 inputs, about 2 LUT6.
- The OR pool (`rtl/l02/orpool2.v`) keeps one row of bits.
- The 2x2x256 bits are collected; then each head layer is registered.
- The popcount is pipelined in two stages, followed by the argmax and a 2-entry output FIFO.
- The interface is the same as `cnn_core` (M04.3): 24-bit pixel stream in, label plus 4 class counts out, valid/ready on both sides.

| Item | Value |
|---|---|
| Cycles per image (back to back, simulation) | **1,025** (the CNN core needs 86,743) |
| Latency, first pixel to result | 972 cycles (9.7 us at 100 MHz). Rows 30-31 of the image do not influence the result, so the result comes before the last pixel. |
| Throughput at 100 MHz | about 97,500 images/s |
| Multipliers / DSP48E1 / int8 | 0 / 0 / none |

### Resource estimate (Yosys `synth_xilinx -family xc7`, before Vivado)
| LUT (logic) | LUTRAM | LUT total | FF | DSP48E1 | RAMB |
|---|---|---|---|---|---|
| 4,052 | 548 | 4,600 (31.5% of 14,600) | 6,258 (21.4%) | 0 | 0 |

For comparison, Yosys overestimated the M03 conv layers by about 1.4x against Vivado.

Real numbers come from the Vivado out-of-context run:
```
vivado -mode batch -nojournal -nolog -source scripts/lgn_core_ooc.tcl     # reports/L02_ooc_lgn_core_*.rpt
```

## Verification (cocotb + Icarus Verilog)
| Test | Result |
|---|---|
| `python/l02_golden.py`: NumPy golden == PyTorch hard model, every class count of 500 test images | PASS |
| `scripts/run_lgn_core.py`: 50 images (`tb/vectors/img_XXX.hex`) back to back, label + 4 counts == golden | PASS, 50/50 bit-exact |
| Same core, random input gaps (30%) and a slow reader (out_ready low 90%), 4 images | PASS |
| Mutation: one gate of block 1 changed (`--mutate 1:0:6`) | FAIL as expected: image 0 counts (138, 153, 141, 155) vs golden (132, 150, 142, 156) |
| `iverilog -Wall -g2001` | clean |

## v2: training for accuracy, time-multiplexed core, top level

### Training options (`python/l02_lgn.py`, all on the PC; the exported network keeps its format)
| Option | What it does | Source |
|---|---|---|
| `--teacher CKPT` | distillation from a float CNN (KL on class scores, `--kd-alpha`, `--kd-t`) | arXiv 2411.04732 app. A.2 |
| `python/l02_teacher.py` | ResNet-18 teacher for the 4 classes (PC only, never on the FPGA) | He et al. 2016 |
| `--kd-extra F` | also distil on the 30,000 CIFAR-10 training images of the 6 other classes (teacher scores only; no test images) | |
| `--param light` | one sigmoid per truth-table entry instead of a softmax over 16 gates | LightLUT, arXiv 2510.03250; BitLogic, arXiv 2602.07400 |
| `--sampling gumbel/hard` | Gumbel noise + straight-through hard gate / Hard-ST | arXiv 2506.07500, 2603.14157 |
| `--cand-conv M --cand-head M` | learnable wiring: each gate input picks 1 of M candidate wires | LILogicNet arXiv 2511.12340; torchlogix |
| `--res Z` | strength of the residual initialization | arXiv 2411.04732 sec. 3.2, fig. 11 |
| `--share S` | S trees share one wiring (S gate sets), for the time-multiplexed core | this work |
| `--half bf16`, `--ckpt-blocks` | faster and smaller GPU training | |

`python/l02_selftest.py` checks, for every option, that the NumPy golden equals the PyTorch hard forward on all class counts (PASS).

First check on the build sandbox CPU (small network 32/64/128, head 1024/512, 12 epochs, cosine; hard validation accuracy):

| Run | Val (hard) | Pass-through gates per layer at the end |
|---|---|---|
| raw softmax (paper) | 49.25% | 0.86 / 0.90 / 0.94 / 0.91 / 0.82 |
| LightLUT | 48.80% | |
| raw + Gumbel, z_A = 5 | 30.45% after 6 epochs (stopped) | 1.00 (nothing learned yet) |
| LightLUT + distillation (M01 CNN teacher) | 50.05% | 0.55 / 0.65 / 0.71 / 0.70 / 0.76 |

Distillation helps and makes the network use far more of its gates; Gumbel with the strong residual initialization learns too slowly, so the GPU sweep tries it with `--res 1`. These runs are too short and too small to rank the options; `scripts/l02_gpu_sweep.sh` compares them on the GPU (phase 1: 10 recipes at the L02 size, 60 epochs; phase 2: wider and shared-wiring networks, 100 epochs).

### Time-multiplexed blocks (`python/l02_gen_rtl.py --tm S`)
The image frame takes 98,304 cycles on SPI (spec section 6), while the S=1 core needs about 1,000. With `--tm S` each group of S trees that share one wiring becomes one physical tree whose 7 gates take the phase 0..S-1 as extra LUT inputs; the core takes one pixel every S cycles and evaluates the S trees of a group in S cycles on the same window.

| Item | S = 1 | S = 4 | S = 16 |
|---|---|---|---|
| Cycles per image (simulation) | 1,025 | 4,097 | 16,384 |
| LUT per logical tree (Yosys, 64 trees with non-degenerate random gates) | 2.97 | 0.80 | 0.44 |
| `cycles` through SPI (top level) | 99,253 | 102,133 | (not run) |

Verification: the generated S = 2 / 4 / 16 cores are bit-exact with the golden on random shared-wiring networks (S = 4: 50 images and the gaps/stalls test; S = 2, 16: 4 images); a mutated gate is detected (`--mutate 1:0:6`: FAIL as expected; a mutation can be masked in a random network, e.g. 2:5:3).

Line buffers, window registers and the head still grow with the logical width; for trained networks (many pass-through gates, which S = 1 removes for free) the real saving must be measured with Vivado on the trained shared-wiring network (`p2_k256_share4` of the sweep).

### Top level (`rtl/l02/top_logic_l02.v`, `rtl/l02/top_zero7_l02.v`)
`rtl/top_logic.v` / `rtl/top_zero7.v` of M04 with `lgn_core` instead of `cnn_core`: same SPI frames, image buffer, cycle counter and LEDs, so the Pi side is unchanged.

| | CNN top (M04) | L02 top |
|---|---|---|
| `cycles` per image (spec section 6, SCLK = clk_sys/4) | 221,983 | **99,253** (2.24x faster) |
| Compute part (first pixel -> label) | 123,702 | 972 |
| Resources | 6,749 LUT / 7,761 FF / 12 BRAM36 / 29 DSP48E1 (Vivado, routed) | about 4,170 LUT + 564 LUTRAM + 80 SRL / 5,337 FF / 1 BRAM36 / 0 DSP48E1 (Yosys estimate) |

`python scripts/run_top_l02.py`: 10 images through SPI, label = L02 golden, reported cycles = observed, LEDs correct (PASS). Vivado: `scripts/synth_l02.tcl -tclargs core|top`.

### Phase 4: input encoding and LUT6 kernels (`scripts/l02_p4.sh`)
Phases 1-3 stopped near 60% test whatever the width, head or recipe, so phase 4 changes what a kernel can compute and what it sees.

| Option | What changes | RTL |
|---|---|---|
| `--color ycocg` | integer YCoCg-R colour transform before the thermometer (luma + 2 chroma channels instead of R, G, B) | 4 ten-bit adders, no multiplier |
| `--thr quantile` | per channel, T thresholds at the training-pixel quantiles (distributive thermometer of DWN, ICML 2024) instead of 7 equal steps | comparator constants only |
| `--node lut` | kernel = two learnable 6-input truth tables (one LUT6 each) + one 2-input gate: 12 leaves instead of 8, any function of each 6 | `lut6(64'h..., {6 leaves})` |
| `--lut-mode fd` (default) | exact table lookup in the forward pass, gradient by scatter (tables) and finite difference (leaves), as DWN; `ml` = multilinear interpolation (64x the memory) | - |

Checks: `l02_selftest.py` (golden == PyTorch hard for YCoCg + per-channel thresholds, LUT6 fd/ml, LUT4 with any-channel leaves); `run_lgn_core.py --json` on a random LUT6 + YCoCg network: 50 images bit-exact, a flipped table bit is detected (`--mutate 1:0:0` FAIL; 1:3:63 is masked because that table entry is never addressed). Yosys, random 64/128/256 + 2,048/1,024 network: tree kernels 5,360 LUT, LUT6 kernels 6,168 LUT (+15%). `--tm S` does not support LUT kernels.

`--pad` (with 4 values for `--k`): zero-padded 3x3 kernels and 4 blocks, 32 -> 16 -> 8 -> 4 -> 2, the layout of the paper (appendix A.1); without it the 3 blocks shrink 32 -> 30 -> 15 -> 13 -> 6 -> 4 -> 2 and lose the image border each time. RTL: `rtl/l02/pad1.v` in front of every window sends the border zeros by itself and the inner pixels from a 4-entry FIFO; the core then takes one image every 1,156 cycles (34 x 34) instead of 1,024. Checks: self-test (tree and LUT6, padded), `run_lgn_core.py --json` on random padded 4-block tree and LUT6 + YCoCg networks: 50 images bit-exact, back to back and with random gaps / a slow reader; `--mutate 4:3:6` FAIL as expected; `iverilog -Wall` clean. Yosys, random networks with head 2,048/1,024: padded 64/128/256/512 7,375 LUT (50.5%), padded 32/128/256/512 7,231 LUT, unpadded 64/128/256 4,896 LUT.

CPU check only (10,000 training images, 6 epochs, head 2,000, test accuracy of the best validation epoch; small networks, so only the ranking means something):

| Network | Test |
|---|---|
| 3 blocks 16/32/64, tree kernels (deployed layout) | 44.67% |
| 3 blocks 16/32/64, LUT6 kernels | 44.92% |
| 4 padded blocks 16/32/64/64, tree kernels | 47.30% |
| same + YCoCg + quantile thresholds | **47.95%** |
| 4 padded blocks, LUT6 kernels | 46.50% |
| 4 padded blocks, LUT6 kernels + YCoCg + quantile | 45.07% |

The padded 4-block layout gives the largest gain; LUT6 kernels learn faster in the first epoch (33.9% vs 26.6%) but do not end higher here. The GPU runs at the deployed size (`scripts/l02_p4.sh`, padded runs first) decide.

### Phase 4 GPU results and diagnosis
| Run | Network | Test |
|---|---|---|
| p3_tau14 | 3 blocks 64/128/256, uniform RGB thermometer | 58.40% |
| p4_enc | same + YCoCg + quantile thresholds | 59.50% |
| p4_pad_tree | 4 padded blocks 64/128/256/512, uniform RGB | 60.60% |
| p4_pad | 4 padded blocks + YCoCg + quantile | **61.38%** |

p4_pad measured on 4,000 images of each split: train 63.67% (hard) / 65.58% (soft), val 62.00% / 62.90%, test 61.38% / 63.42%. The network underfits: it does not fit its own training images, so regularisation will not help; capacity or optimisation will. Averaging the class counts over the image and its mirror gives 61.62%, adding 1-pixel shifts left and right 62.55% (4 passes): a small gain.

### Phase 5: learned thresholds and wider networks (`scripts/l02_p5.sh`)
`--thr learn`: thermometer thresholds learned per colour channel (WARP logic networks, arXiv 2602.03527): Omega = cumulative softplus (increasing), forward bit = x >= ceil(Omega), gradient of sigmoid((x - Omega) / 4) (straight-through), initialised at the quantiles; the export writes the integer thresholds, so golden, RTL and resources are unchanged. Self-test passes. CPU check (same setting as the table above, padded 16/32/64/64 + YCoCg): 49.70% test vs 47.95% with quantile thresholds.

Wider networks: phases 1-3 only widened with shared wiring (`--share`), and the unshared wide runs ran out of GPU memory. Phase 5 trains padded 96/384/1,536/3,072 and 128/512/2,048/4,096 networks (head 8,192/4,096) with half batches and block checkpointing if needed. They do not fit as hardwired logic. They would fit a BRAM-programmed core (estimate for 128/512/2,048/4,096: 6,784 trees x 92 bits of wiring and gates + 12,288 head gates x 32 bits = about 1.0 Mbit, 28 of 45 BRAM36; one tree on a whole row of pixels per cycle is about 45,000 cycles for the trees, within the ~99,000 cycles an image takes over SPI). That core is only worth building if these runs clearly beat p4_pad.

### Phase 5 GPU results
| Run | Network | Epochs | Test |
|---|---|---|---|
| p4_pad | padded 64/128/256/512, head 2,048/1,024, quantile thresholds | 80 | 61.38% |
| p5_learn | same, learned thresholds | 80 | 61.40% |
| p5_long | same | 200 | 62.95% |
| p5_w96 | padded 96/384/1,536/3,072, head 8,192/4,096 | 80 | 66.15% |
| p5_w128 | padded 128/512/2,048/4,096, head 8,192/4,096 | 80 | **66.65%** |

Width is the lever: +5.3 points from 4x / 8x wider unshared networks (p5_w128: train 68.0%, test 66.25% on 2,000 images each, still underfitting). These networks need the BRAM-programmed core, built and verified in `results/L02/L02P_core.md` (p5_w128 deployed, 66.65% in hardware). Phase 6 (`scripts/l02_p6.sh`) trains both 160 epochs.

### Phase 6 and phase 7 (`scripts/l02_p7.sh`)
Phase 6 (160 epochs): p6_w128_long 66.20% test (best epoch 52, then validation falls), p6_w96_long stopped at epoch 110, best epoch 60: val 67.00%, test 66.27%. Neither beats p5_w128 (66.65%, the difference is within the +-0.75 point noise of 4,000 test images): the family stops at 66-67%, and longer training only overfits.

Phase 7, `--wire hash` (python/l02_wire.py): the random wiring is generated from a hash the chip can compute (XOR, shifts, adders on 16 bits), so L02-P would store only the 4-bit gates. That is 28 bits per tree instead of 90, and 4 bits per head gate instead of 32.
- Head layers: a bijection of the m-bit integers, so every input is used equally often, as with the permutation wiring.
- Trees: two channels, and 8 different leaves by a start and a step prime to 18 over the 18 (channel, position) options.

Self-test passes (hash wiring with a 3-layer head). CPU check (padded 16/32/64/64, 6 epochs): 49.38% hash vs 50.28% random wiring, within noise.

Block RAM with generated wiring (PAR 2): w128 with the present head 19.5 RAMB36; w128 with a 3-layer head 32,768/16,384/8,192 (the paper's head structure) 27; k = 256 with that head 40.5. All are under the 42 limit. The core and the packer do not support hash wiring yet: that comes only if phase 7 beats p5_w128.

Phase 7 so far: p7_w128_hash 66.12% test (hash wiring costs nothing against p5_w128's 66.65%: the difference is within noise), p7_w128_h3 66.33% (a 3-layer head 32,768/16,384/8,192 does not help). p7_w256_h3 is running.

`--resume` (used by `scripts/l02_p7.sh`): the full training state (weights, optimizer, schedule, random state, history) is saved after every epoch in `<ckpt>_last.pt` (through a temporary file, so Ctrl+C cannot leave it half written). Running the same command again continues after the last full epoch. CPU check: a run stopped after epoch 3 of 4 and resumed gives the same epoch-4 loss and the same result as an uninterrupted run.

## Files
| File | Role |
|---|---|
| `python/l02_lgn.py` | PyTorch model, training, export to `rtl/mem/l02/lgn.json` |
| `python/l02_golden.py` | bit-exact NumPy model of the hard network |
| `python/l02_gen_rtl.py` | generates `rtl/l02/lgn_core.v` (and mutated copies for the test) |
| `rtl/l02/orpool2.v` | 2x2 OR pooling on a bit stream |
| `rtl/l02/pad1.v` | zero padding of a pixel stream (`--pad` networks) |
| `rtl/l02/lgn_core.v` | generated core; regenerate after every new export |
| `tb/test_lgn_core.py`, `scripts/run_lgn_core.py` | cocotb test |
| `scripts/lgn_core_ooc.tcl` | Vivado OOC synthesis + placement on xc7s25 |
| `python/l02_selftest.py` | golden == PyTorch hard forward for every training option |
| `python/l02_teacher.py` | ResNet-18 teacher for distillation (PC only) |
| `scripts/l02_gpu_sweep.sh` | GPU training sweep (teacher, recipes, wider / shared-wiring networks) |
| `python/l02_wire.py` | hash wiring the chip can regenerate (`--wire hash`) |
| `scripts/l02_p7.sh` | GPU runs of phase 7 (hash wiring, 3-layer head, k = 256) |
| `scripts/l02_p6.sh` | GPU runs of phase 6 (wide networks, 160 epochs) |
| `scripts/l02_p5.sh` | GPU sweep of phase 5 (learned thresholds, 4x / 8x wider unshared networks, longer training) |
| `scripts/l02_p4.sh` | GPU sweep of phase 4 (YCoCg, quantile thresholds, LUT6 kernels, learnable wiring) |
| `scripts/l02_yosys_est.py` | Yosys estimate of a generated core (trained or random network) |
| `rtl/l02/top_logic_l02.v`, `rtl/l02/top_zero7_l02.v` | top level with SPI, image buffer, LEDs |
| `tb/test_top_l02.py`, `scripts/run_top_l02.py` | SPI test of the top level |
| `scripts/synth_l02.tcl` | Vivado: core OOC or top_zero7_l02, synth + place + route |

## Next steps
1. Run Vivado OOC to get real LUT/FF counts and WNS at 100 MHz.
2. Train on GPU (more epochs, wider blocks within the LUT budget) to close the accuracy gap.
3. Optionally use the paper's 4 blocks with padding.
