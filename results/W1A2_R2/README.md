# W1A2-R2 adaptive inference on ZERO7

The W1A2 network has 48, 80, 96 and 128 channels in its four stages. After the first image view, the core either returns a label or adds another view. It can stop after the second view or run all four. This revision extends the earlier two-view implementation, run `W1A2_34a5db2e`. The model was held fixed during the RTL work. The official test set remained closed.

## Routed results

Vivado 2022.2 targeted the full ZERO7 top on the XC7S25-CSGA225-1. The measurements below refer to the archived runs [R2 at 100 MHz](reports_zero7_100mhz/) and [R2 at 120 MHz](reports_zero7_120mhz/). Timing estimates use simulated cycle counts. Physical board validation is pending.

| Metric | Earlier design at 100 MHz | R2 at 100 MHz | R2 at 120 MHz |
|---|---:|---:|---:|
| Run | `W1A2_34a5db2e` | `R2_100_6d8dc58c` | `R2_120_f5616052` |
| LUTs | 8,914 (61.05%) | 8,371 (57.34%) | 8,368 (57.32%) |
| Flip-flops | 11,550 | 10,678 | 10,678 |
| BRAM36 / DSP | 37 / 0 | 37 / 0 | 37 / 0 |
| Setup slack within `clk_sys` (ns) | +2.251 | +1.726 | +0.934 |
| Worst setup slack overall (ns) | +1.187 | +1.287 | +0.934 |
| Worst hold slack (ns) | +0.021 | +0.033 | +0.022 |
| DRC / methodology violations | 0 / 0 | 0 / 0 | 0 / 0 |
| Core time for 1 / 2 / 4 views (ms) | — / 2.733 / — | 1.366 / 2.733 / 5.465 | 1.139 / 2.277 / 4.554 |
| First SPI byte to result at 25 MHz SCLK for 1 / 2 / 4 views (ms) | — / 3.715 / — | 2.349 / 3.715 / 6.448 | 2.121 / 3.260 / 5.537 |
| Mean time in MODE 3 at 25 MHz SCLK (ms) | — | 3.033 | 2.691 |

The mean weights the simulated cycle counts by the validation distribution. Of 6,000 images, 4,827 used one view, 259 used two and 914 used four. The SPI response reports `clk_sys` cycles. Divide the count by 100,000 or 120,000 for milliseconds at the corresponding clock. The default is 100 MHz.

The [integer reference model](golden_check.json) reached 93.30% on 2,000 CIFAR validation images and 79.275% on 4,000 out-of-distribution validation images in MODE 3. The stop thresholds, 220 and 440, were selected on this validation set.

## Changes to the core

- `w1a2_core.v` uses a two-bit `view_q` and selects the image column for each transformation. `MODE`, `M1` and `M2` control the stopping rule. An 18-bit accumulator per class clears at `start`. Each view adds `head_b` exactly once in the last cycle of `S_HEAD`. The output carries four 18-bit scores.
- After each view, `S_RANK` finds the two highest scores and the class label in four cycles. `S_DECIDE` compares their difference with `M1` or `M2`. Ranking before the stop decision allows one circuit to serve both purposes. Each view takes 136,633 cycles, five more than the previous design.
- `w1a2_pe.v` combines XNOR and the addition of a pair of products in a two-bit carry chain. Explicit `CARRY4` instances implement the mapping that synthesis did not infer. Later stages count each bit plane and sum the counts. The pipeline depth stays the same.
- Threshold bit 12 bypasses the multiplexer because only the input layer uses it, always from threshold set 0.
- The MMCM in `clk_rst.v` derives 100 MHz from `20 × 50 / 10`. Define `W1A2_CLK120` for `20 × 54 / 9` at 120 MHz. Vivado derives the generated clock automatically. The unchanged XDC bounds the SPI paths at 8 ns, below the 8.333 ns period at 120 MHz.

### Isolated processing element synthesis

These figures describe one processing element before routing. The three-input population count saved six LUTs because two distinct functions of six inputs need two LUT6s.

| Implementation | LUTs | Flip-flops |
|---|---:|---:|
| Earlier design | 442 | 540 |
| XNOR combined with a three-input population count | 436 | 478 |
| Pairwise products with inferred addition | 452 | 476 |
| `CARRY4` pairs with a three-operand sum | 416 | 476 |
| `CARRY4` pairs with bit-plane counts, selected | 390 | 482 |

## Archived verification

- The NumPy reference recomputed four views for 6,000 validation images. Scores, number of views, accumulated MODE 3 scores and correct prediction counts across all five modes matched the frozen reference.
- The core test used 71 images per mode. The set contains 12 representative images, nine boundary cases including margins 220, 219, 440 and 438 and tied scores, plus 50 evenly spaced samples. The test checked cumulative scores after each view, view counts, labels, elapsed cycles and resets during inference. For image 0 it checked feature words from all 16 layers, including all four views in MODE 4.
- SPI simulation used 12 images with asynchronous SCLK alternating between 25 and approximately 16.67 MHz, at both system clocks. It covered reset during later views, malformed frames, traffic while busy, a short read followed by a retry, LEDs and the cycle counter.
- The mutation test detected all 20 injected faults. A separate trial of `canonical_q4_best_cifar.npz` in a temporary copy matched 24 MODE 3 images after ROM regeneration without changes to Verilog.
- A functional simulation of the routed 100 MHz netlist used MODE 3 and the SPI pins at 25 MHz. Image 0 took 234,918 cycles for one view and image 4 took 644,817 cycles for four. All four scores, labels and cycle counts matched RTL using the same testbench. An ideal clock replaced the MMCM. The simulation omitted routing delays. The 120 MHz netlist remains untested.

## Power estimates

`report_power` used one image from its first SPI byte to `done`, with a 100 MHz system clock and 25 MHz SCLK. SAIF files provide switching activity. These values are estimates. No physical power measurements were taken.

| Activity source | Views | Total | Dynamic | Static | Direct net match |
|---|---:|---:|---:|---:|---:|
| Routed netlist SAIF | 1 | 0.392 W | 0.329 W | 0.064 W | 95% |
| Routed netlist SAIF | 4 | 0.430 W | 0.366 W | 0.064 W | 95% |
| RTL SAIF | 1 | 0.412 W | 0.348 W | 0.064 W | 16% |
| RTL SAIF | 4 | 0.447 W | 0.383 W | 0.064 W | 18% |
| Earlier U1-R4 BRAM design, RTL SAIF | 4 | 0.299 W | 0.236 W | 0.063 W | 28% |

The comparable four-view RTL estimates differ by roughly 0.15 W. Low direct net coverage limits this comparison to a trend. In the routed netlist estimates, the largest contributors were BRAM at 0.110 W and the MMCM at 0.105 W. The original RTL activity files were about 130 MB each before compression. The separate vectorless estimates are 0.413 W at 100 MHz and 0.468 W at 120 MHz. No 120 MHz SAIF result is available.

## Reproduce the checks

Run from the repository root. Verilator, Python 3, GNU Make and a C++ compiler on Linux or WSL are sufficient for the bundled tests. They use the supplied ROMs and fixtures, independently of the optional [CLGN checkpoints](../../models/clgn/README.md).

```sh
python3 scripts/w1a2_r2/check_inputs.py
bash scripts/w1a2_r2/sim.sh
bash scripts/w1a2_r2/sim_spi.sh
bash scripts/w1a2_r2/sim_netlist_tb.sh
bash scripts/w1a2_r2/mutate.sh
```

`sim_netlist_tb.sh` runs the netlist testbench against RTL. Check logs under `reports/W1A2_R2/logs/`. The [SHA-256 inventory](sha256.json) uses repository-relative paths and the bytes stored by Git.

### Optional model substitution

Work in a separate checkout. Set `W1A2_DATA_ROOT` to the external data root described in the [project instructions](../../README.md#data-needed-for-golden-checks-and-model-regeneration). Set `W1A2_OOD_NPZ` or `W1A2_SPEC_DIR` if the OOD dataset or locked reference lives elsewhere. In that checkout only, replace `models/w1a2_r2/j131_locked/canonical_q4_best_combined.npz` with the candidate archive. The distributed alternative is `models/w1a2_r2/dropin_3a_ema_polish/canonical_q4_ema_polish.npz`.

```sh
python3 python/w1a2_r2/golden.py
python3 python/w1a2_r2/gen.py
bash scripts/w1a2_r2/sim.sh
```

`gen.py` rewrites ROMs, the layer table and fixtures. The locked comparison is skipped if the reference is absent or its model hash differs. Recheck the stopping thresholds on validation data and keep the golden model, testbench and synthesized parameters consistent. The archived route at `R2_100_67b7e32a_first` used 8,721 LUTs before the final PE optimization.

### Implementation and functional netlist checks on Windows

Use Vivado 2022.2 with Spartan-7 support. Set `XILINX_VIVADO` to the installation directory or put `vivado.bat` on `PATH`. Run each command only after the preceding stage succeeds. The returned run directory contains the new bitstream, routed checkpoint and reports. Use a new 100 MHz run for the XSim netlist and RTL power checks.

```powershell
$run = ./scripts/w1a2_r2/run_vivado.ps1 -Mhz 100
$id = Split-Path -Leaf $run
./scripts/w1a2_r2/run_power.ps1 -Run $id -Idx 0
./scripts/w1a2_r2/run_netlist.ps1 -Run $id
./scripts/w1a2_r2/run_vivado.ps1 -Mhz 120
```

The timing gate requires nonnegative setup and hold slack. Review `timing.rpt`, `drc.rpt` and `methodology.rpt` before using the output. The SPI checks at 120 MHz cover simulation and XDC constraints. Board behavior remains to be measured.
