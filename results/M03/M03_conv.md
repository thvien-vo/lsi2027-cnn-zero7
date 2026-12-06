# M03 - Convolution RTL

Network: baseline width_mult = 2 (channels 16/32/64), int8 weights, uint8 activations, per-channel requantization, 25-bit hardware accumulator (spec v4 section 3). Reference: the integer golden model `python/golden.py` and the 50 test vectors in `tb/vectors/` (M02.5). Deployed configuration: P = 8 output channels in parallel for all three layers.

## Blocks
| Step | File | Function | Test |
|---|---|---|---|
| M03.1 | `rtl/line_buffer.v`, `rtl/window3x3.v` | two-row line buffer (LUTRAM) and 3x3 sliding window, no padding | `scripts/run_window3x3.py` |
| M03.2 | `rtl/requant.v` | y = clamp((acc * M + 2^(n-1)) >> n, 0, 255), 1 DSP48E1, 4 cycles | `scripts/run_requant.py` |
| M03.3 | `rtl/mac_array.v`, `rtl/conv3x3.v`, `python/pack_weights.py` | P MAC lanes, packed weight ROM, shadow register, drain through one requant, output FIFO | `scripts/run_conv3x3.py` |

## Architecture of `conv3x3`
- Input: one pixel (C_IN x 8 bits) per valid/ready transfer, row order. Output: one uint8 value per transfer, order row, column, output channel (spec section 4).
- When a pixel completes a 3x3 window, input is held (`in_ready = 0`) and the window registers stay stable while the engine works on them.
- The C_OUT output channels are computed in G = C_OUT / P groups. A group takes K = 9 x C_IN cycles; in each cycle one window byte x and one ROM word of P weights enter the P MAC lanes (`acc[p] += w[p] * x`). Term order k = (ci x 3 + ky) x 3 + kx, the order of `convL_w.mem`.
- Weight ROM `convL_w_p{P}.mem` (block RAM): line g x K + k holds the P weights of channels g x P .. g x P + P - 1, lane 0 in the low byte. `python/pack_weights.py` writes it from `convL_w.mem`, unpacks it again and compares.
- Each MAC lane is one DSP48E1 (`(* use_dsp = "yes" *)`): multiplier register M, bias on the C input, accumulator P with a dynamic Z multiplexer (load bias + w x x on the first term, accumulate afterwards). Vivado reports the mode `(C' or P)+(A*B)'` with all registers absorbed.
- The P sums of a finished group are copied to a shadow register and sent through one `requant` block, one channel per cycle, while the next group accumulates (needs P <= K). An output FIFO of 2P entries with credit control absorbs back-pressure.
- Resources by design: P + 1 DSP48E1 (P lanes + requant).

## Verification (cocotb 2 + Icarus Verilog)
Every output byte is compared with `tb/vectors/convL_XXX.hex` and every accumulator with `golden.conv3x3`; the test also checks that every accumulator fits in 25-bit signed. Inputs of conv2 and conv3 are the golden pool outputs (`pool1`, `pool2`). Vectors are streamed back to back with random idle input cycles and random `out_ready = 0`.

| Configuration | Vectors | Result | Log |
|---|---|---|---|
| conv1 P=8 | 50 | 50/50 images byte-exact, 720,000/720,000 accumulators, max \|acc\| 144,695 | `reports/sim_conv3x3_conv1_p8.log` |
| conv2 P=8 | 50 | 50/50, 270,400/270,400, max \|acc\| 208,276 | `reports/sim_conv3x3_conv2_p8.log` |
| conv3 P=8 | 50 | 50/50, 51,200/51,200, max \|acc\| 227,593 | `reports/sim_conv3x3_conv3_p8.log` |
| other 14 configurations of the P sweep | 2 each | all byte-exact, TESTS=2 PASS=2 FAIL=0 | `reports/sim_conv3x3_<layer>_p<P>.log` |
| `window3x3` W=5/7/15, `requant` 1,000 values | - | TESTS=2 PASS=2 FAIL=0 each, requant 1000/1000 | `reports/sim_window3x3.log`, `reports/sim_requant.log` |

## Lint
`python scripts/lint_conv3x3.py`: `verible-verilog-lint` on the five files and `verilator --lint-only -Wall` for all 17 layer/P configurations, result `RUNS=18 CLEAN=18 ISSUES=0` (`reports/lint_conv3x3.log`). One `lint_off UNUSEDSIGNAL` region remains in `conv3x3.v`, with the reason in the code: `drain_acc_w[31:25]` is read only by the testbench (25-bit overflow check) and `ch_full_w[31:OW]` is always 0. `.rules.verible_lint` disables three rules whose fix is SystemVerilog only (typed parameters, `[N]` unpacked arrays, function lifetime) and allows ALL_CAPS constants.

## Cycles
Measured in simulation (`test_cycles`: vector 000, no idle input, `out_ready = 1`), from the first accepted pixel to the last output transfer, inclusive. Formula derived from the RTL:

cycles = MAC/P + H x W + (H - 2)(W - 2) + P + 8

- MAC/P = (H - 2)(W - 2) x G x K: issue cycles of all windows.
- H x W: one accept cycle per input pixel.
- (H - 2)(W - 2): each window pixel adds one more cycle before issuing (`win_valid`, then `run_q`).
- P + 8: tail after the last issue (operand register, M register, accumulator, P drain cycles, 4 requant cycles, output FIFO).

`python scripts/cycles_conv3x3.py` -> `reports/M03_cycles.csv` (measured / predicted):

| Layer | P=1 | P=2 | P=4 | P=8 | P=16 | P=32 |
|---|---|---|---|---|---|---|
| conv1 | 390,733 / 390,733 | 196,334 / 196,334 | 99,136 / 99,136 | 50,540 / 50,540 | 26,248 / 26,248 | - |
| conv2 | 779,154 / 779,155 | 389,780 / 389,780 | 195,094 / 195,094 | 97,754 / 97,754 | 49,089 / 49,090 | 24,770 / 24,770 |
| conv3 | 294,973 / 294,973 | 147,518 / 147,518 | 73,792 / 73,792 | 36,932 / 36,932 | 18,508 / 18,508 | 9,308 / 9,308 |

15 of 17 configurations match to the cycle; conv2 P=1 and P=16 measure one cycle less than the formula (-0.0001% and -0.0020%, see open issue 1). Data: [`M03_cycles.csv`](M03_cycles.csv) (copy of `reports/M03_cycles.csv`).

| P = 8 | Cycles |
|---|---|
| conv1 + conv2 + conv3 compute (measured, layers one after another) | 50,540 + 97,754 + 36,932 = **185,226** (target <= 200,000) |
| SPI image transfer, 3,072 bytes x 8 bits x 4 (SCLK = clk_sys / 4), not included above | 98,304 |

## Resources and timing (Vivado 2022.2, out-of-context, xc7s25csga225-1, 100 MHz)
`python scripts/sweep_conv_ooc.py` runs `scripts/synth_ooc.tcl` (synthesis, placement, routing) for each configuration and writes `reports/M03_ooc_summary.csv`. Numbers are from the routed reports `reports/M03_ooc_<layer>_p<P>_route_util.rpt` and `..._route_timing.rpt`. BRAM36 = Block RAM Tile (one RAMB18 counts 0.5).

| Layer | P | LUT | FF | BRAM36 | DSP48E1 | WNS (ns) | Latch |
|---|---|---|---|---|---|---|---|
| conv1 | 1 | 281 | 300 | 0.5 | 2 | +3.467 | no |
| conv1 | 2 | 300 | 349 | 0.5 | 3 | +3.706 | no |
| conv1 | 4 | 306 | 399 | 0.5 | 5 | +3.123 | no |
| **conv1** | **8** | **326** | **502** | **1** | **9** | **+3.241** | no |
| conv1 | 16 | 382 | 704 | 2 | 17 | +2.592 | no |
| conv2 | 1 | 755 | 1,242 | 2 | 2 | +1.559 | no |
| conv2 | 2 | 762 | 1,291 | 2 | 3 | +2.243 | no |
| conv2 | 4 | 791 | 1,341 | 2 | 5 | +2.171 | no |
| **conv2** | **8** | **798** | **1,444** | **2** | **9** | **+1.425** | no |
| conv2 | 16 | 841 | 1,645 | 2 | 17 | +0.792 | no |
| conv2 | 32 | 980 | 2,044 | 4 | 33 | +1.232 | no |
| conv3 | 1 | 1,277 | 2,416 | 8 | 2 | +1.985 | no |
| conv3 | 2 | 1,291 | 2,467 | 8 | 3 | +1.883 | no |
| conv3 | 4 | 1,328 | 2,517 | 8 | 5 | +1.597 | no |
| **conv3** | **8** | **1,366** | **2,615** | **8** | **9** | **+1.241** | no |
| conv3 | 16 | 1,372 | 2,813 | 8 | 17 | +0.394 | no |
| conv3 | 32 | 1,506 | 3,223 | 8 | 33 | +1.464 | no |

Data: [`M03_ooc_summary.csv`](M03_ooc_summary.csv) (copy of `reports/M03_ooc_summary.csv`).

- All 17 configurations meet 100 MHz after routing (worst WNS +0.394 ns, conv3 P=16); no latch in synthesis or after routing.
- DSP48E1 = P + 1 in every configuration (P MAC lanes + 1 requant).
- Deployed P = 8, three layers: 2,490 LUT (17.1% of 14,600), 4,561 FF (15.6%), 11 BRAM36 (24.4% of 45), 27 DSP48E1 (33.8% of 80).
- Worst path of conv3 P=8: `u_conv/ci_q_reg[3]` (issue counter) -> window byte selection -> `u_conv/u_mac/g_lane[5].acc_q_reg/A[5]` (DSP48E1 input), 8.313 ns, 79% routing (`reports/M03_ooc_conv3_p8_route_timing.rpt`).
- conv3 uses 8 BRAM36 for every P, also P = 1 (open issue 2).

### MAC lanes in LUTs vs in DSP48E1 (P = 8)
Without `use_dsp`, Vivado builds the 8x9-bit products in LUTs and only the requant multiply uses a DSP48E1. Same RTL otherwise (`reports/M03_ooc_lut_mac_p8.csv`, reports in `reports/M03_ooc_lut_mac/`):

| Layer | LUT (LUT MAC -> DSP MAC) | FF | DSP48E1 | WNS (ns) |
|---|---|---|---|---|
| conv1 | 1,070 -> 326 | 849 -> 502 | 1 -> 9 | +1.077 -> +3.241 |
| conv2 | 1,543 -> 798 | 1,803 -> 1,444 | 1 -> 9 | +0.999 -> +1.425 |
| conv3 | 2,119 -> 1,366 | 3,066 -> 2,615 | 1 -> 9 | +0.887 -> +1.241 |
| Total | 4,732 -> 2,490 (-47%) | 5,718 -> 4,561 | 3 -> 27 | |

Data: [`M03_ooc_lut_mac_p8.csv`](M03_ooc_lut_mac_p8.csv) (LUT MAC, copy of `reports/M03_ooc_lut_mac_p8.csv`) and the P = 8 rows of [`M03_ooc_summary.csv`](M03_ooc_summary.csv) (DSP MAC).

## Success criteria
| # | Criterion | Target | Result |
|---|---|---|---|
| 1 | Bit-exact conv1, conv2, conv3 | 50/50 images per layer | PASS: 50/50 for each layer at P=8 (logs above); the 14 other P values 2/2 |
| 2 | Lint | 0 errors | PASS: 18/18 runs clean, 0 warnings, 0 errors |
| 3 | OOC synthesis | success, no latch, WNS >= 0 at 100 MHz | PASS: 17/17 routed, no latch, worst WNS +0.394 ns |
| 4 | Resource table (LUT/FF/DSP/BRAM) per configuration | from reports | PASS: table above, from `reports/M03_ooc_*_route_util.rpt` |
| 5 | Cycle formula matches simulation | deviation <= 2% | PASS: 15/17 exact, 2/17 differ by 1 cycle (max 0.0020%) |
| 6 | conv1-conv3 compute cycles at P = 8 (SPI excluded) | <= 200,000, simulated | PASS: 185,226 |

## Re-verifying M03 (from the repository root)
Tools: Icarus Verilog and Verilator from OSS CAD Suite, Verible, cocotb 2, Vivado 2022.2 (found on PATH or at `C:\Xilinx\Vivado\2022.2\bin\vivado.bat`). Shell: bash (Git Bash on Windows). Logs and reports go to `reports/` (not tracked).

```
# 1. packed weight ROMs match rtl/mem/convL_w.mem
python python/pack_weights.py --check

# 2. building blocks
python scripts/run_window3x3.py                                  # W=5/7/15, expect 3 x "TESTS=2 PASS=2 FAIL=0"
python scripts/run_requant.py                                    # expect "match 1000/1000", TESTS=2 PASS=2

# 3. deployed layers, all 50 vectors (conv2 takes about 17 min)
python scripts/run_conv3x3.py --layer conv1 --p 8 --nvec 50 > reports/sim_conv3x3_conv1_p8.log 2>&1
python scripts/run_conv3x3.py --layer conv2 --p 8 --nvec 50 > reports/sim_conv3x3_conv2_p8.log 2>&1
python scripts/run_conv3x3.py --layer conv3 --p 8 --nvec 50 > reports/sim_conv3x3_conv3_p8.log 2>&1

# 4. the other 14 configurations of the P sweep, 2 vectors each (also gives their cycle counts)
for c in conv1:1 conv1:2 conv1:4 conv1:16 conv2:1 conv2:2 conv2:4 conv2:16 conv2:32 \
         conv3:1 conv3:2 conv3:4 conv3:16 conv3:32; do
  python scripts/run_conv3x3.py --layer ${c%:*} --p ${c#*:} --nvec 2 > reports/sim_conv3x3_${c%:*}_p${c#*:}.log 2>&1
done
# each log ends with "RESULT <layer> P=<P> NVEC=<n>: TESTS=2 PASS=2 FAIL=0"

# 5. lint, expect "RUNS=18 CLEAN=18 ISSUES=0"
python scripts/lint_conv3x3.py

# 6. cycle table, expect "all deviations <= 2% and P=8 total <= 200,000"
python scripts/cycles_conv3x3.py

# 7. Vivado OOC sweep, 17 configurations (about 40 min) -> reports/M03_ooc_summary.csv
python scripts/sweep_conv_ooc.py
```

## Known limits (for M04/M06)
- The input waits while a window is computed: at P = 8 the layers run one after another in 185,226 cycles; a 3-layer pipeline (M04) would be limited by conv2 (97,754 cycles).

## Open issues
1. **conv2 P=1 and P=16 are one cycle shorter than the formula** (779,154 vs 779,155 and 49,089 vs 49,090); the other 15 configurations, conv2 P=2/4/8/32 included, match exactly. Not explained yet; inside the 2% criterion, but it means the formula does not describe every case of the control logic exactly.
2. **conv3 uses 8 BRAM36 for every P, also P = 1.** The ROM holds 18,432 weights (147,456 bits = 4.0 RAMB36 of 36 Kb). Suspected cause, not verified: Vivado rounds the ROM depth up to a power of two. At P = 1 the ROM is 18,432 x 8 bits, rounded to 32,768 x 8 = 262,144 bits = 8 RAMB36 of 32 Kb; at P = 8 (2,304 x 64 -> 4,096 x 64) and P = 32 (576 x 256 -> 1,024 x 256) the rounded size is also 262,144 bits, which matches the constant 8. To be checked in the BRAM section of the utilization report or with a ROM depth that is a power of two.
3. **Vivado 2022.2 sometimes loses its own temporary files in `.Xil`** at the start of `synth_design` (`couldn't read file ".../.Xil/Vivado-<pid>-.../realtime/conv_ooc_top.tcl"`, then `[Designutils 20-411] ... could not be deleted and may be locked`). 4 of 17 runs failed this way in the first sweep, also once with a separate working directory. Handled by `scripts/sweep_conv_ooc.py`: each run has its own working directory and a failed run is retried once in a new process (the rerun of the 4 needed one retry). Suspected cause, not verified: antivirus scanning of the temporary files.
