# M03 - Convolution RTL

Network: baseline width_mult = 2 (spec v2), int8 weights, uint8 activations, per-channel requantization (spec section 3). Reference: the integer golden model `python/golden.py` and the 50 test vectors in `tb/vectors/` (M02.5).

## Blocks
| Step | File | Function | Test |
|---|---|---|---|
| M03.1 | `rtl/line_buffer.v`, `rtl/window3x3.v` | two-row line buffer and 3x3 sliding window, no padding | `scripts/run_window3x3.py` |
| M03.2 | `rtl/requant.v` | y = clamp((acc*M + 2^(n-1)) >> n, 0, 255), 1 DSP48E1, 4 cycles | `scripts/run_requant.py` |
| M03.3 | `rtl/conv_layer.v`, `python/pack_weights.py` | full conv layer: window, MAC engine, bias, requant, ReLU, valid/ready on both sides | `scripts/run_conv_layer.py` |

## Architecture of `conv_layer`
- Input and output are pixel streams with valid/ready (spec section 4); channel c sits at bits `[c*8 +: 8]`.
- For each 3x3 window the engine runs C_OUT x G steps, G = C_IN / CP. One step multiplies 9 x CP window bytes by 9 x CP weights read from one ROM word, sums them and accumulates over the G groups of one output channel. The bias is added on the first group; the 32-bit sum goes to `requant`.
- No new pixel is accepted while a window is processed, so `window3x3` keeps the window stable and the engine reads it in place (no copy of the 9 x C_IN x 8-bit window).
- Step pipeline: ROM read and window slice, products, per-tap sums, window sum, accumulator, then requant (4 cycles). Cycles per window = C_OUT x G + about 10.
- Weights are packed by `python/pack_weights.py` into `rtl/mem/<layer>_wp<CP>.mem` (word = all 9 taps of CP input channels of one output channel). The script checks itself by unpacking the words and recomputing `golden.conv3x3`.
- CP sets the number of multipliers (9 x CP) and the speed of each layer.

## Deployed configuration
| Layer | Input | Output | CP | Multipliers | ROM | Cycles per image (measured) | Time at 100 MHz |
|---|---|---|---|---|---|---|---|
| conv1 | 32x32x3 | 30x30x16 | 3 | 27 | 16 x 216 bit | 24,424 | 0.24 ms |
| conv2 | 15x15x16 | 13x13x32 | 2 | 18 | 256 x 144 bit | 45,179 | 0.45 ms |
| conv3 | 6x6x32 | 4x4x64 | 2 | 18 | 1,024 x 144 bit | 16,580 | 0.17 ms |

Cycles are counted in simulation from the first input pixel to the last output pixel of one frame at full rate. When the three layers run as a pipeline (M04), conv2 sets the throughput: about 45k cycles per image, about 2,200 images per second at 100 MHz.

## Verification (cocotb + Icarus Verilog)
| Configuration | Vectors | Tests | Result |
|---|---|---|---|
| conv1 CP=3 (deployed) | 50, back to back | streaming + random input gaps and out_ready stalls | PASS, 45,000 output pixels bit-exact |
| conv2 CP=2 (deployed) | 50 | same | PASS, 8,450 output pixels bit-exact |
| conv3 CP=2 (deployed) | 50 | same | PASS, 800 output pixels bit-exact |
| conv1 CP=1, conv2 CP=16, conv3 CP=4, conv3 CP=32 | 4 each | same | PASS |

Every output byte of every channel is compared with the golden layer output (`convK_XXX.hex`); the input of conv2 and conv3 is the golden pool output (`pool1`, `pool2`). Mutation check: flipping one bit of one weight of conv1 makes the test fail at the first affected pixel (row 2, column 28, channel 5).

Run: `python scripts/run_conv_layer.py` (about 15 minutes) or `python scripts/run_conv_layer.py --quick` (deployed CP, 4 vectors, about 2 minutes).

## Resource estimate (Yosys `synth_xilinx -family xc7`, before Vivado)
| Layer | DSP48E1 | LUT (logic) | LUTRAM (RAM32M) | FF | RAMB36 |
|---|---|---|---|---|---|
| conv1 | 28 | about 800 | 7 | 733 | 0 |
| conv2 | 19 | about 1,090 | 38 | 1,589 | 2 |
| conv3 | 19 | about 1,660 | 75 | 2,985 | 4 |
| Total | 66 of 80 | about 3,550 of 14,600 | 120 | about 5,300 of 29,200 | 6 of 45 |

DSP count = multipliers + 1 requant DSP per layer in the Yosys estimate.

## Vivado results (out-of-context synthesis + placement, xc7s25csga225-1, 100 MHz)
Run with the first RTL version, where Vivado chooses how to build the multipliers (same as `USE_DSP = 0`). Vivado 2022.2, `reports/M03_ooc_convK_*.rpt`.

| Layer | LUT | of which LUTRAM | FF | Block RAM tiles | DSP48E1 | WNS (setup) | Status |
|---|---|---|---|---|---|---|---|
| conv1 | 2,330 (16.0%) | 48 | 1,491 (5.1%) | 0 | 1 | +2.703 ns | timing met |
| conv2 | 2,201 (15.1%) | 256 | 2,144 (7.3%) | 2 | 1 | +2.436 ns | timing met |
| conv3 | 2,714 (18.6%) | 512 | 3,565 (12.2%) | 4.5 (4 RAMB36 + 1 RAMB18) | 1 | +1.998 ns | timing met |
| Total | 7,245 (49.6%) | 816 | 7,200 (24.7%) | 6.5 of 45 | 3 of 80 | min +1.998 ns | about 125 MHz possible |

- All three layers meet 100 MHz. Worst paths: conv1 and conv2 go through a multiplier built in LUTs (about 7.3-7.5 ns, 9 logic levels); conv3 goes from the step counter to the address of the weight BRAM (7.1 ns, 86% routing).
- Vivado builds the 63 small 9x8-bit multipliers in LUTs; only the 3 requant multiplies use DSP48E1. The conv layers then use half of the LUTs while 77 DSP48E1 stay unused, which leaves little room for pool, fc, SPI and the top level (M04).
### With `USE_DSP = 1` (default, multipliers in DSP48E1)
| Layer | LUT | of which LUTRAM | FF | Block RAM tiles | DSP48E1 | WNS (setup) | Status |
|---|---|---|---|---|---|---|---|
| conv1 | 412 (2.8%) | 48 | 363 (1.2%) | 0 | 28 | +2.166 ns | timing met |
| conv2 | 793 (5.4%) | 256 | 1,511 (5.2%) | 2 | 23 | +0.760 ns | timing met |
| conv3 | 1,306 (8.9%) | 512 | 2,935 (10.1%) | 4.5 | 23 | +1.299 ns | timing met |
| Total | 2,511 (17.2%) | 816 | 4,809 (16.5%) | 6.5 of 45 | 74 of 80 (92.5%) | min +0.760 ns | about 108 MHz possible |

- Compared with LUT multipliers: LUT 7,245 -> 2,511 (-65%), FF 7,200 -> 4,809 (-33%), DSP 3 -> 74. All layers still meet 100 MHz.
- Vivado also moves part of the 9-tap window sum of conv2 and conv3 into DSP48E1 (cascade through PCIN): 23 DSP each instead of 19. That path is now the worst one (conv2: 7.76 ns, 3 DSP48E1 in cascade, +0.76 ns).
- Only 6 DSP48E1 remain for M04. The fc layer (4 x 256 MACs) should run sequentially on 1-2 DSP or in LUTs; if more DSP are needed, set `USE_DSP = 0` for conv1 (frees 27 DSP for about 1,900 LUT).

Commands (from the repository root):

```
python python/pack_weights.py
for L in conv1 conv2 conv3; do
  vivado -mode batch -nojournal -nolog -source scripts/conv_layer_ooc.tcl -tclargs $L 1   # USE_DSP = 1
done
# -tclargs <layer> 0 gives the LUT-multiplier version (table above)
```

## Known limits (for M06/M08)
- The engine waits for the last result of a window before it starts the next one (about 10 idle cycles per window). Overlapping windows would cut conv1 from about 24k to about 16k cycles; conv2 and conv3 gain little.
- The accumulator passed to `requant` is 25 bits; the simulation prints `CONV_LAYER_ERROR` if a value does not fit (M02 bound: |acc| < 2^22, never seen on the vectors).
- The window registers of conv3 (9 x 32 x 8 = 2,304 bits) are most of its flip-flops.

## Success criteria
| # | Criterion | Target | Result |
|---|---|---|---|
| 1 | conv1, conv2, conv3 bit-exact with the golden model | all 50 vectors | PASS |
| 2 | Correct with input gaps and output backpressure | yes | PASS |
| 3 | Fits xc7s25 with room for pool, fc and SPI (M04) | DSP <= 80, LUT < 50% | PASS with `USE_DSP = 1`: 17.2% LUT, 74 of 80 DSP (DSP is the tight resource for M04) |
| 4 | Timing at 100 MHz | WNS >= 0 | PASS for all three layers (min +0.760 ns with `USE_DSP = 1`, +1.998 ns with LUT multipliers) |
