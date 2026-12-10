# M04 - Pooling, fully connected layer, SPI and top level

M04 completes the network on the FPGA:
- the three conv layers of M03 are joined with pooling, channel gathering and the fully connected layer into one streaming core, `cnn_core`;
- the core is wrapped with an SPI slave, an image buffer, an MMCM clock, a reset, a cycle counter and LEDs (`top_zero7`).

Reference for every check:
- the integer golden model `python/golden.py`;
- the 50 test vectors in `tb/vectors/`;
- `spec/system_spec.md` v7.

All numbers below are copied from the simulation logs and Vivado reports named next to them. CSV data:
- [`M04_resources_timing.csv`](M04_resources_timing.csv)
- [`M04_cycles.csv`](M04_cycles.csv)
- [`M04_pipe_prediction.log`](M04_pipe_prediction.log)

## Blocks
| Step | File | Function | Test |
|---|---|---|---|
| M04.1 | `rtl/maxpool2x2.v` | 2x2 max pooling, stride 2, odd last row/column dropped, valid/ready | `scripts/run_maxpool.py` |
| M04.2 | `rtl/fc_argmax.v` | 256 -> 4 logits (int32), one DSP48E1. Label = the smallest index among equal maxima. | `scripts/run_fc.py` |
| M04.3 | `rtl/sync2ff.v`, `rtl/spi_slave.v`, `rtl/spi_frame.v` | SPI mode 0 slave with 2-FF synchronizers (SCLK <= clk_sys/4). Image frame of 3,072 bytes, result frame of 6 bytes. | `scripts/run_spi.py` |
| M04.4 | `rtl/chan_gather.v`, `rtl/stream_stall.v`, `rtl/cnn_core.v` | Byte-to-pixel channel gathering, the whole streaming chain, and a stall injector for tests (`STALL_TEST`) | `scripts/run_cnn_core.py` |
| M04.5 | `rtl/rst_sync.v`, `rtl/clk_rst.v`, `rtl/img_buffer.v`, `rtl/top_logic.v`, `rtl/top_zero7.v` | MMCM 20 -> 100 MHz with a reset held 16 cycles after lock. 1024 x 24 image buffer, cycle counter, LEDs, pin wrapper. | `scripts/run_top.py` |
| M04.6 | `scripts/synth_m04.tcl` | Vivado checks: resources, timing, clocks, CDC, ASYNC_REG, stall logic | Vivado 2022.2 batch |

## Architecture: streaming chain (A)
conv1 -> gather16 -> pool1 -> conv2 -> gather32 -> pool2 -> conv3 -> gather64 -> pool3 -> fc_argmax.
- Every junction (J0..J10) is a valid/ready interface. A valid signal stays high with stable data until the transfer happens (spec v6, section 4).
- The layers overlap in time: conv2 starts when pool1 has its first pixel, not when conv1 has finished.
- `chan_gather` turns the byte stream of a conv layer (order row, column, channel) into one C x 8-bit pixel per transfer for the next layer.
- With `STALL_TEST = 1`, a `stream_stall` gate on each junction J1..J9 blocks transfers at random, driven by the testbench through `dbg_stall`. With `STALL_TEST = 0` (the default), the gate is a plain wire; Vivado confirms that no stall logic is left (see the checks below).

### Comparison with layer-by-layer execution
| Execution | Compute cycles | Includes | Source |
|---|---|---|---|
| (A) streaming chain, measured | **123,702** | conv1..conv3, pool1..pool3, fc and argmax | `reports/sim_cnn_core.log` |
| layers one after another | 185,226 | conv1 + conv2 + conv3 only (pool and fc not included) | `results/M03/M03_conv.md` |

- The streaming chain is 61,524 cycles (33.2 %) shorter while it also does pool and fc. Layer-by-layer execution would need even more than 185,226 cycles, because pool, fc and the feature-map writes come on top.
- The chain is limited by conv2. It starts at cycle 1,877 (`M04_pipe_prediction.log`). On its own, conv2 takes 97,754 cycles (M03). conv3 and fc finish shortly after conv2.

## Cycles
Event times come from the cycle model `scripts/pipe_model.py` (row "fc first accept" below).

| Quantity | Cycles | us at 100 MHz | Source |
|---|---|---|---|
| Compute, predicted by `scripts/pipe_model.py` (written before the RTL simulation) | 123,688 | 1,236.88 | `M04_pipe_prediction.log` |
| Compute, measured (conv1 first accept -> fc `out_valid`) | **123,702** (all 50 images: min = max) | 1,237.02 | `reports/sim_cnn_core.log` |
| Deviation | +14 (+0.011 %; limit 2 %, and at most 200,000) | | |
| fc first accept (last pool3 pixel stream starts) | 80,704 | | `M04_pipe_prediction.log` |
| `fc_argmax` per frame | 1,035 | 10.35 | `reports/sim_fc.log` |
| Top-level `cycles` (spec v7: write of image byte 0 -> `out_valid`) | **221,983** (10/10 images) | **2,219.83** | `reports/sim_top.log` |

Breakdown of the top-level `cycles` (`tb/test_top.py`, monitor on the internal signals). The reported value also equals the observed value for every image.

| Part | Cycles | Meaning |
|---|---|---|
| A | 98,278 | Write of image byte 0 -> `img_ok`. 3,071 bytes x 32 cycles at SCLK = clk_sys/4, plus 6 cycles for the CE0 tail. |
| B | 3 | `img_ok` -> first pixel accepted by conv1 (BRAM read + output register) |
| C | 123,702 | first pixel accepted -> fc `out_valid`; equal to the compute cycles above |
| A + B + C | 221,983 | 23 less than 98,304 + 123,702 = 222,006, because byte 0 itself is not counted |

## Verification (cocotb 2 + Icarus Verilog)
| Test | Result | Log |
|---|---|---|
| pool1, pool2, pool3 | 50 vectors each bit-exact. Also 4 vectors with input gaps and output stalls. TESTS=2 PASS=2 for each pool. | `reports/sim_maxpool.log` |
| fc_argmax, vectors | 50 vectors: logits and labels bit-exact, 1,035 cycles per frame. Also 5 vectors with gaps and stalls. | `reports/sim_fc.log` |
| fc_argmax, ties | 21/21 cases give the smallest index among equal maxima: 2-, 3- and 4-way ties, ties at zero, negative ties, and `acc[3]` equal to the maximum of `acc[0..2]`. Mutating `>` into `>=` in either compare fails the test. | `reports/sim_fc.log` |
| SPI | 3/3 tests. Image frames at SCLK 40 ns (clk_sys/4), 53 ns (not a multiple of 10 ns) and 80 ns. Dropped frames: CE0 high mid-byte, short, empty, long, extra bits; each is followed by a correct 3,072-byte frame. Result frames: byte order, cut frames, frames while computing. | `reports/sim_spi.log` |
| chan_gather C = 16/32/64 | TESTS=2 PASS=2 each | `reports/sim_cnn_core.log` |
| cnn_core, no stalls | **50/50 images** bit-exact at 7 points (conv1, pool1, conv2, pool2, conv3, pool3, fc). 42,109,600 protocol checks at J0..J10, 0 violations. | `reports/sim_cnn_core.log` |
| cnn_core, random stalls at J1..J9 | 10 images back to back, bit-exact at 7 points | `reports/sim_cnn_core.log` |
| top_logic | 10/10 images via SPI. For each: byte 0 = 0x5A, label = golden, `cycles` = observed value, `done` and LEDs correct. All 4 labels covered. | `reports/sim_top.log` |
| rst_sync, img_buffer | TESTS=1 PASS=1; TESTS=2 PASS=2 | `reports/sim_top.log` |
| Lint (verible + verilator `-Wall`) | `RUNS=18 CLEAN=18 ISSUES=0` | `reports/lint_m04.log` |

All results above are with the final RTL, after the `fc_argmax` timing fix of M04.6. The `cnn_core` run (`reports/sim_cnn_core.log`, about 27 min) was compiled after the fix; its simulation binaries contain the new register `pre_val_q` and not the old signal `bestv_w`.

## Resources and timing (Vivado 2022.2, xc7s25csga225-1, clk_sys = 100 MHz, routed)
| Design | LUT (of 14,600) | FF | BRAM36 | DSP48E1 | Latch | WNS | TNS | Failing endpoints |
|---|---|---|---|---|---|---|---|---|
| `cnn_core` OOC, before the argmax fix | 6,646 (45.52 %) | 7,572 | 11 | 29 | 0 | **-0.425 ns** | -0.730 ns | 2 / 24,672 |
| `cnn_core` OOC, after the fix | 6,618 (45.33 %) | 7,606 | 11 | 29 | 0 | **+1.201 ns** | 0 | 0 / 24,706 |
| `top_zero7`, before the fix | 6,779 (46.43 %) | 7,727 | 12 | 29 | 0 | +0.152 ns | 0 | 0 / 25,418 |
| `top_zero7`, after the fix | 6,749 (46.23 %) | 7,761 | 12 | 29 | 0 | **+0.576 ns** | 0 | 0 / 25,452 |

Reports:
- utilization: `reports/M04_<core|top>_route_util[_before_argmax].rpt`;
- timing: `reports/M04_<core|top>_route_timing[_before_argmax].rpt`;
- latches: `reports/M04_<core|top>_checks[_before_argmax].txt`.

The "before" reports were made again from commit 845136b with the same script.

`top_zero7` also uses 1 MMCME2_ADV, 2 BUFGCTRL and 9 IOB. It has one more BRAM36 than `cnn_core`: the image buffer.

### The argmax timing fix (M04.6)
- **Before.** The argmax was 3 chained 32-bit signed compares in one cycle: `u_fc/acc_q_reg[1][9]` -> `u_fc/out_label_reg[0]`, 16 logic levels (10 CARRY4), data path 10.372 ns.
- **After.** In the last pixel the four outputs are accumulated one after another, 64 cycles each, so `acc[0..2]` are final at least 64 cycles before the argmax state. Their maximum (index and value, strict `>`) is now registered on every cycle. The argmax state only compares `acc[3]` with that register. No cycle was added: 1,035 / 123,702 / 221,983 are unchanged.
- **Worst paths now:**
  - `cnn_core`: inside conv3, `u_conv3/ci_q_reg[3]` -> DSP input of a MAC lane, 6 levels;
  - `top_zero7`: the reset, `u_clk_rst/u_rst/rst_q_reg` -> `u_pool3/col_q_reg[0]`, 1 level, 8.572 ns of routing (see Open issues).

### Where the LUTs are (`cnn_core`, after the fix)
| Block | LUT | of which LUTRAM | FF | BRAM36 | DSP |
|---|---|---|---|---|---|
| conv1 / conv2 / conv3 | 327 / 798 / 1,416 | 54 / 262 / 518 | 499 / 1,439 / 2,615 | 1 / 2 / 8 | 9 / 9 / 9 |
| gather16 / gather32 / gather64 | 388 / 773 / 1,542 | 0 | 133 / 262 / 519 | 0 | 0 |
| pool1 / pool2 / pool3 | 141 / 271 / 654 | 128 / 256 / 512 | 267 / 524 / 1,031 | 0 | 0 |
| fc_argmax | 310 | 0 | 317 | 0 | 1 |
| Total | 6,618 | 1,730 | 7,606 | 11 | 29 |

Source: `reports/M04_core_route_util_hier.rpt`. Vivado notes that the sum of the blocks can exceed the total because of LUT combining across the hierarchy.

### Checks of the top level (`reports/M04_top_checks.txt`, `reports/M04_top_clocks.rpt`)
| Check | Result |
|---|---|
| Clock from the MMCM | `clk0`, period 10.000 ns, source `u_clk_rst/u_mmcm/CLKOUT0`, attributes P,G,A. `clk_20m` is 50.000 ns. |
| ASYNC_REG | 8 flip-flops: the 6 of `sync2ff` (`s1_q[0..2]`, `s2_q[0..2]`) and the 2 of `rst_sync`. Each `s1_q[k]` drives only `s2_q[k]`. |
| Stall logic with `STALL_TEST = 0` | 0 cells matching `*stall*` or `stream_stall`; the 9 `dbg_stall` ports drive 0 leaf pins. Positive control with `STALL_TEST = 1`: 40 cells, 33 loads (`reports/M04_stall1_checks.txt`). |
| `report_cdc` | See Open issues 1 |

## Success criteria
| # | Criterion | Target | Result |
|---|---|---|---|
| 1 | Bit-exact whole network | 50/50 images, logits and labels | PASS: 50/50 images bit-exact at 7 points incl. fc logits and labels, 0 protocol violations; 10 images with random stalls bit-exact (`reports/sim_cnn_core.log`, final RTL) |
| 2 | SPI protocol of spec section 6 | 100 % bytes correct, dropped frames handled | PASS: 3/3 tests, every frame 3,072/3,072 bytes, 6 kinds of dropped frame (`reports/sim_spi.log`) |
| 3 | `cnn_core` resources | LUT <= 60 %, DSP <= 80, BRAM <= 45, from reports | PASS: 45.33 % LUT, 29 DSP, 11 BRAM36 (`reports/M04_core_route_util.rpt`). Timing at 100 MHz: WNS +1.201 ns. |
| 4 | Inference latency | compute cycles and spec `cycles`, in us at 100 MHz | Compute 123,702 cycles = 1,237.02 us; `cycles` 221,983 = 2,219.83 us (SCLK = clk_sys/4) |

## Re-verifying M04 (from the repository root)
Tools: OSS CAD Suite (Icarus Verilog, Verilator), Verible, cocotb 2 with cocotbext-spi, and Vivado 2022.2 (`C:\Xilinx\Vivado\2022.2\bin\vivado.bat`). Shell: bash (Git Bash on Windows). Logs go to `reports/`, which is not tracked.

```
# 1. cycle prediction (before any RTL simulation)
#    expect "PREDICTION compute cycles ... = 123,688"
python scripts/pipe_model.py

# 2. blocks
#    each RESULT line: FAIL=0
python scripts/run_maxpool.py   > reports/sim_maxpool.log 2>&1
python scripts/run_fc.py        > reports/sim_fc.log 2>&1      # also "21/21 cases"
python scripts/run_spi.py       > reports/sim_spi.log 2>&1

# 3. lint, expect "RUNS=18 CLEAN=18 ISSUES=0"
python scripts/lint_m04.py      > reports/lint_m04.log 2>&1

# 4. whole chain, 50 images + 10 images with stalls (about 30 min)
#    expect "50 images bit-exact at 7 points", "compute cycles measured 123702"
python scripts/run_cnn_core.py  > reports/sim_cnn_core.log 2>&1
#    quick version: 5 + 3 images, about 5 min
python scripts/run_cnn_core.py --quick > reports/sim_cnn_core_quick.log 2>&1

# 5. top level, 10 images via SPI (about 4 min)
#    expect "10/10 images" and "cycles 221983 = A 98278 + B 3 + C 123702"
python scripts/run_top.py       > reports/sim_top.log 2>&1

# 6. Vivado, about 3 min per mode; last line "M04_DONE <mode> ..."
#    stall1 expects stall_cells=40, core WNS=1.201, top WNS=0.576
for m in stall1 core top; do
  mkdir -p reports/vivado_run/m04_$m
  (cd reports/vivado_run/m04_$m && vivado -mode batch -nojournal -nolog \
     -source ../../../scripts/synth_m04.tcl -tclargs $m > ../../M04_$m.log 2>&1)
  tail -1 reports/M04_$m.log
done
```

## Open issues
1. **`report_cdc` does not analyse the paths from the SPI pins.**
   - What happened: the full report and `report_cdc -from [get_clocks spi_async] -to clk0` (`reports/M04_top_cdc.rpt`, `reports/M04_top_cdc_spi.rpt`) both say only "All paths are Safely Timed".
   - Why: Vivado logs `INFO [Timing 38-314]`. `report_cdc` only analyses crossings where both sides have a clock, and the SPI pins are only constrained to a virtual clock.
   - Evidence used instead:
     - `reports/M04_top_clock_interaction.rpt` shows 3 endpoints `spi_async -> clk0`, "Ignored, Asynchronous Groups". That is one endpoint per SPI input pin; which cells they are was not listed.
     - The structural ASYNC_REG check above: 6 FFs, each first stage drives only its second stage.
   - For M05: try a real clock on `spi_sclk` with the real pin constraints.
2. **The reset net is now the critical path of `top_zero7`.**
   - What happened: `u_clk_rst/u_rst/rst_q_reg` has 403 loads (`FLAT_PIN_COUNT` 404, `reports/M04_top_fanout.log`). Its worst path is 1 logic level, but 8.572 ns of routing (slack +0.576 ns).
   - Note: the nets with the highest fanout are datapath enables, for example `u_conv3/u_win/u_lb/in_fire` with 2,843 loads (`reports/M04_top_high_fanout.rpt`).
   - If timing gets worse with the real pin locations in M05: set `MAX_FANOUT` on `rst_q`, or use replicated reset registers.
3. **LUT count about twice the planning estimate** (6,749 at the top level against about 3.3K). The largest parts are not the conv layers:
   - `chan_gather`, 2,703 LUT;
   - `maxpool2x2`, 1,066 LUT, of which 896 LUTRAM for the row buffers;
   - LUTRAM in total, 1,730: conv line buffers 816, pool row buffers 896, others 18.
   - These are the candidates if room is needed for an extra layer, for example:
     - gathering into BRAM or SRL instead of registers and multiplexers;
     - BRAM row buffers in the pool layers.
4. **Vivado 2022.2 sometimes fails at the start of `synth_design`** (same as M03 Open issue 3).
   - Several M04 runs failed at the first `synth_design`, while Vivado was reading its own temporary files. Most of those logs were overwritten by later runs. In the five logs kept, one run shows it: `reports/M04_stall1.log`, "M04_SYNTH_RETRY 1: ERROR: [Common 17-69] Command failed: Vivado Synthesis failed".
   - `scripts/synth_m04.tcl` retries up to 3 times in the same process. Every retried run passed at the second attempt.
   - Suspected cause, not verified: antivirus scanning of `.Xil`.
