# M05 - Running on the ZERO7 board

**Status: steps 1 to 6 done; step 7 (live camera demo) NOT DONE, so M05 is not complete.**

Purpose: run the int8 network of M02 to M04 on the real FPGA, with a Raspberry Pi 5 sending images over SPI, and measure:
- whether the labels from the board equal the labels of the integer golden model `python/golden.py`;
- the latency seen by the FPGA cycle counter and by the Raspberry Pi;
- the highest SPI speeds that still give correct results.

Main result: on all 4,000 test images, at two SPI settings, the board gives 0 label mismatches against the golden model and 0 protocol errors. Median round trip at the fastest setting: 2.311 ms.

Measured numbers are copied from the logs and reports named next to them. Published data:
- [`M05_bench.csv`](M05_bench.csv): the two runs over the full test set;
- [`M05_spi_sweep.csv`](M05_spi_sweep.csv): the two SPI speed sweeps;
- [`logs/`](logs/): console logs of the Raspberry Pi.

Vivado reports are written to the local work folder of the build (not tracked); they are named below as `M05_top_*.rpt`.

## Setup
| Item | Value |
|---|---|
| Board / host | ZERO7 (`xc7s25csga225-1`) plugged onto a Raspberry Pi 5 |
| Configuration | JTAG at 3 MHz |
| Tool | Vivado 2022.2, non-project batch flow, `scripts/build_top.tcl` |
| Design | `rtl/top_zero7.v` with `constraints/project.xdc`; 20 MHz board clock, `clk_sys` = 100 MHz from the MMCM |
| Link | SPI0 CE0, mode 0; `done` on GPIO25 (spec section 6) |
| Software on the Pi | `pi/cnn_client.py` (single vectors), `pi/bench.py` (test set and sweeps), with `spidev` and `gpiozero` |
| Test data | the 50 vectors of `tb/vectors/`; the 4,000 test images exported by `python/export_pi_testset.py` |

Before it opens SPI or a GPIO, the client checks with `pinctrl` that the Pi does not drive any pin driven by the FPGA (GPIO6, 9, 13, 19, 25).

## Smoke test (`board/m00_smoke/`)
A small design with a 20 MHz counter, one input from the Pi, two LEDs and an ILA checks the bring-up path before the network is loaded.

| Quantity (routed) | Value |
|---|---|
| LUT / FF / BRAM36 / DSP48E1 | 1,166 / 1,913 / 0.5 / 0 (with the ILA and debug hub) |
| `clk`, 20 MHz: WNS / WHS | +42.794 ns / +0.094 ns |
| Debug hub TCK, 33 ns period: WNS / WHS | +27.252 ns / +0.097 ns |

Source: the utilization and timing summary reports of the local smoke project (`smoke_top_utilization_placed.rpt`, `smoke_top_timing_summary_routed.rpt`).

Visual observations on the board and in the ILA window (not log data):
- D5 blinks at 1 Hz.
- D6 is active-low: it is on when GPIO27 = 0.
- In the ILA, `gpio27_sync` rises 2 `clk` cycles after `rp_gpio27` (samples 512 and 514), as expected from the 2-FF synchronizer.

## Build of `top_zero7`, compared with M04
Same RTL as M04. M05 adds the real pin locations, IO standards, pull-ups and false paths of `constraints/project.xdc`.

| Quantity (routed, `clk_sys` = 100 MHz) | M04 | M05 |
|---|---|---|
| LUT (of 14,600) | 6,749 (46.23 %) | 6,748 (46.22 %) |
| FF | 7,761 | 7,761 |
| BRAM36 | 12 | 12 |
| DSP48E1 | 29 | 29 |
| Latch | 0 | 0 |
| WNS / TNS | +0.576 ns / 0 | **+1.122 ns** / 0 |
| WHS / THS | +0.033 ns / 0 | +0.024 ns / 0 |
| Failing endpoints | 0 / 25,452 | 0 / 25,452 |

Sources: M04 from [`M04_resources_timing.csv`](../M04/M04_resources_timing.csv); M05 from `M05_top_util.rpt`, `M05_top_timing.rpt` and `M05_top_checks.txt`.

- The WNS difference comes from a new placement with other constraints (and the M04 build ran on Windows, the M05 build on Linux). The causes were not separated.
- The worst setup path is now inside conv3, `u_conv3/ci_q_reg[3]` -> DSP input of a MAC lane, 6 logic levels, data path 8.376 ns. The reset net, which was the worst path in M04, is no longer the worst one.
- All 9 ports match the expected pin, IO standard and pull type. 0 unrouted nets, 0 critical warnings.
- DRC: 27 warnings of one type (DPIP-1, DSP input not pipelined). Methodology: 0 violations.
- Power (`M05_top_power.rpt`): 0.275 W total (0.213 W dynamic, 0.062 W static). This is a Vivado estimate with confidence level "Medium" and no simulation activity file, not a measurement.

## 50 test vectors
Image and result frames at 1 MHz, `pi/cnn_client.py`. Source: [`logs/f0_50img_1MHz.log`](logs/f0_50img_1MHz.log).
- 50/50 labels equal the golden label, 0 errors. All 4 labels occur.
- Median `cycles` 2,583,612, which is 1.0012 x the theoretical minimum of 2,580,511 for an ideal 1 MHz clock without gaps between bytes.
- Visual observation (not log data): the three result LEDs are off after configuration and showed the right colors for the first 10 vectors, so they are active-high. These 10 vectors contain no dog, so green alone was not part of this observation.

## 4,000 test images
The whole test set, 1,000 images per class. Sources: [`M05_bench.csv`](M05_bench.csv), [`logs/f0_4000_1MHz.log`](logs/f0_4000_1MHz.log), [`logs/f0_4000_25MHz.log`](logs/f0_4000_25MHz.log).

| Quantity | Image 1 MHz, result 1 MHz | Image 25 MHz, result 12.5 MHz |
|---|---|---|
| Labels equal to the golden model | 4,000/4,000 | 4,000/4,000 |
| Label mismatches / protocol errors | 0 / 0 | 0 / 0 |
| Accuracy against the true labels | 3,266/4,000 = 81.65 % | 3,266/4,000 = 81.65 % |
| `cycles` min / median / max | 2,583,470 / 2,583,872 / 2,585,125 | 224,086 / 224,128 / 226,941 |
| Estimated image SCLK | 0.999 MHz | 24.466 MHz |
| Round trip, median | 25.994 ms | 2.311 ms |
| Round trip, 99th percentile | 26.015 ms | 2.314 ms |

The accuracy equals the golden model accuracy of M02 (3,266/4,000), as it must when every label is equal.

## SPI speed
1,000 images per speed (the first 1,000 of the test set, which is why the accuracy is 816/1,000 = 81.60 % in every row). Times are medians in ms, except p99. Source: [`M05_spi_sweep.csv`](M05_spi_sweep.csv).

### Image frames (result frames at 1 MHz)
Log: [`logs/f0_sweep_tx.log`](logs/f0_sweep_tx.log).

| Requested MHz | Estimated MHz | Match | Mismatch | Errors | `cycles` median | Round trip | p99 | Image transfer | Wait for done | Result read |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.996 | 1000/1000 | 0 | 0 | 1,354,839 | 13.696 | 13.711 | 12.428 | 1.181 | 0.087 |
| 4 | 3.981 | 1000/1000 | 0 | 0 | 740,883 | 7.553 | 7.567 | 6.283 | 1.184 | 0.086 |
| 8 | 7.639 | 1000/1000 | 0 | 0 | 445,343 | 4.587 | 4.598 | 3.315 | 1.187 | 0.086 |
| 10 | 9.901 | 1000/1000 | 0 | 0 | 371,847 | 3.852 | 3.859 | 2.579 | 1.187 | 0.085 |
| 12.5 | 12.338 | 1000/1000 | 0 | 0 | 322,840 | 3.360 | 3.368 | 2.085 | 1.190 | 0.085 |
| 16 | 14.114 | 1000/1000 | 0 | 0 | 297,785 | 3.108 | 3.117 | 1.834 | 1.190 | 0.085 |
| 20 | 19.664 | 1000/1000 | 0 | 0 | 248,653 | 2.609 | 2.621 | 1.326 | 1.199 | 0.083 |
| 25 | 24.463 | 1000/1000 | 0 | 0 | 224,139 | 2.363 | 2.367 | 1.081 | 1.200 | 0.082 |

### Result frames (image frames at 10 MHz)
Log: [`logs/f0_sweep_rx.log`](logs/f0_sweep_rx.log). The estimated speed is that of the image frames; the real speed of the result frames was not estimated.

| Requested MHz (result) | Estimated MHz (image) | Match | Mismatch | Errors | `cycles` median | Round trip | p99 | Image transfer | Wait for done | Result read |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.125 | 9.908 | 1000/1000 | 0 | 0 | 371,662 | 3.797 | 3.808 | 2.555 | 1.200 | 0.042 |
| 6.25 | 9.903 | 1000/1000 | 0 | 0 | 371,805 | 3.803 | 3.813 | 2.577 | 1.188 | 0.037 |
| 12.5 | 9.910 | 1000/1000 | 0 | 0 | 371,625 | 3.790 | 3.796 | 2.555 | 1.202 | 0.033 |

- Every tested speed gives 0 label mismatches and 0 protocol errors. The failure limit was not reached: 25 MHz (clk_sys/4) is the maximum of the spec for image frames, and 12.5 MHz (clk_sys/8) is the recommended maximum for result frames. The client rejects higher values, so reading at 25 MHz was not tested.
- From 1 MHz to 12.5 MHz the result read drops only from about 0.085 ms to 0.033 ms, so the result speed has little effect on the round trip. The image speed dominates it.

## Latency
Round trip = from the start of the image transfer to the end of the result read, measured on the Pi with `time.perf_counter()`. Medians over 4,000 images, from [`M05_bench.csv`](M05_bench.csv):

| Part (time on the Pi) | Image 1 MHz, result 1 MHz | Image 25 MHz, result 12.5 MHz |
|---|---|---|
| Image transfer | 24.728 ms | 1.080 ms |
| Wait for done | 1.178 ms | 1.200 ms |
| Result read | 0.088 ms | 0.031 ms |
| Round trip | 25.994 ms | 2.311 ms |

- FPGA counter at 25 MHz: median 224,128 cycles = 2.241 ms at 100 MHz. It counts from the write of image byte 0 to the label, so it includes the image transfer. The simulation at exactly clk_sys/4 gives 221,983 cycles ([`M04_top.md`](../M04/M04_top.md)); the board needs 2,145 cycles (0.97 %) more.
- The compute time alone, 123,702 cycles = 1.237 ms, comes from simulation. It was not measured separately on the board.
- "Wait for done" is a time on the Pi, not the compute time. It starts when the SPI call returns to Python, and it is shorter than the simulated compute time; the likely reason is that the FPGA already computes while the call returns.

## Success criteria
| # | Criterion | Target | Result |
|---|---|---|---|
| 1 | Labels on the board equal the golden model | 100 % of the images run | PASS: 50/50 vectors, 4,000/4,000 images at both settings, 1,000/1,000 at each of the 11 sweep points |
| 2 | Timing after implementation | WNS >= 0, state the clock used | PASS: WNS +1.122 ns, WHS +0.024 ns at `clk_sys` = 100 MHz (`M05_top_timing.rpt`) |
| 3 | Latency | compute cycles, SPI time and end-to-end time | PASS: round trip 2.311 ms = image transfer 1.080 ms + wait for done 1.200 ms + result read 0.031 ms; compute cycles from simulation only (123,702) |
| 4 | Highest stable SPI speed | measured value | PASS: image frames 25 MHz requested (about 24.5 MHz estimated), result frames 12.5 MHz requested, 0 label mismatches and 0 protocol errors on 4,000 images; no failure limit found |
| 5 | Live demo: picture in front of the camera -> label and LEDs | video | **NOT DONE** (step 7) |

## How to reproduce
Replace `<repo>` and `<user>@<pi-host>` with your own values.

```
# 1. build, on the PC, in a work folder outside the repository (Vivado 2022.2 in PATH)
#    expect the last script line "M05_DONE top WNS=1.122 WHS=0.024 ..."
mkdir -p m05_top && cd m05_top
vivado -mode batch -nojournal -log build_top.log -source <repo>/scripts/build_top.tcl

# 2. load top_zero7.bit over JTAG (3 MHz) with the Vivado hardware manager

# 3. export the test set and copy everything to the Pi (SPI enabled), from <repo>
#    needs the CIFAR-10 files (python/data.py) and the golden labels (python/golden.py)
python3 python/export_pi_testset.py --out ../m05_testset
ssh <user>@<pi-host> 'mkdir -p cnn/testset'
scp pi/cnn_client.py pi/bench.py tb/vectors/manifest.json tb/vectors/img_*.hex \
    tb/vectors/label_*.txt <user>@<pi-host>:cnn/
scp ../m05_testset/* <user>@<pi-host>:cnn/testset/

# 4. on the Pi, in the folder cnn; exit code 0 only if every label matches
python3 cnn_client.py --vectors . --count 50
python3 bench.py --data testset --csv bench.csv --log errors.log
python3 bench.py --data testset --speed 25000000 --read-speed 12500000 --csv bench.csv --log errors.log
python3 bench.py --data testset --count 1000 --csv tx.csv --log tx_errors.log \
    --sweep 2000000,4000000,8000000,10000000,12500000,16000000,20000000,25000000
for r in 3125000 6250000 12500000; do
  python3 bench.py --data testset --count 1000 --speed 10000000 --read-speed $r \
      --csv rx.csv --log rx_errors.log
done
```

## Limitations
1. The benchmark checks the label and the protocol (`done`, header byte, label range); the FPGA accepts an image only if it has exactly 3,072 bytes. Individual image bits are not checked: a flipped bit that does not change the label would not be seen. The result is therefore "0 label mismatches and 0 protocol errors", not a bit error rate.
2. The sweeps used 1,000 images per speed. Only 1 MHz and the 25/12.5 MHz setting used all 4,000.
3. The estimated SCLK is 3,071 x 8 x 100 MHz / (median `cycles` - 123,711). It uses the FPGA cycle counter and the simulated compute time, so it is not an independent measurement of the clock. Requested and estimated speeds differ, for example 16 MHz requested and about 14.1 MHz estimated.
4. The compute time comes from simulation, and "wait for done" is a time on the Pi (see Latency).
5. The power value is a Vivado estimate.
6. The round trip does not include image loading and preprocessing on the Pi.
7. All runs used one board, one Raspberry Pi and one bitstream.

## Open issues
1. **Live camera demo (step 7, criterion 5) is not done.**
2. **SPI margin is unknown.** No tested speed failed, and the SPI waveforms were not measured.
3. **Clock domain crossing of the SPI pins** (M04 open issue 1): the SPI inputs are false paths in `constraints/project.xdc`, so Vivado does not time them. The evidence is still the structural check of the synchronizers in M04, now together with the board runs above. `report_cdc` with a real clock on `spi_sclk` was not tried.
4. **The LED polarity of D5** in the smoke test was not measured.
