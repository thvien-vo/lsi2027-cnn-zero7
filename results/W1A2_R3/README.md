# W1A2-R3: wider first and last layer, and computing while the image arrives

R3 widens the first and the last layer of W1A2-R2 and hides most of its first three layers in the SPI transfer. Pins, SPI protocol, clocks and the 1 / 2 / 4 view rule are those of W1A2-R2.

Weights: `models/w1a2_r3/canonical_ft_ep104.npz`, 120 more epochs from `models/w1a2_r2/next_rtl_m1_champion` with [finetune.py](../../python/w1a2_r3/finetune.py).

Status: RTL simulated bit-exactly and routed at 120 MHz with timing met: [bitstream and reports](reports_zero7_120mhz). Not yet on the board. The 4,000 test images are unopened.

## Choose matching artifacts

The archived 100 MHz build contains the first weights. Use the archived 120 MHz build or rebuild at 100 MHz from epoch 104 before checking `tb/w1a2_r3/vec`. The stop thresholds are 5000 and 10000. See the [board checklist](../../host/README.md#check-w1a2-r3-on-the-pi).

For the current 58 vectors, MODE 1 uses 44 one-view and 14 two-view predictions. MODE 3 uses 44, 7 and 7 predictions at one, two and four views. Keep the older logs below for comparison. Fresh simulator output goes to `reports/W1A2_R3/logs`.

## Results

| Mode 3 (1, 2 or 4 views) | R2 | R3, first weights | R3, fine-tuned |
|---|---:|---:|---:|
| CIFAR-10 validation, 2,000 images | 93.30% | **94.25%** | 94.05% |
| Outside CIFAR-10 (CINIC-10 ImageNet part), 4,000 images | 79.28% | 83.08% | **84.13%** |
| Dog, outside CIFAR-10, 1,000 images | 68.1% | 75.5% | **79.2%** |
| Mean over the 6,000 images, 100 MHz | 3.033 ms | 2.685 ms | **2.390 ms** |
| Mean over the 6,000 images, 120 MHz | 2.691 ms | 2.393 ms | **2.146 ms** |
| Stop limits M1 / M2 | | 9753 / 19506 | 5000 / 10000 |

| Same for both R3 weight sets | R2 | R3 |
|---|---:|---:|
| Byte 0 to label, 1 / 2 / 4 views, 100 MHz, SCLK 25 MHz | 2.349 / 3.715 / 6.448 ms | **1.884 / 3.414 / 6.474 ms** |
| Same at 120 MHz | 2.121 / 3.260 / 5.537 ms | **1.725 / 3.000 / 5.550 ms** |
| BRAM36 / DSP48E1 | 37 / 0 | 37 / 0 |
| LUT / FF, Vivado 2022.2, routed at 120 MHz | 8,368 / 10,678 | 8,345 / 10,606 |
| Setup slack inside `clk_sys` / over all paths, 100 MHz | +1.726 / +1.287 ns | +1.695 / +1.109 ns |
| Setup slack inside `clk_sys` / over all paths, 120 MHz | +0.934 / +0.934 ns | +0.591 / +0.591 ns |
| Power at 100 / 120 MHz, vectorless estimate | 0.413 / 0.468 W | 0.457 / 0.519 W |

Accuracy is the integer golden model on validation images. The epoch and the stop limits were chosen on these images, so the gain of the fine-tuned weights is optimistic: over the last 20 epochs the mean with four views is 77.8% for dog (first weights 76.0%) and 83.57% outside CIFAR-10 (83.38%). Four views are 0.4% slower than in R2 at 100 MHz, because views 2 to 4 repeat the heavier first layer in full.

| R3 mode, fine-tuned | CIFAR-val | Outside | Mean time 100 MHz | 120 MHz |
|---|---:|---:|---:|---:|
| 0: 1 view | 92.95% | 82.40% | 1.884 ms | 1.725 ms |
| 1: 1 or 2 views | 94.10% | 83.68% | 2.092 ms | 1.898 ms |
| 2: 2 views | 94.40% | 83.78% | 3.414 ms | 3.000 ms |
| 3: 1, 2 or 4 views | 94.05% | 84.13% | 2.390 ms | 2.146 ms |
| 4: 4 views | 94.10% | 84.13% | 6.474 ms | 5.550 ms |

## What changed in the RTL

- **First layer.** An odd 4-bit weight is 8 p3 + 4 p2 + 2 p1 + p0 with p = +1 or -1. Plane b with pixel bit pair j has the weight 2^(b + 2j), and pairs with the same weight share a cycle. This takes 10 cycles per channel instead of 16. The cache word t of a pixel holds bit pairs 3 - t and 4 - t, so five words are loaded.
- **Weights of the first layer.** Six words per channel, 288 in total, in the free end of the weight ROM (12,272 of 12,288 words used).
- **PE.** 17-bit accumulator. All thresholds of the first layer share their top four bits, which `gen.py` checks, so the three comparators stay 13 bits wide.
- **Head.** The last layer gives one channel every 16 cycles. One unit multiplies the channel sum (0..48) by four signed 8-bit weights, three base-4 digits and one accumulation per class. The weights fill the last 128 words of the threshold ROM.
- **Bands.** In view 0 the three 32x32 layers run in eight bands of rows that follow the received rows. `python/w1a2_r3/bands.py` finds the limits with a dynamic program. 10,654 cycles of these layers remain after the last byte.
- **Dropped frames.** `spi_frame_r3` reports them with `img_bad`, which clears the core. A result leaves the core only after the frame was confirmed complete.

## Verification

Logs in [`logs/`](logs/). Everything runs with `bash scripts/w1a2_r3/regress.sh`. With the fine-tuned weights the golden, mode 3, the stop limits and the SPI top were run again. The logs of modes 0, 1, 2 and 4, of the other byte rates and of the injected faults are from the first weights; since then the RTL changed only in the two limit constants.

- `golden.py`: recomputes 6,000 images x 4 views, no difference to the scores in the model export ([golden_check.json](golden_check.json)).
- Core test, 58 images x 5 modes at the rate of a 25 MHz SPI: scores after every view, label, number of views, every stored feature word of image 0 in all 16 layers and four views.
- Same test with one byte per cycle, with random gaps, and with the stop limits set exactly to the margins of two images and one above.
- Dropped frames at four points, reset in every view, a confirmation that comes long after the core is done.
- SPI top, 12 images, SCLK 25 and 16.67 MHz, clk_sys 100 and 120 MHz: malformed frames, reset during the transfer, traffic while busy, short result read, LEDs, cycle counter.
- 28 injected faults, all detected ([logs/mutation.log](logs/mutation.log)).

## Checks without external datasets

Run these from the repository root. The first two commands validate fixture shape and ROM contents at the word level. The host tests use NumPy and exercise a mock SPI link. Verilator, GNU Make and a C++ compiler are required for the last command.

```sh
python3 scripts/w1a2_r3/check_inputs.py
python3 -m unittest discover -s scripts/w1a2_r3 -v
python3 -m unittest discover -s host -v
N=2 GAP=32 bash scripts/w1a2_r3/sim.sh 3
```

Check that the final line starting with `CORE_PASS` reports exactly two images. Missing or malformed vectors must stop the run. The SPI test also rejects a full image followed by three stray bits, and tests a read that ends one bit before a complete result. A Vivado build with invalid or negative setup or hold slack exits before writing a new bitstream.

## Full validation and build

```sh
export W1A2_FOUR_CLASSES=/path/four_classes.npz W1A2_OOD=/path/cinic10_imagenet_4cls.npz
python3 python/w1a2_r3/golden.py                    # 6,000 validation images, about 5 minutes
python3 python/w1a2_r3/gen.py vectors               # ROMs, layer table, test vectors
bash scripts/w1a2_r3/regress.sh                     # Verilator, about 40 minutes on two cores
bash scripts/w1a2_r3/run_vivado.sh 100              # Linux; Windows: run_vivado.ps1 -Mhz 100
```

Keep `python/w1a2_r3/final_test.py` separate from routine regression. Only the team responsible for the frozen submission should run it once, after the model, limits and mode are fixed.

## Limits

- [reports_zero7_120mhz](reports_zero7_120mhz) is the build of the fine-tuned weights. [reports_zero7_100mhz](reports_zero7_100mhz) still holds the first weights and limits. Power is a vectorless estimate (confidence level: medium).
- The band limits are tuned for 100 MHz and SCLK 25 MHz. Other rates work, because every band waits for its rows, but hide less.
- The next image can be sent only after the result was read, as in R2.
