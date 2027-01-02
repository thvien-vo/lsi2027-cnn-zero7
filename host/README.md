# Running on the ZERO7 board

`zero7_host.py` runs on the Raspberry Pi 5 that carries the ZERO7. It works with every bitstream that uses the SPI protocol of `spec/system_spec.md` section 6: W1A2-R2, W1A2-R3 and the INT8 CNN.

## Once, on the Pi

```
sudo raspi-config nonint do_spi 0                 # enable SPI0, then reboot
sudo apt install -y python3-spidev python3-libgpiod python3-numpy python3-pil
ls /dev/spidev0.0                                 # must exist
cat /sys/module/spidev/parameters/bufsiz          # must be at least 3072 (default 4096)
```

Leave GPIO 6, 13 and 19 as inputs (the default). The FPGA drives the LEDs on these pins.

## Check W1A2-R3 on the Pi

Match the bitstream, operating clock and vector set before checking labels. The packaged R3 bitstream under `results/W1A2_R3/reports_zero7_100mhz/` uses the **first** weights. Its predictions can differ from the 58 epoch 104 vectors. For those vectors, choose one of these builds.

| Build | Bitstream | Host option |
|---|---|---|
| Epoch 104 at 120 MHz | `results/W1A2_R3/reports_zero7_120mhz/top_zero7_w1a2r3.bit` | `--clk 120` |
| Epoch 104 at 100 MHz | Build with `bash scripts/w1a2_r3/run_vivado.sh 100` and check `reports/W1A2_R3/vivado_100/summary.txt` for `TIMING_MET`. The bitstream is in the same output directory. | `--clk 100` |

On the PC, select the correct JTAG target and load the chosen configuration. The following example uses the archived 120 MHz build. Keep only the intended ZERO7 connected to the programmer.

```sh
vivado -mode batch -nojournal -nolog -source scripts/program_zero7.tcl -tclargs results/W1A2_R3/reports_zero7_120mhz/top_zero7_w1a2r3.bit
```

After `PROGRAM_OK`, run these commands from the repository root on the Pi. Stop at the first failure. Use `--clk 100` throughout for the 100 MHz build.

```sh
python3 host/zero7_host.py --clk 120 --sclk 1 --result-sclk 1 probe
python3 host/zero7_host.py --clk 120 probe
python3 host/zero7_host.py --clk 120 --csv r3.csv vectors --vec tb/w1a2_r3/vec --mode 3
```

Expect `PROBE_PASS` twice and `VECTORS_PASS 58/58`. The six result bytes carry the header, class and elapsed cycles. The CSV field `expected_passes` comes from `info.mem`. The `--mode` option selects the expected labels for the mode compiled into the FPGA. It cannot change that mode. The host counts matching labels. Verilator checks the internal scores.

## Load the W1A2-R2 example on the PC with the JTAG cable

```
vivado -mode batch -nojournal -nolog -source scripts/program_zero7.tcl \
  -tclargs results/W1A2_R2/reports_zero7_100mhz/top_zero7_w1a2.bit
```

The script must end with `PROGRAM_OK`. The FPGA forgets the bitstream at power-off.

## Check the W1A2-R2 example in this order

Stop at the first step that fails.

| Step | Command on the Pi | Expected |
| --- | --- | --- |
| 1. Link, slow clock | `python3 host/zero7_host.py --sclk 1 --result-sclk 1 probe` | `PROBE_PASS`, the LEDs show the label |
| 2. Link, full clock | `python3 host/zero7_host.py probe` | `PROBE_PASS` |
| 3. Expected labels | `python3 host/zero7_host.py --csv r2.csv vectors --vec tb/w1a2_r2/vec` | `VECTORS_PASS 71/71` |
| 4. Many runs | `python3 host/zero7_host.py vectors --vec tb/w1a2_r2/vec --repeat 50` | all labels equal |
| 5. Photos | `python3 host/zero7_host.py folder photos/` | accuracy and confusion matrix |
| 6. Camera | `python3 host/zero7_host.py camera` | live labels |

For a 120 MHz bitstream add `--clk 120` before the command.

The FPGA time in step 3 should be close to the simulation. It is longer when the Pi inserts gaps between bytes, because these count.

| 100 MHz, SCLK 25 MHz | 1 view | 2 views | 4 views |
| --- | --- | --- | --- |
| W1A2-R2 | 2.349 ms | 3.715 ms | 6.448 ms |
| W1A2-R3 | 1.884 ms | 3.414 ms | 6.474 ms |

## When a step fails

| Message | Look at |
| --- | --- |
| `UNEXPECTED (MISO must be 0 ...)` | FPGA not configured, or MISO (GPIO9, pin A7) not connected |
| `done stayed low` at 25 MHz only | signal quality of SCLK: try `--sclk 20`, then `--sclk 12.5` |
| `done stayed low` at every clock | SPI not enabled, CE0 (GPIO8, D9) or done (GPIO25, C9) |
| `bad result frame` | the result clock: try `--result-sclk 5` |
| labels differ from the golden model | bitstream and `--vec` belong to different models |

## Test the host without hardware

```sh
python3 -m unittest discover -s host -v
python3 host/zero7_host.py --sim probe
python3 host/zero7_host.py --sim vectors --vec tb/w1a2_r3/vec
```

`--sim` supports `probe` and `vectors` only. It returns labels from a lookup table. `SIM_PROBE_PASS` and `SIM_VECTORS_PASS` check the software path only. The simulated CSV omits hardware timings. Image, folder and camera commands require the actual board.
