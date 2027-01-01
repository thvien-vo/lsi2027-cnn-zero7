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

## Load the FPGA, from the PC with the JTAG cable

```
vivado -mode batch -nojournal -nolog -source scripts/program_zero7.tcl \
  -tclargs results/W1A2_R2/reports_zero7_100mhz/top_zero7_w1a2.bit
```

The script must end with `PROGRAM_OK`. The FPGA forgets the bitstream at power-off.

## Test in this order

Stop at the first step that fails.

| Step | Command on the Pi | Expected |
| --- | --- | --- |
| 1. Link, slow clock | `python3 host/zero7_host.py --sclk 1 --result-sclk 1 probe` | `PROBE_PASS`, the LEDs show the label |
| 2. Link, full clock | `python3 host/zero7_host.py probe` | `PROBE_PASS` |
| 3. Bit-exact images | `python3 host/zero7_host.py --csv r2.csv vectors --vec tb/w1a2_r2/vec` | `VECTORS_PASS 71/71` |
| 4. Many runs | `python3 host/zero7_host.py vectors --vec tb/w1a2_r2/vec --repeat 50` | all labels equal |
| 5. Photos | `python3 host/zero7_host.py folder photos/` | accuracy and confusion matrix |
| 6. Camera | `python3 host/zero7_host.py camera` | live labels |

For W1A2-R3 use `--vec tb/w1a2_r3/vec` (58 images). For a 120 MHz bitstream add `--clk 120` before the command.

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

`--sim` in front of a command runs the script without a board.
