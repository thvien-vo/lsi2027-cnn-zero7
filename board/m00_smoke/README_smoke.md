# ZERO7 smoke test

## Purpose
Check the whole bring-up path before running the CNN: bitstream download over JTAG, the 20 MHz
board clock, one signal from the Raspberry Pi 5 to the FPGA, the on-board LEDs and an ILA.

## Files
| File | Content |
|---|---|
| `smoke_top.v` | Top module |
| `smoke.xdc` | Pins, clock and configuration constraints |
| `pi_toggle27.py` | Runs on the Pi, toggles GPIO27 every second |

The design also needs `rtl/sync2ff.v` and an ILA IP named `ila_0`.

## Pins
All pins are LVCMOS33, checked against the ZERO7 FPGA connection table (261109_001).

| Port | FPGA pin | Board net | Direction (FPGA) |
|---|---|---|---|
| `clk` | B13 | CLK20M (X1) | in |
| `rp_gpio27` | A4 | RP_GPIO27 (J6) | in |
| `led1` | R3 | GPIO_LED1 (D5) | out |
| `led2` | R2 | GPIO_LED2 (D6) | out |

D6 is active-low: it is on when GPIO27 = 0 (measured on the board).

## ILA
Create `ila_0` in the IP Catalog with 4 probes, each 1 bit wide, clocked by `clk`.

| Probe | Signal |
|---|---|
| `probe0` | `rp_gpio27`, raw |
| `probe1` | `rp_gpio27` after the 2-FF synchronizer |
| `probe2` | `led1` |
| `probe3` | `led2` |

## Steps
1. Build the bitstream for `xc7s25csga225-1` and download it over JTAG (JTAG clock 3 MHz).
2. On the Pi: `python3 pi_toggle27.py`. Run it only with a bitstream that keeps A4 as an input.
3. In the hardware manager, trigger the ILA on a rising edge of `probe0`.

## Expected results
- `led1` (D5) blinks at 1 Hz (0.5 s on, 0.5 s off), with or without the Pi script.
- `led2` (D6) changes every second while the script runs: D6 is on when GPIO27 = 0 and off when
  GPIO27 = 1.
- In the ILA, `probe1` and `probe3` follow `probe0` about 2 clock cycles (100 ns) later.
- After Ctrl+C the script writes 0 and then releases the pin, so the Pi no longer drives it; D6
  was observed off in that state.

D6 is active-low (measured with GPIO27 held by pinctrl; the ILA shows no inversion inside the
FPGA). The polarity of D5 has not been measured.
