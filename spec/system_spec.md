# System specification (baseline v1)

Every task follows this file. Changes to the specification require the owner's approval and must be recorded in the "Change history" section.

## 1. Image data
- Image 32x32, 3 RGB channels, each channel uint8 (0-255).
- Byte order on the wire: rows from top to bottom, within a row from left to right, each pixel is 3 bytes R, G, B. Total 3,072 bytes. Byte k: row = k / 96, column = (k % 96) / 3, channel = k % 3.
- Labels: 0 = cat, 1 = dog, 2 = deer, 3 = horse.

## 2. Baseline network (may be replaced in M8)
| Layer | Operation | Output size |
|---|---|---|
| conv1 | 3x3, 3→8 channels, stride 1, no padding, ReLU | 30x30x8 |
| pool1 | max 2x2, stride 2 | 15x15x8 |
| conv2 | 3x3, 8→16, ReLU | 13x13x16 |
| pool2 | max 2x2, stride 2 (last row/column dropped) | 6x6x16 |
| conv3 | 3x3, 16→32, ReLU | 4x4x32 |
| pool3 | max 2x2, stride 2 | 2x2x32 |
| fc | 128 → 4 | 4 logits |
| argmax | | label 0-3 |
Number of weights: 216 + 1,152 + 4,608 + 512 = 6,488 (biases not included). If M1 does not reach the accuracy target, the channel counts may be doubled (16/32/64) as long as the total number of weights is ≤ 60,000.

## 3. Number format (quantization)
- Input: uint8 x, input scale 1/255, zero-point 0. Normalization (mean subtraction) is folded into the conv1 bias.
- Weights: symmetric int8 per output channel (zero-point 0), range [-127, 127].
- Bias: int32 at scale (s_in × s_w).
- Accumulation: signed int32. Exception for the hardware: the accumulation has int32 semantics, but the RTL may truncate the accumulator to 25-bit signed because every layer has acc_bound < 2^24 (currently max 2,998,729 < 2^22; acc_bound = max over output channels of sum|w| * 255 + |b|, recorded in `rtl/mem/quant_params.json`). `python/export.py` stops with an error if any layer has acc_bound >= 2^24.
- Output of each layer after ReLU: uint8. Scale change (requantization): y = clamp( (acc × M) >> n , 0, 255 ) where M is an unsigned 16-bit integer and n is a right shift of 0-31, rounding by adding 2^(n−1) before the shift (round-half-up). M and n are computed per output channel and exported to files.
- fc layer: no ReLU, the output is an int32 logit; argmax picks the smallest index on ties. The fc weights use ONE per-tensor scale shared by all 4 outputs (conv layers stay per output channel), so the int32 logits of the 4 classes are in the same unit and can be compared directly.
- The NumPy golden model (`python/golden.py`) implements exactly these operations with integers; it is the bit-exact reference for the RTL.

## 4. Internal RTL interface (data streaming)
- Streaming bus: `valid`, `ready`, `data`; a transfer happens when `valid && ready` on the rising edge of `clk_sys`.
- Valid stability (v6): once `valid` is high it stays high, with `data` unchanged, until the transfer (`valid && ready`). `ready` may change at any time and may depend on `valid`.
- Pixels enter the conv block one pixel (all C_IN channels, 8 bits each) per transfer, in row order.

## 5. Clock and reset
- `clk_20m` (pin B13) → MMCM → `clk_sys`. Initial target 100 MHz; lower it if timing is not met.
- `rst` is synchronous in the `clk_sys` domain, held for at least 16 cycles after the MMCM locks (`locked`).

## 6. Raspberry Pi ↔ FPGA protocol (SPI)
- The Pi is the master, the FPGA is the slave. SPI mode 0 (CPOL = 0, CPHA = 0), MSB first, 8 bits per byte.
- Pins: SCLK = GPIO11 (A8), MOSI = GPIO10 (A6), MISO = GPIO9 (A7), CE0 = GPIO8 (D9, active low). The completion signal `done` = GPIO25 (C9), FPGA → Pi, active high.
- The FPGA samples SCLK/MOSI/CS with `clk_sys` through 2-stage synchronizers (oversampling); maximum SCLK rate = clk_sys / 4.
- Transaction 1 (send image): CE0 falls → 3,072 image bytes → CE0 rises. The FPGA starts inference once all bytes have been received; `done` = 0 while computing.
- Transaction 2 (read result, after `done` = 1): CE0 falls → the Pi sends 6 bytes of 0x00 and receives [0x5A, label, cycles[31:24], cycles[23:16], cycles[15:8], cycles[7:0]] → CE0 rises → `done` returns to 0.
- `cycles` = number of `clk_sys` cycles from the first image byte until the label is available.
  - Definition (v7): the count starts in the cycle in which image byte 0 of an accepted frame is written to the image buffer (byte 0 fully received) and stops in the cycle in which `fc_argmax` presents the label (`out_valid` = 1); `cycles` = stop - start. Each image frame restarts the count at its byte 0, so a dropped frame does not add to the next one. Byte 0 itself and the time between CE0 falling and the first SCLK edge are not counted; gaps between bytes inserted by the Pi are counted.
- If CE0 rises before 3,072 bytes have been received: the frame is dropped and the FPGA waits for a new frame.
- Frame rules (v5):
  - An image frame is accepted only if it holds exactly 3,072 complete bytes when CE0 rises. A frame with more bytes (CE0 still low after byte 3,072), or with extra SCLK pulses that do not complete a byte, is dropped as a whole, like a short frame.
  - The role of a frame is fixed when CE0 falls: while waiting for an image every frame is an image frame; while computing (`done` = 0 after an accepted image) every frame is ignored; while `done` = 1 every frame is a result frame and MOSI is ignored (a new image is accepted only after the result has been read).
  - A result frame that ends (CE0 rises) after fewer than 6 complete bytes leaves `done` = 1; the next result frame starts again from 0x5A. A result frame of 6 bytes or more ends the read and `done` returns to 0; bytes after the sixth read as 0x00.
  - MISO is 0 outside result frames (CE0 high, image frames, ignored frames). After CE0 rises, MISO returns to 0 within 3 `clk_sys` cycles (CE0 is seen through the 2-FF synchronizer). The FPGA is the only device on SPI0; the Pi ignores MISO while CE0 is high.
- Timing note (v5): the FPGA changes MISO 2 to 3 `clk_sys` cycles after the SCLK rising edge on which the Pi samples the previous bit, so at SCLK = clk_sys/4 the next bit is stable only about 10 ns (one `clk_sys` cycle at 100 MHz) before the next sampling edge, before board and IO delays. Recommendation: send image frames at up to clk_sys/4, read result frames at SCLK <= clk_sys/8.

## 7. Board display
- LEDs by label: cat = D8 red (GPIO19/B11), dog = D9 green (GPIO13/B10), deer = D3 blue (GPIO6/A10), horse = all three. These pins are driven by the FPGA only when the Pi does NOT configure them as outputs.
- LED behaviour (v7): all LEDs are off after reset; each new result sets the LEDs to its label and they keep it until the next result (also while the next image is received and computed).

## Change history
- v1 (28/11/2026): first version.
- v2 (29/11/2026): baseline network changed to width_mult = 2 (channels 16/32/64, fc 256 -> 4, 24,496 weights, within the 60,000 limit of section 2) for accuracy: float test accuracy 81.40% vs 76.15% for width_mult = 1. The layer table in section 2 describes width_mult = 1; for the baseline, multiply every channel count by 2.
- v3 (29/11/2026): fc layer weights use a single per-tensor scale shared by the 4 outputs (conv layers remain per output channel). Reason: with per-channel fc scales (spread max/min = 1.317 in the v2 QAT checkpoint) the int32 logits were in different units, so argmax over them would not match the fake-quant network.
- v4 (02/12/2026): section 3, accumulator exception: the accumulation keeps int32 semantics, but the hardware may truncate the accumulator to 25-bit signed (the operand width of the requantization DSP48E1) because acc_bound < 2^24 for every layer (max 2,998,729 < 2^22). `python/export.py` checks this bound and stops if it is violated; the testbenches assert that every accumulator fits in 25 bits.
- v5 (06/12/2026): section 6, frame rules: an image frame needs exactly 3,072 complete bytes (longer frames are dropped); the role of a frame is fixed when CE0 falls (image / ignored while computing / result while `done` = 1); a result frame shorter than 6 bytes keeps `done` = 1 and the next read starts again from 0x5A; MISO = 0 outside result frames (within 3 `clk_sys` cycles after CE0 rises; the FPGA is the only device on SPI0); result frames recommended at SCLK <= clk_sys/8 (MISO margin about 10 ns at clk_sys/4).
- v6 (06/12/2026): section 4, valid stability: once `valid` is high it stays high with `data` unchanged until the transfer. `fc_argmax` relies on it (it holds the pixel while computing and accepts it without re-checking), and the M04 testbenches check it at every junction.
- v7 (06/12/2026): section 6, `cycles` counts from the write of image byte 0 to the buffer until `fc_argmax` presents the label; section 7, LEDs off after reset, then hold the label of the latest result.
