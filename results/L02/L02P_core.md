# L02-P: BRAM-programmed logic gate network core

## Why
Phase 5 showed that the L02 network underfits and that width is what helps: padded networks 4x to 8x wider than p4_pad reach 66.15% (w96) and 66.65% (w128) on the test set, against 61.4% (see L02_lgn.md). Built as hardwired logic (rtl/l02/lgn_core.v) such a network needs far more than the 14,600 LUTs of the XC7S25. The hardwired core also uses only about 1,200 of the ~99,000 cycles an image takes over SPI. L02-P spends those idle cycles instead of LUTs. The network is stored as data in block RAM and a small engine evaluates it.

## How (rtl/l02p/lgnp_core.v)
- Feature maps are stored as bit rows. Word (channel, row) holds all pixels of one row, one bit per column: M0 = thermometer bits of the image (32 wide), M1..M4 = pooled outputs of blocks 1..4 (16, 8, 4, 2 wide).
- One tree is evaluated on a whole row per cycle:
  - read row i of its two input channels (both ports of the input memory);
  - keep the last three rows of each channel in registers (zero above and below the image);
  - form 8 leaves, each one of these 6 rows shifted by -1, 0 or +1 column (zero padding at the sides);
  - apply 7 gates to all 32 columns at once;
  - OR-pool two conv rows and the column pairs, and write one output word.
- One tree takes S + 1 cycles (S = input width). The next tree's word is read meanwhile.
- Head: one gate per cycle. Layer 1 reads 2 bits of M4, layer 2 reads 2 bits of the layer-1 outputs (1-bit RAM). Each layer-2 output is added to the count of its class.
- Same ports as lgn_core. top_logic_l02.v uses it with `define L02P`.
- A new network only needs new memory files: `python3 python/l02p_pack.py --json NET.json` writes lgnp_tree.mem, lgnp_head.mem, lgnp_cfg.vh (sizes) and lgnp_enc.v (colour transform and thresholds). No RTL change is needed while the sizes still fit the memories.

## Network deployed (rtl/mem/l02p, from p5_w128)
- Padded 4 blocks with 128/512/2,048/4,096 trees; head 8,192/4,096 gates, G = 1,024 per class.
- YCoCg-R input with learned thermometer thresholds (T = 7).
- **Test accuracy 66.65%** (golden on the 4,000 test images = hardware).
- Packed size: 6,784 trees x 90 bits = 611 kbit, 12,288 head gates x 32 bits = 393 kbit.

## Verification
| Check | Result |
|---|---|
| python/l02p_pack.py --check: bit-level emulation of the core algorithm on the packed words vs golden, every pooled map and the counts | PASS (random padded net, 3 images; p5_w128, 3 images) |
| scripts/run_lgnp_core.py: core, 50 images back to back, label + 4 class counts vs golden | PASS, 65,864 cycles per image |
| same, 2 images with random input gaps and out_ready low 90% of the cycles | PASS |
| same with a random small padded network (other sizes) | PASS |
| mutation: one leaf bit of tree 0 flipped (`--mutate 0:24`) | FAIL as expected (also 71:2 on the small network; bits whose effect the network masks are not detected, checked with the emulator) |
| scripts/run_top_l02.py --l02p: images through SPI, label = golden, cycles = observed | PASS: 164,145 cycles = 98,278 SPI + 3 + 65,864 compute |
| hardwired L02 tests (run_lgn_core.py, run_top_l02.py) after the top-level change | PASS |
| iverilog -Wall -g2001 (core and top with L02P) | clean |
| project conventions (check_conventions rtl) | PASS |

## Resources (estimate, Yosys synth_xilinx, core only)
- 3,183 LUT (22%), 1,529 FF, 0 DSP48E1.
- Block RAM: 15 RAMB36 + 37 RAMB18, about 33.5 of 45 BRAM36.
- Not yet run: Vivado synthesis, place, route and timing at 100 MHz (`-tclargs core_p` and `top_p` in scripts/synth_l02.tcl).

## Fit on the ZERO7 (XC7S25CSGA225-1)
The 2027 rules (lsi-contest.com, shiyou_1.html) require every entry to fit the XC7S25CSGA225-1 of the ZERO7 and to include its synthesis report. They set no other limit. Speed, circuit size and originality are judged. L02-P grows with the network only in block RAM: the LUT and FF count of the engine does not depend on the network size. `python/l02p_pack.py` now prints the RAMB36 count of every memory (best aspect ratio, RAMB18 = 0.5) and refuses a network above `--max-bram` (default 42 of 45, leaving 3 spare):

| Network | Trees + head | RAMB36 (core + top) | Fits |
|---|---|---|---|
| w96 (96/384/1,536/3,072, head 8,192/4,096) | 5,088 + 12,288 | 30.5 | yes |
| **w128 (deployed)** | 6,784 + 12,288 | **35.5** (trees 17.5, head 12, maps 5, top 1) | yes, 9.5 spare |
| w160 (160/640/2,560/5,120) | 8,480 + 12,288 | 45.5 | no |
| w128 with head 16,384/8,192 | 6,784 + 24,576 | 47.5 | no |

So w128 is the largest size we use; phase 6 only trains w96 and w128 longer. Yosys gives 33.5 RAMB36 for the core alone (15 RAMB36 + 37 RAMB18), the same as this count without the top level. The Vivado report (`synth_l02.tcl top_p`) is the number to submit.

## Speed
- At 100 MHz, 0.66 ms of compute per image, 1.64 ms per image through SPI; the hardwired L02 needs 0.99 ms.
- Cycles: load 1,696, trees 51,840, head 12,288.
- Ways to speed it up, not done yet:
  - two trees per cycle, with a second copy of the activation memories (+5 BRAM36);
  - start block 1 while the image still arrives;
  - a row-pair word for blocks 3-4, which leave most of the 32 lanes idle.

## Files
| File | What |
|---|---|
| rtl/l02p/lgnp_core.v | the core |
| rtl/l02p/lgnp_mem.v | dual-port RAM and ROM (block RAM) |
| rtl/mem/l02p/ | deployed network: lgnp.json, lgnp_tree.mem, lgnp_head.mem, lgnp_cfg.vh, lgnp_enc.v |
| python/l02p_pack.py | packing + bit-level emulation check |
| tb/test_lgnp_core.py, scripts/run_lgnp_core.py | core test (`--json`, `--n`, `--mutate T:B`) |
| scripts/run_top_l02.py --l02p | top level through SPI |
| scripts/synth_l02.tcl core_p / top_p | Vivado |
