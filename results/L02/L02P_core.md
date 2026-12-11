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
- **PAR engines** (`--par 2`, the default): two engines work side by side on trees 2j and 2j+1, and the head does 2 gates per cycle. Each engine reads its own copy of the feature-map banks through both ports. Both engines write every copy, engine 0 through port A and engine 1 through port B. The tree and head words are split over one single-port ROM per engine (tree / gate i in ROM i mod PAR), so no dual-port ROM is needed; every memory carries `ram_style` / `rom_style = "block"` so that Vivado maps it to block RAM. This halves the cycles for one more copy of M0..M4 and H1 (+5 RAMB36). The packer falls back to PAR 1 if PAR 2 exceeds `--max-bram`.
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
| scripts/run_lgnp_core.py (PAR 2): core, 50 images back to back, label + 4 class counts vs golden | PASS, 33,800 cycles per image |
| same, 2 images with random input gaps and out_ready low 90% of the cycles | PASS |
| PAR 1 and PAR 2 on a random small padded network (other sizes) | PASS, 2,768 and 2,156 cycles |
| PAR 1 on p5_w128 (first version) | PASS, 50 images, 65,864 cycles |
| mutation: one leaf bit flipped in tree 0 (engine 0, `--mutate 0:24`) and tree 1 (engine 1, `--mutate 1:24`) | FAIL as expected (bits whose effect the network masks are not detected, checked with the emulator) |
| scripts/run_top_l02.py --l02p: images through SPI, label = golden, cycles = observed | PASS: 132,081 cycles = 98,278 SPI + 3 + 33,800 compute |
| hardwired L02 tests (run_lgn_core.py, run_top_l02.py) after the top-level change | PASS |
| iverilog -Wall -g2001 | clean |
| project conventions (check_conventions rtl) | PASS |

## Resources (estimate, Yosys synth_xilinx, core only, p5_w128)
| | PAR 1 | PAR 2 (default) |
|---|---|---|
| LUT | 3,183 (22%) | 4,983 (34%); 4,270 (29%) with the split ROMs |
| FF | 1,529 | 2,220 |
| Block RAM | 15 RAMB36 + 37 RAMB18 = 33.5 | 19 RAMB36 + 39 RAMB18 = 38.5 (one dual-port ROM); 28 RAMB36 + 26 RAMB18 = 41 (ROMs split per engine, now) |
| DSP48E1 | 0 | 0 |

Vivado (synthesis, place, route, timing at 100 MHz: `-tclargs core_p` / `top_p` in scripts/synth_l02.tcl) not run yet. A review reported that the version with one dual-port ROM per network ended at 29,605 LUT in Vivado 2022.2 (the ROMs built from LUTs); the ROMs are now single-port, one per engine, with `rom_style = "block"`. The Vivado report decides.

## Vivado 2022.2 (XC7S25CSGA225-1, 100 MHz, scripts/synth_l02.tcl top_p)
| Version | Result | LUT | FF | Block RAM (of 45) | DSP | WNS |
|---|---|---|---|---|---|---|
| **PAR 1, p5_w128, whole top level (SPI, image buffer, core)** | **placed and routed** | **1,836 (12.6%)** | **1,592** | **44.5** (43 RAMB36 + 3 RAMB18) | **0** | **+0.577 ns** |
| PAR 2, ROMs split per engine | synthesis: does not fit | 3,760 | 2,246 | 46 (44 + 4 RAMB18) | 0 | - |

Core alone in the routed design: 1,663 LUT, 1,311 FF, 42 RAMB36 + 3 RAMB18; the head ROM takes 16 RAMB36 (12,288 x 32 as 16K x 2 blocks).
Vivado does not cascade block RAMs in depth by default: it picks one configuration deep enough for the whole memory and puts blocks side by side for the width.
`python/l02p_pack.py` now counts block RAM that way (44.5 for PAR 1, 47 for PAR 2), limits a network to 45, and falls back to PAR 1, so the deployed packing is PAR 1 again.
The earlier counts (35.5 / 40.5 / 43) assumed the best aspect ratio and were 8 to 9 RAMB36 too low.
The way to free block RAM is the hash wiring (`--wire hash`): 28 bits per tree and 4 bits per head gate instead of 90 and 32.

Before training a padded network, `python/l02_lgn.py train` now prints the block RAM L02-P would need (same count, `l02p_pack.fit`) and stops if it does not fit with one engine (`--no-fit-check` to train anyway). Examples:

| Network | PAR 1 | PAR 2 |
|---|---|---|
| p5_w128 / w96 (stored wiring) | 44.5 | 47 |
| p7_w128_hash | 15 | 20 |
| p7_w128_h3 (hash, 3-layer head) | 22 | 28 |
| p7_w256_h3 (hash, 3-layer head, 68.53%) | 32.5 | 42 |
| k = 256 with stored wiring, head 16,384/8,192 | 89.5 (refused) | 98 |

Hash wiring and 3-layer heads still have to be added to the L02-P RTL.

## Fit on the ZERO7 (XC7S25CSGA225-1)
The 2027 rules (lsi-contest.com, shiyou_1.html) require every entry to fit the XC7S25CSGA225-1 of the ZERO7 and to include its synthesis report. They set no other limit. Speed, circuit size and originality are judged. L02-P grows with the network only in block RAM: the LUT and FF count of the engine does not depend on the network size. `python/l02p_pack.py` prints the RAMB36 count of every memory (Vivado's mapping, RAMB18 = 0.5) and refuses a network above `--max-bram` (default 45); it falls back to PAR 1 when PAR 2 does not fit:

| Network | Trees + head | RAMB36 (core + top, Vivado-style count) | Fits |
|---|---|---|---|
| **w128 (deployed), PAR 1** | 6,784 + 12,288 | **44.5** (trees 22.5, head 16, maps 5, top 1); Vivado: 44.5 | yes, routed |
| w128, PAR 2 | 6,784 + 12,288 | 47; Vivado: 46 | no |
| w96, PAR 1 | 5,088 + 12,288 | 44.5 (the same block shapes) | yes |

With the stored wiring, w128 with PAR 1 is the largest network that fits. Yosys (33.5 / 41 RAMB36) packs more tightly than Vivado and is not a fit check. The Vivado report (`synth_l02.tcl top_p`) is the number to submit.

## Speed (100 MHz)
| | Core cycles | Image through SPI | Time per image |
|---|---|---|---|
| hardwired L02 (rtl/l02, 3-block network) | ~1,000 | 99,253 | 0.99 ms |
| **L02-P PAR 1 (deployed, routed)** | **65,864** | **164,145** | **1.64 ms** |
| L02-P PAR 2 (does not fit with stored wiring) | 33,800 | 132,081 | 1.32 ms |

PAR 2 cycles: load 1,696, trees 25,920, head 6,144. The SPI transfer of the image (98,278 cycles) is now the larger part.
Ways to go further, not done yet:
- start block 1 while the image still arrives;
- a row-pair word for blocks 3-4, which leave most of the 32 lanes idle.

## Files
| File | What |
|---|---|
| rtl/l02p/lgnp_core.v | the core |
| rtl/l02p/lgnp_mem.v | true dual-port RAM, feature-map bank (one copy per engine), dual-port ROM |
| rtl/mem/l02p/ | deployed network: lgnp.json, lgnp_tree.mem, lgnp_head.mem, lgnp_cfg.vh, lgnp_enc.v |
| python/l02p_pack.py | packing + bit-level emulation check |
| tb/test_lgnp_core.py, scripts/run_lgnp_core.py | core test (`--json`, `--n`, `--par`, `--mutate T:B`) |
| scripts/run_top_l02.py --l02p | top level through SPI |
| scripts/synth_l02.tcl core_p / top_p | Vivado |
