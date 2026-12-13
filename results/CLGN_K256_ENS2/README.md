# L02 — CLGN k=256 2-Model Sequential Ensemble (`clgn-k256-ens2`)

`clgn-k256-ens2` upgrades the L02 four-block Convolutional Logic Gate Network (CLGN) for 32×32 RGB four-class classification (`cat`, `dog`, `deer`, `horse`) on the **ZERO7 / AMD Spartan-7 XC7S25 (`xc7s25csga225-1`)**, raising hard validation accuracy from **60.40%** (`k=16` streaming baseline) to **71.00%** (**+10.60 pp**) while keeping **0 DSP48E1** and achieving **full-board 100 MHz timing closure** with SPI, `img_buffer`, LEDs and MMCM.

---

## Key Upgrades over the `k=16` CLGN Baseline

| Area | `k=16` CLGN Baseline | **`clgn-k256-ens2` Upgrade** |
|---|---|---|
| **Input color & thermometer encoder** | Fixed RGB, 3 thresholds `[64, 128, 192]` (`9` bits/px) | Integer **`YCoCg-R` + Learned Thermometer (`T=7`, `21` bits/px)** with separate learned thresholds for Model 0 and Model 1 (`lgnp_enc2`) |
| **Network width (`k`) & head** | `16 / 64 / 256 / 512`, flatten `2,048`, head `8,192 / 4,096 / 2,048` (`512` votes/class) | **`256 / 1,024 / 4,096 / 8,192`**, flatten `32,768`, 3-layer head **`32,768 / 16,384 / 8,192`** (`2,048` votes/class per model; `4,096` summed) |
| **Interconnect wiring** | Random fixed wiring table | **Deterministic 16-bit on-chip hash-wire generator (`lgnp_wire_gen.v`)** — requires **0 BRAM** for routing tables |
| **Training & ensembling** | Single model, CE (`60.40%` val) or KD (`60.00%` val) | **Teacher–Student KD (`ResNet-18 93.50%`)** + **2-Model Sequential Integer Ensemble**: Model 0 (`p7_raw`, ep 36, `69.40%`) + Model 1 (`k256_light` 2-phase hard-ST, ep 71, `68.40%`) → **`71.00%` exact integer validation** |
| **Hardware execution architecture** | Unrolled combinational streaming core (`9,906 LUT`, `15,360 FF`, OOC only) | **BRAM-programmed folded sequential core (`lgnp_core.v`, `PAR=1`)** reusing a single logic engine across both models with **unified 4-BRAM Ping-Pong feature/head RAM** and power-of-2 single-port op-only ROMs |
| **Board / SPI integration** | Core OOC only (SPI/board pending) | **Full-board `top_zero7_l02`** (`spi_slave`, `spi_frame`, `img_buffer`, `clk_rst` MMCM `20 → 100 MHz`, LEDs) verified in Vivado 2022.2 post-route + bitstream |

---

## Frozen Models and Validation Accuracy

[Restore both PyTorch checkpoints](../../models/clgn/README.md) for model evaluation and ROM packing. Simulation uses the included fixtures and ROMs. Both checkpoints use the same fixed 18,000 train / 2,000 validation split (`models/clgn/b0_ep181/split_indices.npz`, `seed=2027`). **The official 4,000-image CIFAR-10 test set remains sealed (not evaluated here).**

| Model | Path | Training Recipe | Hard Validation (2,000 imgs) |
|---|---|---|---:|
| Model 0 (`p7_raw`) | `models/clgn/k256_ens2/model0_p7_raw_ep36/checkpoint.pt` | Raw gate logits, KD from `ResNet-18` (`93.50%`), `YCoCg-R + LearnThr T=7`, `--wire hash --pad`, ep 36 | **69.40%** |
| Model 1 (`k256_light`) | `models/clgn/k256_ens2/model1_k256_light_ep71/checkpoint.pt` | Light parameterization, 2-phase training (65 ep soft KD + 15 ep hard-ST), same split & hash wiring, ep 71 | **68.40%** |
| **2-Model Integer Ensemble** | Packed in `rtl/mem/l02p_ens2/` | Exact hardware integer sum `cnt_total[c] = cnt_m0[c] + cnt_m1[c]` (`4 × 13-bit`, max `4,096`), lowest-index tie-break | **71.00%** *(+10.60 pp vs `k=16`)* |

---

## Full-Board Vivado 2022.2 Post-Route PPA (`top_zero7_l02` on `xc7s25csga225-1`)

All figures below are taken directly from the archived post-route full-board Vivado 2022.2 reports in [`reports_zero7/`](reports_zero7/) (non-OOC, including `clk_rst` MMCM, SPI slave/framing, `img_buffer`, `top_logic_l02`, LEDs, and `spec/zero7_pins.xdc`):

| Resource / Metric | Measured (Post-Route Full Board) | Available (`XC7S25`) | Utilization / Status | Source Report |
|---|---:|---:|---|---|
| **Slice LUTs** | **2,926** *(2,898 logic + 28 SRL)* | 14,600 | **20.04%** *(3.4× fewer than streaming `k=16` OOC, with different latency and BRAM usage)* | [`route_util.rpt`](reports_zero7/route_util.rpt) |
| **Slice Registers (FF)** | **2,372** *(0 latches)* | 29,200 | **8.12%** *(6.5× fewer than streaming `k=16` OOC, with different latency and BRAM usage)* | [`route_util.rpt`](reports_zero7/route_util.rpt) |
| **Slices** | **1,051** | 3,650 | **28.79%** | [`route_util.rpt`](reports_zero7/route_util.rpt) |
| **Block RAM Tiles** | **43.5** *(43 RAMB36E1 + 1 RAMB18E1)* | 45 | **96.67%** | [`route_util.rpt`](reports_zero7/route_util.rpt) |
| **DSP48E1** | **0** | 80 | **0.00%** | [`route_util.rpt`](reports_zero7/route_util.rpt) |
| **MMCME2_ADV / Bonded IOB** | **1 / 9** | 3 / 150 | 20 MHz → 100 MHz | [`route_util.rpt`](reports_zero7/route_util.rpt) |
| **Setup WNS (`clk_sys` 100 MHz)** | **+0.099 ns** | 10.000 ns period | **PASS** | [`ens2_zero7_checks.txt`](reports_zero7/ens2_zero7_checks.txt) |
| **Hold WHS (`clk_sys` 100 MHz)** | **+0.059 ns** | — | **PASS** | [`ens2_zero7_checks.txt`](reports_zero7/ens2_zero7_checks.txt) |
| **Routing Status** | **5,221 / 5,221 nets** | — | **0 routing errors** | [`route_status.rpt`](reports_zero7/route_status.rpt) |
| **Total On-Chip Power *(vectorless)*** | **0.244 W** *(0.180 W dyn + 0.064 W static)* | — | Tj = 25.9 °C *(vectorless, not SAIF)* | [`power_vectorless.rpt`](reports_zero7/power_vectorless.rpt) |
| **Bitstream** | [`top_zero7_k256_ens2.bit`](reports_zero7/top_zero7_k256_ens2.bit) | — | Generated cleanly | [`reports_zero7/`](reports_zero7/) |

### BRAM Budget Breakdown (`43.5 / 45.0` Tiles)
- **Tree Op ROM (`27,136 × 28b`, Model 0 + Model 1, power-of-2 banks `16384 + 8192 + 2048 + 512`):** `23.5` BRAM Tiles (`tree_b0..b3.mem`)
- **Head Op ROM (`114,688 × 4b`, Model 0 + Model 1, power-of-2 banks `65536 + 32768 + 16384`):** `14.0` BRAM Tiles (`head_b0..b2.mem`)
- **Unified Ping-Pong Feature/Head RAM (`u_ping` + `u_pong`, `2 × 2048 × 32b` TDP):** `4.0` BRAM Tiles (replaces all 7 intermediate buffers)
- **Model 1 Encoded Input Buffer (`u_m0_1`, `672 × 32b` TDP):** `1.0` BRAM Tile
- **SPI Image Buffer (`img_buffer`, `1024 × 24b`):** `1.0` BRAM Tile

---

## Verification & Reproducibility Commands

Run all commands from the repository root.

### 1. Bit-exact RTL Simulation (Icarus Verilog — no GPU or dataset needed)
```bash
python scripts/run_clgn_k256_ens2_sim.py --mode all
python scripts/run_clgn_k256_ens2_sim.py --mode all --simulator verilator --negative-tests
python scripts/test_clgn_k256_runner.py
python scripts/check_clgn_k256_mutations.py
```
- **Core testbench (`tb_ens2_core.sv`):** verifies **8/8** validation images against independent NumPy golden (`4 × 13-bit` summed GroupSum counts and labels, **`323,848` cycles/frame = `3.24 ms` @ `100 MHz`** for both `k=256` models sequentially), plus input valid bubbles, output backpressure stall, and mid-frame synchronous reset recovery (`ENS2_CORE_SIM_PASS`).
- **Full-system SPI testbench (`tb_ens2_top_spi.sv`):** verifies **2/2** validation images end-to-end through `top_logic_l02` (`spi_slave` → `spi_frame` → `img_buffer` → `lgnp_core` → 6-byte SPI response `0x5A`, label, `422,129` total cycles incl. SPI transfer / `323,857–323,858` `wait_done` cycles, and RGB LEDs: `ENS2_TOP_SPI_SIM_PASS`).

### 2. Repack ROMs after restoring the external PyTorch checkpoints (optional)
```bash
python python/clgn_k256/pack_ens2.py --mem-dir reports/CLGN_K256_ENS2/repacked
```

### 3. Rebuild Full-Board Vivado 2022.2 Implementation & Bitstream (optional)
```bash
vivado -mode batch -source scripts/build_clgn_k256_ens2_zero7.tcl
```
Writes fresh reports and bitstream to `reports/CLGN_K256_ENS2/` without overwriting the archived reports in `results/CLGN_K256_ENS2/reports_zero7/`.

---

## Scope & Limitations
- Accuracy (`71.00%`) is measured on the fixed 2,000-image validation split; the 4,000-image CIFAR-10 test set is intentionally not evaluated here.
- Power (`244 mW`) is Vivado post-route **vectorless** estimation, not switching-activity SAIF or physical bench measurement.
- On-board Raspberry Pi 5 + ZERO7 physical hardware test is pending.


Validation can be reproduced from the frozen checkpoints and split with CPU-only NumPy/PyTorch inference. Use the original four-class NPZ, or use torchvision to download/read CIFAR-10 training images. The evaluator selects the saved 2,000 validation indices and never evaluates official test images. Counts are summed as integers and ties select the lowest class index. No training is performed.

```text
python python/clgn_k256/eval_ens2.py --data-npz path/to/four_classes.npz
# Alternative input using torchvision
python python/clgn_k256/eval_ens2.py --cifar-root python/out/cifar_raw
```

The evaluator writes predictions.csv and summary.json under reports/CLGN_K256_ENS2/validation, including input hashes, correct counts, and tool versions. The NPZ input contains train_all_x (uint8 NCHW or NHWC) and train_all_y (cat/dog/deer/horse mapped to 0/1/2/3). Dataset files are not included in the source archive.

The simulation runner requires both a successful exit code and the expected PASS marker, saves build and simulation logs, and rejects missing or corrupt expected data with --negative-tests. The core checks output stability during backpressure. The SPI test compares RGB LEDs and serialized cycles with independently observed first-byte/result events. check_clgn_k256_mutations.py requires Verilator on Linux/WSL and verifies these checks on private RTL copies. The default simulator remains Icarus Verilog.

Release verification on 13 December 2026 reproduced 1,420/2,000 validation predictions (71.00%), with 8 core and 2 SPI simulation cases passing. See [verification evidence](release_checks/README.md) for logs, per-image counts, failure tests and the scope of the retained Vivado measurements.
