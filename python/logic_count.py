"""L01 - Gate counter for convolutional logic gate networks (LogicTreeNet) and the
"folded" implementation.

Two counting modes:
  * flat: one kernel copy per image position, using the counting rule of the paper
    (Petersen et al., NeurIPS 2024, arXiv 2411.04732, appendix A.3): convolution at
    the resolution before pooling x (2^d - 1) gates + 3 gates per OR-pool output
    + the output head.
  * folded: each kernel is instantiated only P_b times and the image is scanned
    with line buffers.

Resource estimate for XC7S25 for the folded design with three output options:
  (a) flat logic head built from LUTs + popcount (GroupSum)
  (b) serialized logic head: tree programs stored in BRAM, T trees per cycle
  (c) drop the 3 logic layers, replace them with one int8 FC layer on DSP48E1
      (G multiplies per cycle per class)

Every estimation coefficient lives in ASSUME and is printed with the results.

Usage: python python/logic_count.py                (full tables + CSV)
       python python/logic_count.py --arch cifar_s (architecture table of one config)
"""

import argparse
import csv
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Estimation assumptions (replaced by Vivado measurements through --measured)
# ---------------------------------------------------------------------------
ASSUME = {
    # LUT6 per depth-3 tree (7 gates, 8 leaves): left subtree with 4 leaves -> 1 LUT,
    # right subtree with 4 leaves + left output -> 5 inputs -> 1 LUT. => 2 LUT/tree.
    "lut_per_tree": 2.0,
    # LUTs per popcount input bit (adder tree). Earlier assumption: 1.0
    "pc_lut_per_bit": 1.0,
    # popcount pipeline FFs per input bit
    "pc_ff_per_bit": 0.5,
    # folded OR-pool 2x2: per (channel x copy) 1 LUT (3-input OR) + 1 FF
    "pool_lut_per_lane": 1.0,
    # delay memories (line buffer, pool row buffer): depth < threshold -> FF, else SRL32
    "srl_min_depth": 4,
    # uint8 >= constant comparison: 8-variable function -> 2 LUT6
    "lut_per_threshold": 2.0,
    # control per conv block (row/column counters, valid, padding via FF reset pins)
    "ctrl_lut_per_block": 40,
    "ctrl_ff_per_block": 40,
    # system shell (SPI slave, cycle counter, top control, LEDs): estimated from the
    # M04 baseline (no report yet) -> assumption
    "sys_lut": 300,
    "sys_ff": 350,
    # 4-class argmax: 3 comparators ~ width / 2 LUTs each + mux
    "argmax_lut_per_bit": 1.0,
}

# Published gate counts (Tables 1 and 3 of the paper, numbers AFTER training/synthesis)
# and the only published train-time gate count (appendix A.3).
PUBLISHED = {
    "cifar_s": 0.40e6, "cifar_m": 3.08e6, "cifar_b": 16.0e6,
    "cifar_l": 28.9e6, "cifar_g": 61.0e6,
    "mnist_s": 147e3, "mnist_m": 566e3, "mnist_l_k256": 1.27e6,
}
PUBLISHED_TRAIN = {"mnist_l_k256": 3216128}


# ---------------------------------------------------------------------------
# Architecture configurations
# ---------------------------------------------------------------------------
def cifar_cfg(name, k, ox, in_bits, n_classes=10, mult=(1, 4, 16, 32), src=""):
    """LogicTreeNet CIFAR (appendix A.1.1): 4 conv blocks 3x3 pad 1, d=3, OR-pool 2x2.

    Head: 3 logic layers 128k->1280k->640k->320k (x ox), equivalent to 320k*ox
    depth-3 trees (appendix A.1.1: "implement the last 3 layers in a fused fashion").
    """
    return {
        "name": name, "H": 32, "W": 32, "raw_ch": 3, "in_bits": in_bits,
        "depth": 3,
        "blocks": [{"K": m * k, "rf": 3, "pad": 1} for m in mult],
        "head_trees": 320 * k * ox, "n_classes": n_classes, "src": src,
    }


def cifar4_cfg(name, k, n_per_class, mult=(1, 4, 16, 32)):
    """Variant for the 4-class task: keep the LogicTreeNet body, n_per_class trees per class."""
    c = cifar_cfg(name, k, 1, 2, n_classes=4, mult=mult, src="L01 variant")
    c["head_trees"] = 4 * n_per_class
    return c


def mnist_cfg(name, k, ox):
    """LogicTreeNet MNIST (appendix A.1.2): 5x5 conv without padding, then 2 blocks 3x3 pad 1."""
    return {
        "name": name, "H": 28, "W": 28, "raw_ch": 1, "in_bits": 1, "depth": 3,
        "blocks": [{"K": k, "rf": 5, "pad": 0},
                   {"K": 3 * k, "rf": 3, "pad": 1},
                   {"K": 9 * k, "rf": 3, "pad": 1}],
        "head_trees": 320 * k * ox, "n_classes": 10,
        "src": "arXiv 2411.04732 A.1.2, Table 6",
    }


SRC_C = "arXiv 2411.04732 A.1.1, sec. 3.4-3.5, Table 6"
CONFIGS = {
    "cifar_s": cifar_cfg("cifar_s", 32, 1, 2, src=SRC_C),
    "cifar_m": cifar_cfg("cifar_m", 256, 1, 2, src=SRC_C),
    "cifar_b": cifar_cfg("cifar_b", 512, 2, 5, src=SRC_C),
    "cifar_l": cifar_cfg("cifar_l", 1024, 2, 5, src=SRC_C),
    "cifar_g": cifar_cfg("cifar_g", 2560, 1, 5, src=SRC_C),
    "mnist_s": mnist_cfg("mnist_s", 16, 2),
    "mnist_m": mnist_cfg("mnist_m", 64, 2),
    # Table 6 lists k = 1024 for MNIST-L, but n = 8K per class and 320k = 81 920 -> k = 256;
    # the train-time gate count 3 216 128 (A.3) also only matches k = 256.
    "mnist_l_k256": mnist_cfg("mnist_l_k256", 256, 1),
    "mnist_l_k1024": mnist_cfg("mnist_l_k1024", 1024, 1),
    # 4-class variants (step 4)
    "v4_xs": cifar4_cfg("v4_xs", 16, 512),
    "v4_s_thin": cifar4_cfg("v4_s_thin", 32, 512, mult=(1, 4, 8, 16)),
    "v4_s": cifar4_cfg("v4_s", 32, 1024),
    "v4_m": cifar4_cfg("v4_m", 64, 1024),
}


# ---------------------------------------------------------------------------
# Per-layer sizes
# ---------------------------------------------------------------------------
def layer_shapes(cfg):
    """Return the list of blocks: C_in, H_in, W_in, H_out (before pool), H_pool..."""
    rows = []
    # 2 bit -> 3 thresholds (thermometer code, sec. 3.5); 1 bit -> 1 threshold.
    # 5 bit (B/L/G) go through fixed edge/curvature filters: the paper does not give the
    # channel count -> approximated by raw_ch x 31 thresholds (affects conv1 only,
    # noted in the report).
    n_thr = {1: 1, 2: 3}.get(cfg["in_bits"], 2 ** cfg["in_bits"] - 1)
    c_in = cfg["raw_ch"] * n_thr
    h, w = cfg["H"], cfg["W"]
    for i, b in enumerate(cfg["blocks"]):
        ho = h + 2 * b["pad"] - b["rf"] + 1
        wo = w + 2 * b["pad"] - b["rf"] + 1
        rows.append({
            "idx": i + 1, "C_in": c_in, "H_in": h, "W_in": w, "K": b["K"],
            "rf": b["rf"], "pad": b["pad"], "H_out": ho, "W_out": wo,
            "H_pool": ho // 2, "W_pool": wo // 2,
        })
        c_in, h, w = b["K"], ho // 2, wo // 2
    feat = c_in * h * w
    return rows, feat


def gates_per_tree(cfg):
    return 2 ** cfg["depth"] - 1


# ---------------------------------------------------------------------------
# Flat count
# ---------------------------------------------------------------------------
def flat_count(cfg):
    g = gates_per_tree(cfg)
    rows, feat = layer_shapes(cfg)
    out = []
    for r in rows:
        conv = r["K"] * r["H_out"] * r["W_out"] * g
        pool = r["K"] * r["H_pool"] * r["W_pool"] * 3
        out.append((f"conv{r['idx']}", conv))
        out.append((f"orpool{r['idx']}", pool))
    out.append(("head", cfg["head_trees"] * g))
    total = sum(v for _, v in out)
    groupsum = 7 * cfg["head_trees"]  # A.3: "tree adder ... 7 gates per output"
    return out, total, groupsum, feat


# ---------------------------------------------------------------------------
# Hardware helpers
# ---------------------------------------------------------------------------
RAMB36_SHAPES = [(32768, 1), (16384, 2), (8192, 4), (4096, 9), (2048, 18),
                 (1024, 36), (512, 72)]


def bram36(depth, width):
    """Minimum number of RAMB36 for a depth x width memory (one read port)."""
    if depth <= 0 or width <= 0:
        return 0
    return min(math.ceil(depth / d) * math.ceil(width / w) for d, w in RAMB36_SHAPES)


def delay_store(lanes, depth):
    """Delay memory of lanes x depth bits: FFs if shallow, SRL32 (LUT as memory) if deep."""
    if depth <= 0:
        return 0, 0
    if depth < ASSUME["srl_min_depth"]:
        return 0, lanes * depth
    return lanes * math.ceil(depth / 32), 0


def clog2(x):
    return max(1, math.ceil(math.log2(x)))


# ---------------------------------------------------------------------------
# Folded design: conv part
# ---------------------------------------------------------------------------
def folded_conv(cfg, P):
    """P = number of parallel positions in block 1; block b uses P_b = max(1, P / 4^(b-1))
    to balance throughput (each later block has 4 times fewer positions)."""
    g = gates_per_tree(cfg)
    rows, feat = layer_shapes(cfg)
    res = []
    for r in rows:
        pb = max(1, P // (4 ** (r["idx"] - 1)))
        positions = r["H_out"] * r["W_out"]
        cycles = math.ceil(positions / pb)
        lut_tree = r["K"] * pb * ASSUME["lut_per_tree"]
        lut_pool = r["K"] * pb * ASSUME["pool_lut_per_lane"]
        # line buffer: (rf-1) rows x W_in x C_in bits
        lb_bits = (r["rf"] - 1) * r["W_in"] * r["C_in"]
        lb_lut, lb_ff = delay_store(r["C_in"] * pb,
                                    math.ceil((r["rf"] - 1) * r["W_in"] / pb))
        # window: rf rows x (pb + rf - 1) columns x C_in (padding: synchronous FF reset)
        win_ff = r["rf"] * (pb + r["rf"] - 1) * r["C_in"]
        # OR-pool: horizontal FF + row buffer of W_pool bits per channel
        pr_lut, pr_ff = delay_store(r["K"] * pb, math.ceil(r["W_pool"] / pb))
        tree_ff = r["K"] * pb          # tree output registers
        pool_ff = r["K"] * pb          # horizontal OR FFs
        lut = lut_tree + lut_pool + lb_lut + pr_lut + ASSUME["ctrl_lut_per_block"]
        ff = (lb_ff + win_ff + pr_ff + tree_ff + pool_ff +
              ASSUME["ctrl_ff_per_block"])
        res.append({
            "layer": f"conv{r['idx']}", "C_in": r["C_in"], "K": r["K"],
            "H_in": r["H_in"], "W_in": r["W_in"], "positions": positions,
            "gates_kernel": g, "flat_gates": r["K"] * positions * g,
            "P_b": pb, "folded_gates": r["K"] * g * pb, "cycles": cycles,
            "linebuf_bits": lb_bits, "lut_logic": lut_tree + lut_pool,
            "lut_mem": lb_lut + pr_lut, "lut_ctrl": ASSUME["ctrl_lut_per_block"],
            "lut": lut, "ff": ff, "bram36": 0, "dsp": 0,
        })
    # input thresholding (2 bit -> 3 thresholds per color channel)
    n_thr = cfg["raw_ch"] * 3 if cfg["in_bits"] == 2 else cfg["raw_ch"] * cfg["in_bits"]
    thr_lut = n_thr * P * ASSUME["lut_per_threshold"]
    # image buffer: stores 9 bits/pixel after thresholding, reads P pixels per cycle
    c0 = rows[0]["C_in"]
    img_bram = bram36(math.ceil(cfg["H"] * cfg["W"] / P), c0 * P)
    res.insert(0, {
        "layer": "input", "C_in": cfg["raw_ch"], "K": c0, "H_in": cfg["H"],
        "W_in": cfg["W"], "positions": cfg["H"] * cfg["W"], "gates_kernel": 0,
        "flat_gates": 0, "P_b": P, "folded_gates": 0, "cycles": 0,
        "linebuf_bits": cfg["H"] * cfg["W"] * c0, "lut_logic": thr_lut,
        "lut_mem": 0, "lut_ctrl": 0, "lut": thr_lut, "ff": c0 * P,
        "bram36": img_bram, "dsp": 0,
    })
    return res, feat


# ---------------------------------------------------------------------------
# Folded design: output head
# ---------------------------------------------------------------------------
def head_a(cfg, feat):
    """(a) flat logic head + popcount per class."""
    nt, nc = cfg["head_trees"], cfg["n_classes"]
    npc = nt // nc
    acc_bits = clog2(npc + 1)
    lut_trees = nt * ASSUME["lut_per_tree"]
    lut_pc = nt * ASSUME["pc_lut_per_bit"]
    lut_arg = (nc - 1) * acc_bits * ASSUME["argmax_lut_per_bit"]
    ff = feat + nt + nt * ASSUME["pc_ff_per_bit"] + nc * acc_bits
    pc_stages = clog2(npc)
    return {
        "layer": "head_a", "gates": nt * gates_per_tree(cfg),
        "lut_logic": lut_trees, "lut_pc": lut_pc, "lut": lut_trees + lut_pc + lut_arg,
        "ff": ff, "bram36": 0, "dsp": 0,
        "cycles": 2 + math.ceil(pc_stages / 2) + 2,
        "note": f"{nt} trees + popcount {nc} x {npc} bits",
    }


def head_b(cfg, feat, T=1, lfsr=False):
    """(b) serialized: T programmable trees per cycle (7 LUT6/tree: 4 gate-code bits +
    2 inputs = 6 inputs). Program word: 8 leaf indices + 7x4 gate-code bits.
    lfsr=True: leaf indices regenerated by a fixed LFSR (L02 must train with the same LFSR)."""
    nt, nc = cfg["head_trees"], cfg["n_classes"]
    idx_bits = clog2(feat)
    word = (0 if lfsr else 8 * idx_bits) + 7 * 4
    prog_bram = bram36(math.ceil(nt / T), word * T)
    # feature memory: 8T read ports of 1 bit; each RAMB18 (16K x 1) provides 2 ports
    feat_bram18 = 4 * T * math.ceil(feat / 16384)
    feat_bram = feat_bram18 / 2
    acc_bits = clog2(nt // nc + 1)
    lut = T * 7 + nc * acc_bits * T + (nc - 1) * acc_bits + 60
    if lfsr:
        lut += 8 * T * 2
    ff = 8 * T + T + nc * acc_bits + clog2(nt) + 40 + (8 * T * idx_bits if lfsr else 0)
    return {
        "layer": f"head_b{'_lfsr' if lfsr else ''}_T{T}",
        "gates": nt * gates_per_tree(cfg), "lut_logic": T * 7, "lut_pc": nc * acc_bits * T,
        "lut": lut, "ff": ff, "bram36": prog_bram + feat_bram, "dsp": 0,
        "cycles": math.ceil(nt / T) + 4,
        "note": f"program {nt} x {word * T} bits -> {prog_bram} RAMB36; "
                f"features {feat_bram18} RAMB18",
    }


def head_c(cfg, feat, G=1, n_classes=4):
    """(c) drop the 3 logic layers; int8 FC F->n_classes on DSP48E1.
    The input is a {0,1} bit after the last OR-pool -> each DSP does P += w * x (B = x).
    G per class: G cascaded DSPs (PCIN) add G products per cycle, the last DSP
    accumulates; one extra accumulator DSP per class when G > 1."""
    nc = n_classes
    w_bits = feat * nc * 8
    bram = bram36(math.ceil(feat / G), nc * G * 8)
    dsp = nc * G + (nc if G > 1 else 0)
    acc_bits = 8 + clog2(feat) + 1
    # F feature bits: LUTRAM, G bits read per cycle
    lut_feat = G * math.ceil(math.ceil(feat / G) / 64)
    lut = lut_feat + (nc - 1) * 32 * ASSUME["argmax_lut_per_bit"] + 40
    ff = G + nc * 32 + clog2(feat) + 40
    return {
        "layer": f"head_c_G{G}", "gates": 0, "lut_logic": 0, "lut_pc": 0,
        "lut": lut, "ff": ff, "bram36": bram, "dsp": dsp,
        "cycles": math.ceil(feat / G) + 4 + 3,
        "note": f"weights {feat} x {nc} int8 = {w_bits} bits -> {bram} RAMB36; "
                f"accumulator {acc_bits} bits (int32)",
    }


def system_overhead():
    return {"lut": ASSUME["sys_lut"], "ff": ASSUME["sys_ff"], "bram36": 0, "dsp": 0}


def folded_total(cfg, P, head):
    conv, feat = folded_conv(cfg, P)
    sysr = system_overhead()
    lut_conv = sum(r["lut"] for r in conv)
    lut_conv_logic = sum(r["lut_logic"] for r in conv if r["layer"] != "input")
    ff = sum(r["ff"] for r in conv) + head["ff"] + sysr["ff"]
    bram = sum(r["bram36"] for r in conv) + head["bram36"]
    # latency: sequential (upper bound) and pipelined (block 1 + flush of each block)
    seq = sum(r["cycles"] for r in conv) + head["cycles"]
    pipe = conv[1]["cycles"] + sum(
        math.ceil(r["W_in"] * (2 if r["layer"] != "conv1" else 1) / r["P_b"]) + 4
        for r in conv[1:]) + head["cycles"]
    return {
        "lut_conv_logic": lut_conv_logic,
        "lut_logic_plus_head": lut_conv_logic + head["lut"],
        "lut_total": lut_conv + head["lut"] + sysr["lut"],
        "ff": ff, "bram36": bram, "dsp": head["dsp"],
        "cycles_seq": seq, "cycles_pipe": pipe, "feat": feat,
    }


# ---------------------------------------------------------------------------
# Table output
# ---------------------------------------------------------------------------
CHIP = {"lut": 14600, "ff": 29200, "bram36": 45, "dsp": 80}


def fits(t):
    """'yes' if every resource is <= XC7S25, otherwise list the resources that overflow."""
    over = [k for k, key in (("LUT", "lut_total"), ("FF", "ff"),
                             ("BRAM", "bram36"), ("DSP", "dsp"))
            if t[key] > CHIP[key.replace("_total", "")]]
    return "yes" if not over else "NO (" + ",".join(over) + ")"


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def fmt(x):
    if isinstance(x, float):
        return f"{x:,.0f}" if x >= 100 else f"{x:.1f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def arch_table(cfg):
    rows, feat = layer_shapes(cfg)
    g = gates_per_tree(cfg)
    out = [["input", f"{cfg['H']}x{cfg['W']}x{cfg['raw_ch']}", "threshold",
            f"{rows[0]['C_in']} bit/pixel", "-", "-"]]
    for r in rows:
        out.append([f"conv{r['idx']}", f"{r['H_in']}x{r['W_in']}x{r['C_in']}",
                    f"{r['rf']}x{r['rf']} pad {r['pad']}, tree d={cfg['depth']} "
                    f"({g} gates, 8 leaves, 2 channels)", f"{r['K']} kernels",
                    f"{r['H_out']}x{r['W_out']}x{r['K']}", ""])
        out.append([f"orpool{r['idx']}", f"{r['H_out']}x{r['W_out']}x{r['K']}",
                    "OR 2x2 s2", "-", f"{r['H_pool']}x{r['W_pool']}x{r['K']}", ""])
    out.append(["head", f"{feat}", "3 logic layers (= fused d=3 trees)",
                f"{cfg['head_trees']} trees", f"{cfg['head_trees']} bits", ""])
    out.append(["groupsum", f"{cfg['head_trees']} bits", "popcount per group",
                f"{cfg['n_classes']} classes", f"{cfg['n_classes']} scores", ""])
    return md_table(["Layer", "Input", "Operation", "Kernels/trees", "Output", ""], out), feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", help="print only the architecture table of one config")
    ap.add_argument("--measured", default="reports/L01_ooc_measured.json",
                    help="JSON with Vivado measurements (step 5); ignored if missing")
    ap.add_argument("--no-measured", action="store_true")
    ap.add_argument("--csv", default="reports/L01_gate_counts.csv")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    src_assume = "assumed"
    if not args.no_measured and os.path.exists(args.measured):
        with open(args.measured, encoding="utf-8") as f:
            meas = json.load(f)
        for k in ("lut_per_tree", "pc_lut_per_bit", "pc_ff_per_bit"):
            if k in meas:
                ASSUME[k] = float(meas[k])
        src_assume = f"measured with Vivado ({args.measured})"

    if args.arch:
        t, feat = arch_table(CONFIGS[args.arch])
        print(f"## Architecture {args.arch} (source: {CONFIGS[args.arch]['src']})\n")
        print(t)
        print(f"Number of features after the last OR-pool: {feat}")
        return

    print(f"# L01 count tables  (LUT coefficients: {src_assume})\n")
    print("ASSUME = " + json.dumps(ASSUME) + "\n")

    # ---- 1. Flat count, compared with the published numbers ----
    print("## 1. Flat count (appendix A.3 rule: conv before pool + OR-pool + head)\n")
    rows = []
    for name in ["mnist_s", "mnist_m", "mnist_l_k256", "mnist_l_k1024",
                 "cifar_s", "cifar_m", "cifar_b", "cifar_l", "cifar_g"]:
        layers, total, gs, feat = flat_count(CONFIGS[name])
        pub = PUBLISHED.get(name)
        pt = PUBLISHED_TRAIN.get(name)
        rows.append([name, fmt(total), fmt(gs),
                     fmt(int(pt)) if pt else "-",
                     f"{(total - pt) / pt * 100:+.2f}%" if pt else "-",
                     fmt(int(pub)) if pub else "-",
                     f"{total / pub:.2f}" if pub else "-"])
    print(md_table(["Config", "Count (conv+pool+head)", "GroupSum (7/bit)",
                    "Published train-time (A.3)", "Error", "Published Table 1/3 (after training)",
                    "Count / published"], rows))

    layers, total, gs, feat = flat_count(CONFIGS["cifar_s"])
    print("### cifar_s flat count by layer\n")
    print(md_table(["Layer", "Gates"], [[n, fmt(v)] for n, v in layers] +
                   [["**Total**", fmt(total)]]))

    csv_rows = []

    # ---- 2. Folded cifar_s by layer ----
    print("## 2. Folded cifar_s by layer (P = 1)\n")
    conv, feat = folded_conv(CONFIGS["cifar_s"], 1)
    print(md_table(["Layer", "C_in", "K", "Positions", "Gates/kernel", "Flat",
                    "P_b", "Unique gates (folded)", "Cycles", "Line buffer bits"],
                   [[r["layer"], r["C_in"], r["K"], fmt(r["positions"]), r["gates_kernel"],
                     fmt(r["flat_gates"]), r["P_b"], fmt(r["folded_gates"]),
                     fmt(r["cycles"]), fmt(r["linebuf_bits"])] for r in conv]))
    print(f"Total unique gates of the folded conv part (P=1): "
          f"{sum(r['folded_gates'] for r in conv):,}; "
          f"flat: {sum(r['flat_gates'] for r in conv):,}; "
          f"features after pool4: {feat}\n")

    # ---- 3. Resources + latency vs P, for the 3 output options ----
    def heads_for(cfg, feat):
        return [head_a(cfg, feat), head_b(cfg, feat, 1), head_b(cfg, feat, 8),
                head_b(cfg, feat, 1, lfsr=True),
                head_c(cfg, feat, 1, cfg["n_classes"]),
                head_c(cfg, feat, 8, cfg["n_classes"])]

    for name in ["cifar_s", "v4_xs", "v4_s_thin", "v4_s", "v4_m"]:
        cfg = CONFIGS[name]
        print(f"## 3. Folded resources: {name} (head {cfg['head_trees']} trees, "
              f"{cfg['n_classes']} classes)\n")
        tab = []
        for P in (1, 2, 4, 8):
            conv, feat = folded_conv(cfg, P)
            for h in heads_for(cfg, feat):
                t = folded_total(cfg, P, h)
                tab.append([P, h["layer"], fmt(t["lut_conv_logic"]),
                            fmt(h["lut"]), fmt(t["lut_total"]), fmt(t["ff"]),
                            fmt(t["bram36"]), t["dsp"], fmt(t["cycles_pipe"]),
                            f"{t['cycles_pipe'] / 100:.1f}", fmt(t["cycles_seq"]),
                            "UNDER" if t["lut_total"] <= 10000 else "OVER",
                            fits(t)])
                csv_rows.append({
                    "config": name, "P": P, "head": h["layer"],
                    "lut_conv_logic": t["lut_conv_logic"], "lut_head": h["lut"],
                    "lut_total": t["lut_total"], "ff": t["ff"],
                    "bram36": t["bram36"], "dsp": t["dsp"],
                    "cycles_pipe": t["cycles_pipe"], "cycles_seq": t["cycles_seq"],
                    "us_100mhz_pipe": t["cycles_pipe"] / 100,
                    "le_10k_lut": t["lut_total"] <= 10000, "fits_chip": fits(t),
                    "feat": feat, "head_note": h["note"],
                    "lut_per_tree": ASSUME["lut_per_tree"],
                    "pc_lut_per_bit": ASSUME["pc_lut_per_bit"],
                })
        print(md_table(["P", "Head", "LUT conv (logic)", "LUT head",
                        "LUT total", "FF", "BRAM36", "DSP", "Cycles (pipelined)",
                        "us @100MHz", "Cycles (sequential)", "<=10k LUT",
                        "Fits chip"], tab))
        conv, feat = folded_conv(cfg, 1)
        print("Head notes (P=1):")
        for h in heads_for(cfg, feat):
            print(f"  - {h['layer']}: {h['note']}")
        print()

    # ---- 4. Per-layer rows for all configs, written to CSV ----
    for name in ["cifar_s", "v4_xs", "v4_s_thin", "v4_s", "v4_m"]:
        for P in (1, 2, 4, 8):
            conv, feat = folded_conv(CONFIGS[name], P)
            for r in conv:
                d = {"config": name, "P": P, "head": "-", **{
                    k: r[k] for k in ("layer", "C_in", "K", "positions",
                                      "gates_kernel", "flat_gates", "P_b",
                                      "folded_gates", "cycles", "linebuf_bits",
                                      "lut_logic", "lut_mem", "lut_ctrl", "lut",
                                      "ff", "bram36", "dsp")}}
                csv_rows.append(d)

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    keys = []
    for r in csv_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Wrote {len(csv_rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
