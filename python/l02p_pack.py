"""
L02-P: pack a padded 4-block logic gate network (python/l02_lgn.py --pad) for the BRAM-programmed
core rtl/l02p/lgnp_core.v, and emulate that core bit by bit to check the packing against golden.

The core keeps every feature map as bit rows: word (channel c, row r) holds the S pixels of that
row, bit x = column x. A tree is evaluated on a whole row at once: its two input channels are read
row by row (both ports of the input memory), the last three rows of each are kept in registers,
and each leaf is one of those 6 rows shifted by -1, 0 or +1 column. 7 gates act on all S columns
in parallel; two conv rows are OR-pooled into one output row. Per tree: S + 1 cycles.

Files written to --out (default rtl/mem/l02p):
  lgnp_tree<e>.mem  one word per tree, blocks in order, LSB first; with PAR engines tree i is
                  word i // PAR of file e = i % PAR (one single-port block ROM per engine):
                  c0 [CW] | c1 [CW] | 8 x leaf {sel, dy[2], dx[2]} | 7 x op[4]
                  (leaf j reads channel sel ? c1 : c0 at row r + dy - 1, column x + dx - 1;
                   ops 0-3 on leaf pairs, 4-5 on their results, 6 = root, as l02_golden.tree_conv)
  lgnp_head<e>.mem  one word per head gate, layer 1 then layer 2, split like the trees:
                  a [AW] | b [AW] | op[4].
                  Layer 1 a / b = 2 * (block-4 word address) + column; layer 2 a / b = index into
                  the layer-1 outputs. Layer-2 gates are in class order, g per class.
  lgnp_cfg.vh     localparams of the network (sizes, widths, bases)
  lgnp_enc.v      colour transform + thermometer, combinational
Usage:
  python3 python/l02p_pack.py --json python/out/l02p.json [--check 20]
  python3 python/l02p_pack.py --ckpt python/out/sweep/p5_w128.pt --check 20   (exports first)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import l02_golden as golden  # noqa: E402


def clog2(v):
    return max(1, int(np.ceil(np.log2(max(v, 2)))))


def plan(net, par=1):
    """Sizes of the 4 blocks and widths of every field; par = trees (and head gates) per cycle."""
    assert net.get("pad"), "L02-P runs padded networks (train with --pad)"
    convs = net["convs"]
    assert len(convs) == 4 and all(c.get("kind", "tree") == "tree" for c in convs)
    assert len(net["head"]) == 2, "two head layers"
    t = len(net["thr"][0]) if isinstance(net["thr"][0], list) else len(net["thr"])
    p = {"t": t, "c0": 3 * t, "s": [32, 16, 8, 4], "k": [c["k"] for c in convs],
         "cin": [c["c_in"] for c in convs]}
    assert p["cin"][0] == p["c0"] and p["cin"][1:] == p["k"][:3]
    p["cw"] = clog2(max(p["cin"]))
    p["tw"] = 2 * p["cw"] + 40 + 28
    p["tb"] = [int(sum(p["k"][:i])) for i in range(4)]
    p["nt"] = int(sum(p["k"]))
    p["hg"] = [len(net["head"][0]["op"]), len(net["head"][1]["op"])]
    p["g"] = net["g"]
    assert p["hg"][1] == 4 * p["g"]
    nfeat = 4 * p["k"][3]
    assert len(set(net["head"][0]["a"]) | set(net["head"][0]["b"])) <= nfeat
    p["aw"] = max(clog2(2 * 2 * p["k"][3]), clog2(p["hg"][0]))
    p["hw"] = 2 * p["aw"] + 4
    p["cntw"] = clog2(p["g"] + 1)
    p["par"] = par
    assert par in (1, 2) and all(k % par == 0 for k in p["k"]) and p["g"] % par == 0
    assert all(h % par == 0 for h in p["hg"])
    return p


def pack_trees(net, p):
    words = []
    for layer in net["convs"]:
        for k in range(layer["k"]):
            ch, pos, op = layer["ch"][k], layer["pos"][k], layer["op"][k]
            chans = sorted(set(ch), key=ch.index)
            assert len(chans) <= 2, "trees read at most 2 channels (train without --any-ch)"
            c0 = chans[0]
            c1 = chans[1] if len(chans) == 2 else chans[0]
            w = c0 | (c1 << p["cw"])
            for j in range(8):
                sel = 1 if (ch[j] == c1 and c1 != c0) else 0
                dy, dx = pos[j] // 3, pos[j] % 3
                w |= (sel | (dy << 1) | (dx << 3)) << (2 * p["cw"] + 5 * j)
            for m in range(7):
                w |= int(op[m]) << (2 * p["cw"] + 40 + 4 * m)
            words.append(w)
    return words


def pack_head(net, p):
    k4 = p["k"][3]
    words = []
    h1, h2 = net["head"]
    for a, b, op in zip(h1["a"], h1["b"], h1["op"]):
        loc = []
        for f in (a, b):
            px, k = divmod(f, k4)                      # feature = pixel * K4 + channel, pixel = y*2+x
            y, x = divmod(px, 2)
            loc.append(((k * 2 + y) << 1) | x)
        words.append(loc[0] | (loc[1] << p["aw"]) | (int(op) << (2 * p["aw"])))
    for a, b, op in zip(h2["a"], h2["b"], h2["op"]):
        words.append(a | (b << p["aw"]) | (int(op) << (2 * p["aw"])))
    return words


def write_mem(path, words, width):
    nd = (width + 3) // 4
    with open(path, "w") as f:
        for w in words:
            f.write(f"{w:0{nd}x}\n")


def enc_verilog(net, p):
    """Combinational encoder module (same arithmetic as l02_gen_rtl)."""
    t = p["t"]
    thr = net["thr"] if isinstance(net["thr"][0], list) else [net["thr"]] * 3
    lines = ["// Generated by python/l02p_pack.py. Do not edit by hand.",
             "// Colour transform + thermometer: enc bit c*T + i = (colour c >= threshold c,i).",
             "module lgnp_enc (", "    input  wire [23:0] in_data,",
             f"    output wire [{3 * t - 1}:0] enc", ");"]
    col = ["in_data[7:0]", "in_data[15:8]", "in_data[23:16]"]
    if net.get("color", "rgb") == "ycocg":
        lines += [
            "    // YCoCg-R, unsigned 10-bit adders (every result is in 0..255)",
            "    wire [9:0] co2_w = ({2'b0, in_data[7:0]} + 10'd256 - {2'b0, in_data[23:16]}) >> 1;",
            "    wire [9:0] ct_w  = {2'b0, in_data[23:16]} + co2_w - 10'd128;",
            "    wire [9:0] cg2_w = ({2'b0, in_data[15:8]} + 10'd256 - ct_w) >> 1;",
            "    wire [9:0] cy_w  = ct_w + cg2_w - 10'd128;"]
        col = ["cy_w[7:0]", "co2_w[7:0]", "cg2_w[7:0]"]
    for c in range(3):
        for i, th in enumerate(thr[c]):
            lines.append(f"    assign enc[{c * t + i}] = ({col[c]} >= 8'd{th});")
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def cfg_vh(p):
    k = p["k"]
    lines = ["// Generated by python/l02p_pack.py. Do not edit by hand.",
             f"// L02-P network: T={p['t']}, trees {'/'.join(map(str, k))}, head "
             f"{p['hg'][0]}/{p['hg'][1]}, G={p['g']} per class.",
             f"localparam integer T     = {p['t']};",
             f"localparam integer C0    = {p['c0']};",
             f"localparam integer K1    = {k[0]};",
             f"localparam integer K2    = {k[1]};",
             f"localparam integer K3    = {k[2]};",
             f"localparam integer K4    = {k[3]};",
             f"localparam integer CW    = {p['cw']};      // channel index width",
             f"localparam integer TW    = {p['tw']};      // tree word width",
             f"localparam integer NT    = {p['nt']};      // trees",
             f"localparam integer TB2   = {p['tb'][1]};",
             f"localparam integer TB3   = {p['tb'][2]};",
             f"localparam integer TB4   = {p['tb'][3]};",
             f"localparam integer HG1   = {p['hg'][0]};",
             f"localparam integer HG2   = {p['hg'][1]};",
             f"localparam integer G     = {p['g']};",
             f"localparam integer AW    = {p['aw']};      // head index width",
             f"localparam integer HW    = {p['hw']};      // head word width",
             f"localparam integer CNTW  = {p['cntw']};",
             f"localparam integer PAR   = {p['par']};      // trees / head gates per cycle (engines)"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ bit-level emulation of the core
def emulate(img, net, p, trees, heads):
    """img uint8 (3,32,32) -> (label, counts, pooled maps): the core's algorithm on packed words."""
    enc = golden.encode(img[None], net["thr"], net.get("color", "rgb"))[0]       # C0,32,32
    mem = [[sum(int(enc[c, r, x]) << x for x in range(32)) for r in range(32)] for c in range(p["c0"])]
    cw = p["cw"]
    mask_c = (1 << cw) - 1
    ti = 0
    pooled = []
    for b in range(4):
        s = p["s"][b]
        full = (1 << s) - 1
        out = []
        for k in range(p["k"][b]):
            w = trees[ti]
            ti += 1
            c = [w & mask_c, (w >> cw) & mask_c]
            leaves = [(w >> (2 * cw + 5 * j)) & 31 for j in range(8)]
            ops = [(w >> (2 * cw + 40 + 4 * m)) & 15 for m in range(7)]
            rows = []
            for r in range(s):
                def leaf(v):
                    sel, dy, dx = v & 1, (v >> 1) & 3, (v >> 3) & 3
                    rr = r + dy - 1
                    row = mem[c[sel]][rr] if 0 <= rr < s else 0
                    row = (row << 1) if dx == 0 else (row >> 1) if dx == 2 else row
                    return row & full

                def g(op, a, bb):
                    co = golden.GATE_COEF[op]
                    res = 0
                    for x in range(s):
                        va, vb = (a >> x) & 1, (bb >> x) & 1
                        res |= int(co[0] + co[1] * va + co[2] * vb + co[3] * va * vb) << x
                    return res
                lv = [leaf(v) for v in leaves]
                g1 = [g(ops[m], lv[2 * m], lv[2 * m + 1]) for m in range(4)]
                g2 = [g(ops[4 + m], g1[2 * m], g1[2 * m + 1]) for m in range(2)]
                rows.append(g(ops[6], g2[0], g2[1]))
            for r in range(0, s, 2):
                v = rows[r] | rows[r + 1]
                out.append(sum((((v >> (2 * x)) | (v >> (2 * x + 1))) & 1) << x for x in range(s // 2)))
        mem = [out[k * (s // 2):(k + 1) * (s // 2)] for k in range(p["k"][b])]
        pooled.append(np.array([[[(row >> x) & 1 for x in range(s // 2)] for row in ch] for ch in mem],
                               dtype=np.uint8))
    aw, ma = p["aw"], (1 << p["aw"]) - 1
    h1 = []
    for w in heads[:p["hg"][0]]:
        a, bb, op = w & ma, (w >> aw) & ma, (w >> 2 * aw) & 15
        va = (mem[(a >> 1) // 2][(a >> 1) % 2] >> (a & 1)) & 1
        vb = (mem[(bb >> 1) // 2][(bb >> 1) % 2] >> (bb & 1)) & 1
        h1.append(int(golden.gate(np.uint8(va), np.uint8(vb), op)))
    counts = [0, 0, 0, 0]
    for i, w in enumerate(heads[p["hg"][0]:]):
        a, bb, op = w & ma, (w >> aw) & ma, (w >> 2 * aw) & 15
        counts[i // p["g"]] += int(golden.gate(np.uint8(h1[a]), np.uint8(h1[bb]), op))
    return int(np.argmax(counts)), counts, pooled


XC7S25_BRAM36 = 45          # Spartan-7 XC7S25: 45 RAMB36 (90 RAMB18), 14,600 LUT, 80 DSP48E1
TOP_BRAM36 = 1.0            # top level: img_buffer 1,024 x 24 (one RAMB36); SPI uses none


def bram36(depth, width):
    """RAMB36 needed for a depth x width memory the way Vivado maps it by default: one block RAM
    configuration deep enough for the whole depth (no depth cascading), as many in parallel as the
    width needs; a RAMB18 counts 0.5. Checked against Vivado 2022.2 on L02-P p5_w128 (PAR 1: 45
    counted, 44.5 placed and routed; PAR 2: 47 counted, 46 after synthesis)."""
    best = float("inf")
    for d, w, unit in [(512, 72, 1), (1024, 36, 1), (2048, 18, 1), (4096, 9, 1), (8192, 4, 1), (16384, 2, 1),
                       (32768, 1, 1), (512, 36, .5), (1024, 18, .5), (2048, 9, .5), (4096, 4, .5), (8192, 2, .5),
                       (16384, 1, .5)]:
        if d >= depth:
            best = min(best, -(-width // w) * unit)
    if best == float("inf"):                                  # deeper than 32K: 32K x 1 blocks in depth
        best = -(-depth // 32768) * width
    return best


def memories(p):
    """(name, depth, width, copies) of every memory of lgnp_core: per engine one tree ROM and one head
    ROM (words e, e + PAR, ...) and one copy of every feature-map bank."""
    k, c = p["k"], p["par"]
    return [("trees", p["nt"] // c, p["tw"], c), ("head", sum(p["hg"]) // c, p["hw"], c), ("M0", p["c0"] * 32, 32, c),
            ("M1", k[0] * 16, 16, c), ("M2", k[1] * 8, 8, c), ("M3", k[2] * 4, 4, c), ("M4", k[3] * 2, 2, c),
            ("H1", p["hg"][0], 1, c)]


def bram_total(p):
    return sum(bram36(d, w) * c for _, d, w, c in memories(p)) + TOP_BRAM36


def fit(ks, head, t=7, wire="random", par=1):
    """Block RAM (RAMB36, Vivado's mapping, with the top level) of L02-P for a padded 4-block
    network before training it: trees ks, head layer sizes head, t thresholds per colour.
    wire="hash": wiring generated on the chip, 28 bits per tree and 4 bits per head gate."""
    c0 = 3 * t
    cin = [c0] + list(ks[:3])
    if wire == "hash":
        tw, hw = 28, 4
    else:
        tw = 2 * clog2(max(cin)) + 68
        hw = 2 * max(clog2(4 * ks[3]), clog2(max(head))) + 4
    m = [(sum(ks) // par, tw, par), (sum(head) // par, hw, par), (c0 * 32, 32, par), (ks[0] * 16, 16, par),
         (ks[1] * 8, 8, par), (ks[2] * 4, 4, par), (ks[3] * 2, 2, par)]
    m += [(h, 1, par) for h in head[:-1]]                       # outputs of every head layer but the last
    return sum(bram36(d, w) * c for d, w, c in m) + TOP_BRAM36


def cycles(p):
    """Core cycles per image: load 1,024 pixels + C0 row writes per image row, S + 1 per tree,
    one per head gate, small fixed overheads (pipeline drain per block and head layer)."""
    load = 1024 + 32 * p["c0"]
    conv = sum(k // p["par"] * (s + 1) for k, s in zip(p["k"], p["s"]))
    return load, conv, sum(p["hg"]) // p["par"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json")
    ap.add_argument("--ckpt", help="export this checkpoint first (to --json, default python/out/l02p.json)")
    ap.add_argument("--out", default=os.path.join(ROOT, "rtl", "mem", "l02p"))
    ap.add_argument("--check", type=int, default=0, help="emulate N test vectors against golden")
    ap.add_argument("--vectors", default=os.path.join(ROOT, "tb", "vectors"))
    ap.add_argument("--par", type=int, choices=[1, 2], default=2,
                    help="trees and head gates per cycle (2 = twice as fast, one more copy of the "
                         "feature-map memories); falls back to 1 if 2 does not fit --max-bram")
    ap.add_argument("--max-bram", type=float, default=45.0,
                    help="refuse networks whose core + top level need more RAMB36 than this "
                         "(XC7S25 has 45; the count follows Vivado's mapping and is 0.5 to 1 above it)")
    args = ap.parse_args()
    if args.ckpt:
        from l02_lgn import export
        args.json = args.json or os.path.join(HERE, "out", "l02p.json")
        export(argparse.Namespace(ckpt=args.ckpt, out=args.json))
    net = golden.load(args.json)
    p = plan(net, args.par)
    if p["par"] == 2 and bram_total(p) > args.max_bram:
        print(f"PAR 2 needs {bram_total(p):g} RAMB36 > {args.max_bram:g}: using PAR 1")
        p = plan(net, 1)
    mems = memories(p)
    total = bram_total(p)
    print(f"PAR {p['par']}; block RAM (RAMB36): "
          + ", ".join(f"{n} {d}x{w}{'x' + str(c) if c > 1 else ''} {bram36(d, w) * c:g}" for n, d, w, c in mems)
          + f", top {TOP_BRAM36:g}; total {total:g} of {XC7S25_BRAM36} on the XC7S25")
    if total > args.max_bram:
        sys.exit(f"L02P_PACK_TOO_BIG: {total:g} RAMB36 > --max-bram {args.max_bram:g}; use a smaller network")
    trees, heads = pack_trees(net, p), pack_head(net, p)
    os.makedirs(args.out, exist_ok=True)
    for f in ("lgnp_tree.mem", "lgnp_head.mem", "lgnp_tree1.mem", "lgnp_head1.mem"):   # stale files
        if os.path.exists(os.path.join(args.out, f)):
            os.remove(os.path.join(args.out, f))
    for e in range(p["par"]):
        write_mem(os.path.join(args.out, f"lgnp_tree{e}.mem"), trees[e::p["par"]], p["tw"])
        write_mem(os.path.join(args.out, f"lgnp_head{e}.mem"), heads[e::p["par"]], p["hw"])
    with open(os.path.join(args.out, "lgnp_cfg.vh"), "w") as f:
        f.write(cfg_vh(p))
    with open(os.path.join(args.out, "lgnp_enc.v"), "w") as f:
        f.write(enc_verilog(net, p))
    bits_t, bits_h = len(trees) * p["tw"], len(heads) * p["hw"]
    load, conv, head = cycles(p)
    print(f"packed {len(trees)} trees x {p['tw']} bits ({bits_t / 1e3:.0f} kbit), {len(heads)} head gates x "
          f"{p['hw']} bits ({bits_h / 1e3:.0f} kbit) to {args.out}")
    print(f"cycles per image: load {load}, trees {conv}, head {head}, total ~{load + conv + head}")
    if args.check:
        imgs = golden_imgs(args.vectors, args.check)
        lab_g, cnt_g, lay = golden.infer(imgs, net, layers=True)
        for i, img in enumerate(imgs):
            lab, cnt, pooled = emulate(img, net, p, trees, heads)
            for b in range(4):
                assert (pooled[b] == lay[f"pool{b + 1}"][i]).all(), f"image {i}: block {b + 1} differs"
            assert lab == lab_g[i] and cnt == list(cnt_g[i]), f"image {i}: {cnt} vs {list(cnt_g[i])}"
        print(f"L02P_PACK_CHECK_PASS: emulated core == golden on {len(imgs)} images (every block and the counts)")


def golden_imgs(vec_dir, n):
    """First n test vectors: tb/vectors/img_XXX.hex, one byte per line in (row, column, channel) order."""
    imgs = []
    for i in range(n):
        with open(os.path.join(vec_dir, f"img_{i:03d}.hex")) as f:
            vals = [int(v, 16) for v in f.read().split()]
        imgs.append(np.array(vals, dtype=np.uint8).reshape(32, 32, 3).transpose(2, 0, 1))
    return np.stack(imgs)


if __name__ == "__main__":
    main()
