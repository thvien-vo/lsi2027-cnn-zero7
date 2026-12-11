"""L02 - Generate rtl/l02/lgn_core.v (Verilog-2001) from the exported hard network.

Streaming ("folded") architecture: every conv block evaluates its K trees once per window,
one window per accepted pixel, so the tree logic is built once and reused for all image
positions. Blocks: thermometer -> window3x3 (rtl/window3x3.v, no padding) -> K trees ->
register -> orpool2 -> next block. After block 3 the 2x2xK3 bits are collected, the head
gate layers are registered layer by layer, the 4 popcounts are pipelined in two stages and
the argmax result goes to a 2-entry output FIFO.

Time-multiplexed blocks (--tm S, or cfg["share"] of a network trained with --share S):
the K trees of a block form K/S groups of S trees that read the same 8 leaves (shared wiring).
Each group is ONE physical tree whose 7 gates take the phase 0..S-1 as extra LUT inputs
(gate = truth table indexed by {phase, a, b}); the S trees of a group are evaluated in S
cycles on the same window. The core then accepts one pixel every S cycles (1,024 x S cycles
per image, still far below the 98,304 cycles of the SPI image frame), and the LUT cost is
about that of K/S trees. Block outputs are kept phase-major (physical bit s*G + g for logical
tree g*S + s); the wiring of the next block and of the head is remapped accordingly.

Interface (like rtl/cnn_core.v, M04.3):
  in_valid/in_ready/in_data[23:0]: 32x32 pixels in row order, R at [7:0], G [15:8], B [23:16]
  out_valid/out_ready/out_label[1:0]/out_count[4*CW-1:0]: one result per image,
  class c count at out_count[c*CW +: CW]. in_ready is low while a result waits in the FIFO.

Usage: python python/l02_gen_rtl.py [--json rtl/mem/l02/lgn.json] [--out rtl/l02/lgn_core.v]
       [--mutate BLOCK:TREE:GATE]  (flip one gate for the mutation check of the testbench)
       [--tm S]                    (time-multiplexing factor, default cfg["share"] or 1)
"""

import argparse
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# gate i (difflogic order) as a Verilog expression of a, b
GATE_EXPR = {
    0: "1'b0", 1: "({a} & {b})", 2: "({a} & ~({b}))", 3: "{a}", 4: "(~({a}) & {b})",
    5: "{b}", 6: "({a} ^ {b})", 7: "({a} | {b})", 8: "~({a} | {b})",
    9: "~({a} ^ {b})", 10: "~({b})", 11: "({a} | ~({b}))", 12: "~({a})",
    13: "(~({a}) | {b})", 14: "~({a} & {b})", 15: "1'b1",
}


def g(op, a, b):
    return GATE_EXPR[op].format(a=a, b=b)


GATE_TT = [[(i >> (3 - (2 * a + b))) & 1 for a in (0, 1) for b in (0, 1)] for i in range(16)]  # [op][2a+b]


def tt_const(ops):
    """Truth table of one time-multiplexed gate: bit {phase, a, b} = gate ops[phase](a, b)."""
    v = 0
    for ph, op in enumerate(ops):
        for ab in range(4):
            v |= GATE_TT[op][ab] << (ph * 4 + ab)
    return f"{4 * len(ops)}'h{v:0{len(ops)}x}"


def tm_tree_expr(win, c_in, ch, pos, ops, remap):
    """ops[phase][gate]; leaves are shared by the phases."""
    leaf = [f"{win}[{pos[j] * c_in + remap(ch[j])}]" for j in range(8)]

    def gt(i, a, b):
        return f"gt({tt_const([o[i] for o in ops])}, ph_c, {a}, {b})"
    l1 = [gt(i, leaf[2 * i], leaf[2 * i + 1]) for i in range(4)]
    l2 = [gt(4 + i, l1[2 * i], l1[2 * i + 1]) for i in range(2)]
    return gt(6, l2[0], l2[1])


def tree_expr(win, c_in, ch, pos, op, remap=lambda c: c):
    leaf = [f"{win}[{pos[j] * c_in + remap(ch[j])}]" for j in range(8)]
    l1 = [g(op[i], leaf[2 * i], leaf[2 * i + 1]) for i in range(4)]
    l2 = [g(op[4 + i], l1[2 * i], l1[2 * i + 1]) for i in range(2)]
    return g(op[6], l2[0], l2[1])


def lut_expr(win, c_in, ch, pos, tt, n, op, remap=lambda c: c):
    """LUT kernel: two n-input table nodes (leaf i of a node = bit i of the index) and one root gate."""
    nodes = []
    for j in range(2):
        leaves = [f"{win}[{pos[j * n + i] * c_in + remap(ch[j * n + i])}]" for i in range(n)]
        idx = "{" + ", ".join(reversed(leaves)) + "}"
        nodes.append(f"lut{n}({1 << n}'h{int(tt[j]):0{(1 << n) // 4}x}, {idx})")
    return g(op, nodes[0], nodes[1])


def gen(net, mutate=None, tm=None):
    t = net["cfg"]["t"]
    S = tm if tm is not None else int(net["cfg"].get("share", 1) or 1)
    assert S >= 1 and (S & (S - 1)) == 0, "time-multiplexing factor must be a power of 2"
    luts = sorted({c["n"] for c in net["convs"] if c.get("kind") == "lut"})
    assert not (luts and S > 1), "LUT kernels are not time-multiplexed"
    pad = bool(net.get("pad"))
    assert not (pad and S > 1), "zero padding is not time-multiplexed"
    if S > 1:
        for layer in net["convs"]:
            assert layer["k"] % S == 0
            for g0 in range(0, layer["k"], S):
                for s_ in range(1, S):
                    assert layer["ch"][g0 + s_] == layer["ch"][g0] and layer["pos"][g0 + s_] == layer["pos"][g0], \
                        "--tm S needs a network trained with --share S (S trees per wiring)"
    pw_ph = max(1, (S - 1).bit_length())
    thr = net["thr"]
    convs = net["convs"]
    head = net["head"]
    gsz = net["g"]
    cw = math.ceil(math.log2(gsz + 1))
    k3 = convs[-1]["k"]
    sizes = [32]
    for _ in convs:
        sizes.append((sizes[-1] - (0 if pad else 2)) // 2)          # 32 -> 15 -> 6 -> 2, padded 32 -> 16 -> 8 -> 4 -> 2
    assert sizes[-1] == 2, sizes
    if mutate:
        b, k, i = mutate
        if convs[b].get("kind") == "lut":                            # flip one table bit (i < 2^n)
            convs[b]["tt"][k][0] = int(convs[b]["tt"][k][0]) ^ (1 << i)
        else:
            convs[b]["op"][k][i] = (convs[b]["op"][k][i] + 1) % 16

    L = []
    w = L.append
    w("// Generated by python/l02_gen_rtl.py from rtl/mem/l02/lgn.json. Do not edit by hand.")
    w(f"// L02 convolutional logic gate network: thermometer T={t}, trees "
      f"{'/'.join(str(c['k']) for c in convs)}, head {'/'.join(str(len(h['op'])) for h in head)}, "
      f"G={gsz} bits per class" + (f", time-multiplexed S={S} ({'/'.join(str(c['k'] // S) for c in convs)} physical trees)." if S > 1 else "."))
    w("// No multiplier, no DSP48E1: thermometer comparators, logic trees, OR pooling, popcount.")
    if mutate:
        w(f"// MUTATED: block {mutate[0] + 1} tree {mutate[1]} gate {mutate[2]} (testbench mutation check)")
    w("module lgn_core (")
    w("    input  wire              clk_sys,")
    w("    input  wire              rst,")
    w("    input  wire              in_valid,")
    w("    output wire              in_ready,")
    w("    input  wire [23:0]       in_data,")
    w("    output wire              out_valid,")
    w("    input  wire              out_ready,")
    w("    output wire [1:0]        out_label,")
    w(f"    output wire [{4 * cw - 1}:0]       out_count")
    w(");")
    w("    wire in_fire = in_valid && in_ready;")
    if S > 1:
        w(f"    // time-multiplexed blocks (S = {S}): one pixel every {S} cycles")
        w(f"    reg [{pw_ph - 1}:0] gap_q;")
        w("    always @(posedge clk_sys)")
        w(f"        if (rst) gap_q <= {pw_ph}'d0;")
        w(f"        else if (in_fire) gap_q <= {pw_ph}'d{S - 1};")
        w(f"        else if (gap_q != {pw_ph}'d0) gap_q <= gap_q - {pw_ph}'d1;")
        w(f"    // gate with S = {S} gate sets: truth table bit {{phase, a, b}}")
        w(f"    function gt;")
        w(f"        input [{4 * S - 1}:0] tt;")
        w(f"        input [{pw_ph - 1}:0] ph;")
        w("        input a, b;")
        w("        gt = tt[{ph, a, b}];")
        w("    endfunction")
    for n in luts:
        w(f"    // {n}-input table node: bit i of the index is leaf i")
        w(f"    function lut{n};")
        w(f"        input [{(1 << n) - 1}:0] tt;")
        w(f"        input [{n - 1}:0] i;")
        w(f"        lut{n} = tt[i];")
        w("    endfunction")
    w("")
    col = ["in_data[7:0]", "in_data[15:8]", "in_data[23:16]"]
    if net.get("color", "rgb") == "ycocg":
        w("    // YCoCg-R colour transform, unsigned 10-bit adders (every result is in 0..255):")
        w("    // co2 = (r - b + 256) >> 1, t = b + co2 - 128, cg2 = (g - t + 256) >> 1, y = t + cg2 - 128")
        w("    wire [9:0] co2_w = ({2'b0, in_data[7:0]} + 10'd256 - {2'b0, in_data[23:16]}) >> 1;")
        w("    wire [9:0] ct_w  = {2'b0, in_data[23:16]} + co2_w - 10'd128;")
        w("    wire [9:0] cg2_w = ({2'b0, in_data[15:8]} + 10'd256 - ct_w) >> 1;")
        w("    wire [9:0] cy_w  = ct_w + cg2_w - 10'd128;")
        col = ["cy_w[7:0]", "co2_w[7:0]", "cg2_w[7:0]"]
    thr3 = thr if isinstance(thr[0], list) else [thr] * 3
    w(f"    // thermometer: bit c*{t} + i = (colour c >= threshold c,i)")
    w(f"    wire [{3 * t - 1}:0] enc_w;")
    for c in range(3):
        for i, th in enumerate(thr3[c]):
            w(f"    assign enc_w[{c * t + i}] = ({col[c]} >= 8'd{th});")
    src_v, src_d, c_in = "in_fire", "enc_w", 3 * t
    remap = lambda c: c                                              # noqa: E731
    for b, layer in enumerate(convs, 1):
        k, hw = layer["k"], sizes[b - 1]
        ho = hw if pad else hw - 2
        w("")
        w(f"    // ---------------------------------------------------------- block {b}: "
          f"{hw}x{hw}x{c_in}{' -> zero pad' if pad else ''} -> {ho}x{ho}x{k} -> OR pool -> {sizes[b]}x{sizes[b]}x{k}")
        if pad:
            w(f"    wire             pd{b}_v, pd{b}_rdy;")
            w(f"    wire [{c_in - 1}:0] pd{b}_d;")
            w(f"    pad1 #(.W({hw}), .H({hw}), .DW({c_in})) u_pad{b} (")
            w(f"        .clk_sys(clk_sys), .rst(rst), .in_valid({src_v}), .in_ready(pd{b}_rdy), .in_data({src_d}),")
            w(f"        .out_valid(pd{b}_v), .out_data(pd{b}_d));")
            src_v, src_d, hw = f"pd{b}_v", f"pd{b}_d", hw + 2
        w(f"    wire             w{b}_v;")
        w(f"    wire [{9 * c_in - 1}:0] w{b}_d;")
        w(f"    window3x3 #(.W({hw}), .H({hw}), .DW({c_in})) u_win{b} (")
        w(f"        .clk_sys(clk_sys), .rst(rst), .in_en({src_v}), .in_data({src_d}),")
        w(f"        .out_valid(w{b}_v), .out_data(w{b}_d));")
        if S == 1:
            w(f"    wire [{k - 1}:0] t{b}_w;")
            for j in range(k):
                if layer.get("kind") == "lut":
                    e = lut_expr(f"w{b}_d", c_in, layer["ch"][j], layer["pos"][j], layer["tt"][j],
                                 layer["n"], layer["op"][j], remap)
                else:
                    e = tree_expr(f"w{b}_d", c_in, layer["ch"][j], layer["pos"][j], layer["op"][j], remap)
                w(f"    assign t{b}_w[{j}] = {e};")
            w(f"    reg  [{k - 1}:0] t{b}_q;")
            w(f"    reg          t{b}_v;")
            w(f"    always @(posedge clk_sys) t{b}_q <= t{b}_w;")
            w(f"    always @(posedge clk_sys) t{b}_v <= rst ? 1'b0 : w{b}_v;")
        else:
            G = k // S
            w(f"    // {G} physical trees x {S} phases: phase 0 in the cycle of w{b}_v, phases 1..{S - 1} after it")
            w(f"    reg  [{pw_ph - 1}:0] ph{b}_q;")
            w(f"    reg          run{b}_q;")
            w(f"    wire         act{b} = w{b}_v || run{b}_q;")
            w(f"    wire [{pw_ph - 1}:0] ph{b}_c = w{b}_v ? {pw_ph}'d0 : ph{b}_q;")
            w("    always @(posedge clk_sys) begin")
            w("        if (rst) begin")
            w(f"            run{b}_q <= 1'b0;")
            w(f"            ph{b}_q  <= {pw_ph}'d0;")
            w(f"        end else if (w{b}_v) begin")
            w(f"            run{b}_q <= 1'b1;")
            w(f"            ph{b}_q  <= {pw_ph}'d1;")
            w(f"        end else if (run{b}_q) begin")
            w(f"            ph{b}_q  <= ph{b}_q + {pw_ph}'d1;")
            w(f"            if (ph{b}_q == {pw_ph}'d{S - 1}) run{b}_q <= 1'b0;")
            w("        end")
            w("    end")
            w(f"    wire [{G - 1}:0] tp{b}_w;")
            for gi in range(G):
                j0 = gi * S
                ops = [layer["op"][j0 + s_] for s_ in range(S)]
                e = tm_tree_expr(f"w{b}_d", c_in, layer["ch"][j0], layer["pos"][j0], ops, remap)
                w(f"    assign tp{b}_w[{gi}] = {e.replace('ph_c', f'ph{b}_c')};")
            w(f"    // phase-major: bit s*{G} + g = logical tree g*{S} + s")
            w(f"    reg  [{k - 1}:0] t{b}_q;")
            w(f"    reg          t{b}_v;")
            w(f"    always @(posedge clk_sys) if (act{b}) t{b}_q <= {{tp{b}_w, t{b}_q[{k - 1}:{G}]}};")
            w(f"    always @(posedge clk_sys) t{b}_v <= rst ? 1'b0 : (run{b}_q && ph{b}_q == {pw_ph}'d{S - 1});")
        w(f"    wire             p{b}_v;")
        w(f"    wire [{k - 1}:0] p{b}_d;")
        w(f"    orpool2 #(.W({hw - 2}), .H({hw - 2}), .C({k})) u_pool{b} (")
        w(f"        .clk_sys(clk_sys), .rst(rst), .in_valid(t{b}_v), .in_data(t{b}_q),")
        w(f"        .out_valid(p{b}_v), .out_data(p{b}_d));")
        src_v, src_d, c_in = f"p{b}_v", f"p{b}_d", k
        if S > 1:
            remap = (lambda kk, gg: (lambda c: (c % S) * gg + c // S))(k, k // S)
        else:
            remap = lambda c: c                                      # noqa: E731
    nf = 4 * k3
    w("")
    w(f"    // ---------------------------------------------------------- flatten 2x2x{k3}: bit p*{k3} + k")
    w(f"    reg [{nf - 1}:0] f_q;")
    w("    reg [1:0]   fp_q;")
    w("    reg         fv_q;")
    w("    always @(posedge clk_sys) begin")
    w("        if (rst) begin")
    w("            fp_q <= 2'd0;")
    w("            fv_q <= 1'b0;")
    w("        end else begin")
    w(f"            fv_q <= {src_v} && (fp_q == 2'd3);")
    w(f"            if ({src_v}) fp_q <= fp_q + 2'd1;")
    w("        end")
    w(f"        if ({src_v}) f_q[fp_q * {k3} +: {k3}] <= {src_d};")
    w("    end")
    prev, prev_v = "f_q", "fv_q"
    fmap = lambda i: (i // k3) * k3 + remap(i % k3)                 # noqa: E731
    for h, layer in enumerate(head, 1):
        n = len(layer["op"])
        mp = fmap if h == 1 else (lambda i: i)
        w("")
        w(f"    // ---------------------------------------------------------- head layer {h}: {n} gates")
        w(f"    wire [{n - 1}:0] h{h}_w;")
        for j in range(n):
            w(f"    assign h{h}_w[{j}] = {g(layer['op'][j], f'{prev}[{mp(layer['a'][j])}]', f'{prev}[{mp(layer['b'][j])}]')};")
        w(f"    reg  [{n - 1}:0] h{h}_q;")
        w(f"    reg          h{h}_v;")
        w(f"    always @(posedge clk_sys) h{h}_q <= h{h}_w;")
        w(f"    always @(posedge clk_sys) h{h}_v <= rst ? 1'b0 : {prev_v};")
        prev, prev_v = f"h{h}_q", f"h{h}_v"
    chunk = 32
    nch = math.ceil(gsz / chunk)
    pw = math.ceil(math.log2(chunk + 1))
    w("")
    w(f"    // ---------------------------------------------------------- popcount, {gsz} bits per class,")
    w(f"    // stage 1: {nch} partial sums of {chunk} bits, stage 2: sum of the partials")
    w(f"    reg [{4 * nch * pw - 1}:0] ps_w;")
    w(f"    reg [{4 * nch * pw - 1}:0] ps_q;")
    w(f"    reg [{4 * cw - 1}:0] cnt_w;")
    w(f"    reg [{4 * cw - 1}:0] cnt_q;")
    w("    reg         ps_v, cnt_v;")
    w("    integer pc, pp, pb;")
    w("    always @* begin")
    w("        for (pc = 0; pc < 4; pc = pc + 1)")
    w(f"            for (pp = 0; pp < {nch}; pp = pp + 1) begin")
    w(f"                ps_w[(pc * {nch} + pp) * {pw} +: {pw}] = {pw}'d0;")
    w(f"                for (pb = 0; pb < {chunk}; pb = pb + 1)")
    w(f"                    if (pp * {chunk} + pb < {gsz})")
    w(f"                        ps_w[(pc * {nch} + pp) * {pw} +: {pw}] = ps_w[(pc * {nch} + pp) * {pw} +: {pw}]"
      f" + {{{{{pw - 1}{{1'b0}}}}, {prev}[pc * {gsz} + pp * {chunk} + pb]}};")
    w("            end")
    w("    end")
    w("    always @* begin")
    w("        for (pc = 0; pc < 4; pc = pc + 1) begin")
    w(f"            cnt_w[pc * {cw} +: {cw}] = {cw}'d0;")
    w(f"            for (pp = 0; pp < {nch}; pp = pp + 1)")
    w(f"                cnt_w[pc * {cw} +: {cw}] = cnt_w[pc * {cw} +: {cw}]"
      f" + {{{{{cw - pw}{{1'b0}}}}, ps_q[(pc * {nch} + pp) * {pw} +: {pw}]}};")
    w("        end")
    w("    end")
    w("    always @(posedge clk_sys) begin")
    w("        ps_q  <= ps_w;")
    w("        cnt_q <= cnt_w;")
    w(f"        ps_v  <= rst ? 1'b0 : {prev_v};")
    w("        cnt_v <= rst ? 1'b0 : ps_v;")
    w("    end")
    w("")
    w("    // ---------------------------------------------------------- argmax (first max = smallest index)")
    w(f"    wire [{cw - 1}:0] c0_w = cnt_q[{cw - 1}:0];")
    w(f"    wire [{cw - 1}:0] c1_w = cnt_q[{2 * cw - 1}:{cw}];")
    w(f"    wire [{cw - 1}:0] c2_w = cnt_q[{3 * cw - 1}:{2 * cw}];")
    w(f"    wire [{cw - 1}:0] c3_w = cnt_q[{4 * cw - 1}:{3 * cw}];")
    w("    wire        s01_w = (c1_w > c0_w);")
    w(f"    wire [{cw - 1}:0] m01_w = s01_w ? c1_w : c0_w;")
    w("    wire        s23_w = (c3_w > c2_w);")
    w(f"    wire [{cw - 1}:0] m23_w = s23_w ? c3_w : c2_w;")
    w("    wire        shi_w = (m23_w > m01_w);")
    w("    wire [1:0]  lab_w = shi_w ? {1'b1, s23_w} : {1'b0, s01_w};")
    w("")
    w("    // ---------------------------------------------------------- 2-entry output FIFO")
    w(f"    reg [{4 * cw + 1}:0] fifo [0:1];")
    w("    reg       wp_q, rp_q;")
    w("    reg [1:0] n_q;")
    w("    wire      pop = (n_q != 2'd0) && out_ready;")
    w("    assign out_valid = (n_q != 2'd0);")
    w(f"    assign out_label = fifo[rp_q][{4 * cw + 1}:{4 * cw}];")
    w(f"    assign out_count = fifo[rp_q][{4 * cw - 1}:0];")
    w("    assign in_ready  = (n_q == 2'd0)" + (f" && (gap_q == {pw_ph}'d0)" if S > 1 else "")
      + (" && pd1_rdy;" if pad else ";"))
    w("    always @(posedge clk_sys) begin")
    w("        if (cnt_v) fifo[wp_q] <= {lab_w, cnt_q};")
    w("        if (rst) begin")
    w("            wp_q <= 1'b0;")
    w("            rp_q <= 1'b0;")
    w("            n_q  <= 2'd0;")
    w("        end else begin")
    w("            if (cnt_v) wp_q <= ~wp_q;")
    w("            if (pop)   rp_q <= ~rp_q;")
    w("            n_q <= n_q + {1'b0, cnt_v} - {1'b0, pop};")
    w("        end")
    w("    end")
    w("endmodule")
    return "\n".join(L) + "\n", cw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(ROOT, "rtl", "mem", "l02", "lgn.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "rtl", "l02", "lgn_core.v"))
    ap.add_argument("--mutate", default=None, help="BLOCK:TREE:GATE, block counted from 1")
    ap.add_argument("--tm", type=int, default=None, help="time-multiplexing factor (default cfg share)")
    args = ap.parse_args()
    with open(args.json) as f:
        net = json.load(f)
    mut = None
    if args.mutate:
        b, k, i = (int(v) for v in args.mutate.split(":"))
        mut = (b - 1, k, i)
    text, cw = gen(net, mut, args.tm)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="\n") as f:
        f.write(text)
    print(f"wrote {args.out} ({len(text.splitlines())} lines, count width {cw})")
    print("L02_GEN_DONE")


if __name__ == "__main__":
    main()
