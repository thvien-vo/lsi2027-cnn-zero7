// L02-P: BRAM-programmed convolutional logic gate network core (padded 4-block networks of
// python/l02_lgn.py --pad). Same ports as the hardwired rtl/l02/lgn_core.v.
// The network is data, not logic: tree wiring and gates in lgnp_tree<e>.mem, head gates in
// lgnp_head<e>.mem (e = engine: tree / head gate i is in file i mod PAR, word i / PAR), sizes in
// lgnp_cfg.vh, thresholds in lgnp_enc.v (python/l02p_pack.py writes them all). Bit-exact with
// python/l02_golden.py.
//
// Feature maps are bit rows: word (channel c, row r) of bank Mb holds the pixels of that row,
// bit x = column x. M0 = thermometer bits of the image (32 x 32), M1..M4 = pooled outputs of
// blocks 1..4 (16, 8, 4, 2 wide). PAR engines (1 or 2, lgnp_cfg.vh) run side by side, engine e
// on trees PAR*j + e, each with its own copy of the banks. An engine evaluates a tree on a whole
// row per cycle:
//   F  read row i of the tree's two input channels (ports A and B of its copy)
//   D  shift them into 3-row registers (rows i-2, i-1, i; zero above and below the image)
//   C  8 leaves = one of the 6 rows shifted by -1, 0 or +1 column (zero padding at the sides)
//   G  7 gates on all columns at once -> conv row i-1
//   P  rows 2j and 2j+1 OR-pooled, column pairs OR-ed -> output word (tree, j), written through
//      write port e of every copy of the output bank
// One step of PAR trees takes S + 1 cycles (S = input width); the next words are read meanwhile.
// Head: PAR gates per cycle. Layer 1 reads 2 bits of M4, layer 2 two bits of the layer-1 outputs
// (bank H1) and adds its outputs to the count of their class (G gates per class, in order).
// out_label = first class with the largest count.
`ifndef LGNP_TREE0_FILE
`define LGNP_TREE0_FILE "lgnp_tree0.mem"
`endif
`ifndef LGNP_TREE1_FILE
`define LGNP_TREE1_FILE "lgnp_tree1.mem"
`endif
`ifndef LGNP_HEAD0_FILE
`define LGNP_HEAD0_FILE "lgnp_head0.mem"
`endif
`ifndef LGNP_HEAD1_FILE
`define LGNP_HEAD1_FILE "lgnp_head1.mem"
`endif
module lgnp_core #(
    parameter TREE0_FILE = `LGNP_TREE0_FILE,        // Vivado: read_mem the files, names are enough
    parameter TREE1_FILE = `LGNP_TREE1_FILE,
    parameter HEAD0_FILE = `LGNP_HEAD0_FILE,
    parameter HEAD1_FILE = `LGNP_HEAD1_FILE
) (
    clk_sys, rst, in_valid, in_ready, in_data, out_valid, out_ready, out_label, out_count
);
`include "lgnp_cfg.vh"
    function integer clog2;
        input integer value;
        integer v;
        begin
            v = value - 1;
            clog2 = 0;
            while (v > 0) begin
                clog2 = clog2 + 1;
                v = v >> 1;
            end
        end
    endfunction
    localparam A0 = clog2(C0 * 32);
    localparam A1 = clog2(K1 * 16);
    localparam A2 = clog2(K2 * 8);
    localparam A3 = clog2(K3 * 4);
    localparam A4 = clog2(K4 * 2);
    localparam AT = clog2(NT);
    localparam AH = clog2(HG1 + HG2);
    localparam NTE = NT / PAR;                  // words per tree ROM (one ROM per engine)
    localparam NHE = (HG1 + HG2) / PAR;         // words per head ROM
    localparam ATE = clog2(NTE);
    localparam AHE = clog2(NHE);
    localparam AG = clog2(HG1);
    localparam KW = clog2(K4 + 1);              // tree counter width (K4 is the largest block)
    localparam NW = clog2(HG1 + 1);             // head gate counter width (HG1 >= HG2)

    input  wire              clk_sys;
    input  wire              rst;
    input  wire              in_valid;
    output wire              in_ready;
    input  wire [23:0]       in_data;
    output wire              out_valid;
    input  wire              out_ready;
    output wire [1:0]        out_label;
    output wire [4*CNTW-1:0] out_count;

    localparam [2:0] ST_LOAD = 3'd0, ST_FLUSH = 3'd1, ST_PREP = 3'd2, ST_CONV = 3'd3,
                     ST_DRAIN = 3'd4, ST_HEAD = 3'd5, ST_HDRAIN = 3'd6, ST_OUT = 3'd7;
    reg [2:0] st_q;

    // ------------------------------------------------------------------ gate (difflogic order)
    // op: 0 false, 1 and, 2 a and not b, 3 a, 4 not a and b, 5 b, 6 xor, 7 or, 8 nor, 9 xnor,
    // 10 not b, 11 a or not b, 12 not a, 13 not a or b, 14 nand, 15 true. Truth table bit {a,b}.
    function [31:0] gate32;
        input [3:0]  op;
        input [31:0] a;
        input [31:0] b;
        reg   [3:0]  tt;
        integer x;
        begin
            case (op)
                4'd0:  tt = 4'b0000;  4'd1:  tt = 4'b1000;  4'd2:  tt = 4'b0100;  4'd3:  tt = 4'b1100;
                4'd4:  tt = 4'b0010;  4'd5:  tt = 4'b1010;  4'd6:  tt = 4'b0110;  4'd7:  tt = 4'b1110;
                4'd8:  tt = 4'b0001;  4'd9:  tt = 4'b1001;  4'd10: tt = 4'b0101;  4'd11: tt = 4'b1101;
                4'd12: tt = 4'b0011;  4'd13: tt = 4'b1011;  4'd14: tt = 4'b0111;  default: tt = 4'b1111;
            endcase
            for (x = 0; x < 32; x = x + 1)
                gate32[x] = tt[{a[x], b[x]}];
        end
    endfunction

    // ------------------------------------------------------------------ control registers
    reg [4:0]       lx_q, ly_q;                 // load: column, row
    reg [C0*32-1:0] rowbuf_q;                   // load: one image row, channel c at [c*32 +: 32]
    reg [4:0]       fc_q;                       // flush: channel
    reg [1:0]       blk_q;                      // conv block 0..3
    reg [KW-1:0]    tp_q;                       // step within the block (trees PAR*tp_q + e)
    reg [5:0]       ti_q;                       // fetch row 0..S
    reg [2:0]       dr_q;                       // drain counter
    reg             hl_q;                       // head layer 0 / 1
    reg [NW-1:0]    hn_q;                       // head step (gates PAR*hn_q + e)
    reg [CNTW-1:0]  cnt_q [0:3];
    reg [1:0]       cls_q;                      // class of the next layer-2 results
    reg [NW-1:0]    cin_q;                      // steps counted in this class

    // block parameters
    reg [5:0]    s_w;                           // input width S
    reg [2:0]    ls_w;                          // log2(S)
    reg [KW-1:0] np_w;                          // steps K / PAR
    reg [AT-1:0] tb_w;
    always @(*) begin
        case (blk_q)
            2'd0:    begin s_w = 6'd32; ls_w = 3'd5; np_w = K1 / PAR; tb_w = 0;   end
            2'd1:    begin s_w = 6'd16; ls_w = 3'd4; np_w = K2 / PAR; tb_w = TB2; end
            2'd2:    begin s_w = 6'd8;  ls_w = 3'd3; np_w = K3 / PAR; tb_w = TB3; end
            default: begin s_w = 6'd4;  ls_w = 3'd2; np_w = K4 / PAR; tb_w = TB4; end
        endcase
    end

    wire in_fire   = (st_q == ST_LOAD) && in_valid;
    assign in_ready = (st_q == ST_LOAD);
    wire fetch     = (st_q == ST_CONV);
    wire last_row  = (ti_q == s_w);
    wire last_step = (tp_q == np_w - 1'b1);
    wire load_cur  = ((st_q == ST_PREP) && (dr_q == 3'd1)) || (fetch && last_row);
    wire head_rd   = (st_q == ST_HEAD) || (st_q == ST_HDRAIN);

    // ------------------------------------------------------------------ ROMs (ROM e -> engine e)
    // tree PAR*j + e of the network is word j of tree ROM e (block bases are multiples of PAR)
    wire [AT-1:0]  tr_g  = tb_w / PAR + tp_q + (fetch ? 1'b1 : 1'b0);
    wire [ATE-1:0] tr_a  = tr_g[ATE-1:0];
    wire [TW-1:0]  tr_q0, tr_q1;
    lgnp_rom #(.DW(TW), .AW(ATE), .DEPTH(NTE), .FILE(TREE0_FILE)) u_trees0 (
        .clk_sys(clk_sys), .addr(tr_a), .dout(tr_q0));
    wire [AH-1:0]  hd_g  = (hl_q ? HG1 / PAR : 0) + hn_q;
    wire [AHE-1:0] hd_a  = hd_g[AHE-1:0];
    wire [HW-1:0]  hd_q0, hd_q1;
    lgnp_rom #(.DW(HW), .AW(AHE), .DEPTH(NHE), .FILE(HEAD0_FILE)) u_head0 (
        .clk_sys(clk_sys), .addr(hd_a), .dout(hd_q0));
    generate
        if (PAR > 1) begin : g_rom1
            lgnp_rom #(.DW(TW), .AW(ATE), .DEPTH(NTE), .FILE(TREE1_FILE)) u_trees1 (
                .clk_sys(clk_sys), .addr(tr_a), .dout(tr_q1));
            lgnp_rom #(.DW(HW), .AW(AHE), .DEPTH(NHE), .FILE(HEAD1_FILE)) u_head1 (
                .clk_sys(clk_sys), .addr(hd_a), .dout(hd_q1));
        end else begin : g_rom1_none
            assign tr_q1 = {TW{1'b0}};
            assign hd_q1 = {HW{1'b0}};
        end
    endgenerate

    // ------------------------------------------------------------------ per-engine signals
    wire [15:0] rda_w [0:1];                    // conv read addresses (channel c0, c1)
    wire [15:0] rdb_w [0:1];
    wire        pwe_w [0:1];                    // pooled row write
    wire [15:0] pad_w [0:1];
    wire [15:0] pd_w  [0:1];
    wire [15:0] hra_w [0:1];                    // head read addresses
    wire [15:0] hrb_w [0:1];
    wire        hr_w  [0:1];                    // head gate result

    // ------------------------------------------------------------------ banks
    wire [C0-1:0] enc_w;
    lgnp_enc u_enc (.in_data(in_data), .enc(enc_w));
    wire [31:0] m0_qa0, m0_qb0, m0_qa1, m0_qb1;
    wire [15:0] m1_qa0, m1_qb0, m1_qa1, m1_qb1;
    wire [7:0]  m2_qa0, m2_qb0, m2_qa1, m2_qb1;
    wire [3:0]  m3_qa0, m3_qb0, m3_qa1, m3_qb1;
    wire [1:0]  m4_qa0, m4_qb0, m4_qa1, m4_qb1;
    wire        h1_qa0, h1_qb0, h1_qa1, h1_qb1;
    wire        flush = (st_q == ST_FLUSH);
    wire [15:0] fl_a  = ({11'd0, fc_q} << 5) + {11'd0, ly_q};
    wire        w1 = (blk_q == 2'd0), w2 = (blk_q == 2'd1), w3 = (blk_q == 2'd2), w4 = (blk_q == 2'd3);
    wire [15:0] m4ra0 = head_rd ? hra_w[0] : rda_w[0], m4rb0 = head_rd ? hrb_w[0] : rdb_w[0];
    wire [15:0] m4ra1 = head_rd ? hra_w[1] : rda_w[1], m4rb1 = head_rd ? hrb_w[1] : rdb_w[1];
    lgnp_bank #(.DW(32), .AW(A0), .DEPTH(C0 * 32), .NC(PAR)) u_m0 (.clk_sys(clk_sys),
        .we0(flush), .wa0(fl_a[A0-1:0]), .wd0(rowbuf_q[fc_q*32 +: 32]), .we1(1'b0), .wa1({A0{1'b0}}), .wd1(32'd0),
        .ra0(rda_w[0][A0-1:0]), .rb0(rdb_w[0][A0-1:0]), .ra1(rda_w[1][A0-1:0]), .rb1(rdb_w[1][A0-1:0]),
        .qa0(m0_qa0), .qb0(m0_qb0), .qa1(m0_qa1), .qb1(m0_qb1));
    lgnp_bank #(.DW(16), .AW(A1), .DEPTH(K1 * 16), .NC(PAR)) u_m1 (.clk_sys(clk_sys),
        .we0(w1 && pwe_w[0]), .wa0(pad_w[0][A1-1:0]), .wd0(pd_w[0]),
        .we1(w1 && pwe_w[1]), .wa1(pad_w[1][A1-1:0]), .wd1(pd_w[1]),
        .ra0(rda_w[0][A1-1:0]), .rb0(rdb_w[0][A1-1:0]), .ra1(rda_w[1][A1-1:0]), .rb1(rdb_w[1][A1-1:0]),
        .qa0(m1_qa0), .qb0(m1_qb0), .qa1(m1_qa1), .qb1(m1_qb1));
    lgnp_bank #(.DW(8), .AW(A2), .DEPTH(K2 * 8), .NC(PAR)) u_m2 (.clk_sys(clk_sys),
        .we0(w2 && pwe_w[0]), .wa0(pad_w[0][A2-1:0]), .wd0(pd_w[0][7:0]),
        .we1(w2 && pwe_w[1]), .wa1(pad_w[1][A2-1:0]), .wd1(pd_w[1][7:0]),
        .ra0(rda_w[0][A2-1:0]), .rb0(rdb_w[0][A2-1:0]), .ra1(rda_w[1][A2-1:0]), .rb1(rdb_w[1][A2-1:0]),
        .qa0(m2_qa0), .qb0(m2_qb0), .qa1(m2_qa1), .qb1(m2_qb1));
    lgnp_bank #(.DW(4), .AW(A3), .DEPTH(K3 * 4), .NC(PAR)) u_m3 (.clk_sys(clk_sys),
        .we0(w3 && pwe_w[0]), .wa0(pad_w[0][A3-1:0]), .wd0(pd_w[0][3:0]),
        .we1(w3 && pwe_w[1]), .wa1(pad_w[1][A3-1:0]), .wd1(pd_w[1][3:0]),
        .ra0(rda_w[0][A3-1:0]), .rb0(rdb_w[0][A3-1:0]), .ra1(rda_w[1][A3-1:0]), .rb1(rdb_w[1][A3-1:0]),
        .qa0(m3_qa0), .qb0(m3_qb0), .qa1(m3_qa1), .qb1(m3_qb1));
    lgnp_bank #(.DW(2), .AW(A4), .DEPTH(K4 * 2), .NC(PAR)) u_m4 (.clk_sys(clk_sys),
        .we0(w4 && pwe_w[0] && !head_rd), .wa0(pad_w[0][A4-1:0]), .wd0(pd_w[0][1:0]),
        .we1(w4 && pwe_w[1] && !head_rd), .wa1(pad_w[1][A4-1:0]), .wd1(pd_w[1][1:0]),
        .ra0(m4ra0[A4-1:0]), .rb0(m4rb0[A4-1:0]), .ra1(m4ra1[A4-1:0]), .rb1(m4rb1[A4-1:0]),
        .qa0(m4_qa0), .qb0(m4_qb0), .qa1(m4_qa1), .qb1(m4_qb1));

    // head pipeline (shared): stage 1 = ROM data valid, stage 2 = bank data valid
    reg          h_v1_q, h_v2_q, h_l1_q, h_l2_q;
    reg [NW-1:0] h_n1_q, h_n2_q;
    wire         h1_we = h_v2_q && !h_l2_q;
    wire [15:0]  h1_wa0 = {{(16-NW){1'b0}}, h_n2_q} * PAR;
    lgnp_bank #(.DW(1), .AW(AG), .DEPTH(HG1), .NC(PAR)) u_h1 (.clk_sys(clk_sys),
        .we0(h1_we), .wa0(h1_wa0[AG-1:0]), .wd0(hr_w[0]),
        .we1(h1_we && (PAR > 1)), .wa1(h1_wa0[AG-1:0] + 1'b1), .wd1(hr_w[1]),
        .ra0(hra_w[0][AG-1:0]), .rb0(hrb_w[0][AG-1:0]), .ra1(hra_w[1][AG-1:0]), .rb1(hrb_w[1][AG-1:0]),
        .qa0(h1_qa0), .qb0(h1_qb0), .qa1(h1_qa1), .qb1(h1_qb1));

    // ------------------------------------------------------------------ engines
    genvar e;
    generate
        for (e = 0; e < 2; e = e + 1) begin : g_eng
            if (e < PAR) begin : g_on
                reg [TW-1:0] cur_q;                         // word of the tree being fetched
                always @(posedge clk_sys)
                    if (load_cur) cur_q <= (e == 0) ? tr_q0 : tr_q1;
                wire [CW-1:0] c0_w = cur_q[CW-1:0];
                wire [CW-1:0] c1_w = cur_q[2*CW-1:CW];
                assign rda_w[e] = ({{(16-CW){1'b0}}, c0_w} << ls_w) + {10'd0, ti_q};
                assign rdb_w[e] = ({{(16-CW){1'b0}}, c1_w} << ls_w) + {10'd0, ti_q};

                // F -> D -> C -> G -> P registers
                reg          f_v_q, f_first_q, f_zero_q;
                reg [5:0]    f_ti_q;
                reg [KW-1:0] f_tk_q;
                reg [67:0]   f_d_q;
                reg [31:0]   ra_m1_q, ra_0_q, ra_p1_q, rb_m1_q, rb_0_q, rb_p1_q;
                reg          c_v_q;
                reg [5:0]    c_row_q;
                reg [KW-1:0] c_tk_q;
                reg [67:0]   c_d_q;
                reg          l_v_q;
                reg [5:0]    l_row_q;
                reg [KW-1:0] l_tk_q;
                reg [27:0]   l_op_q;
                reg [31:0]   l_leaf_q [0:7];
                reg          g_v_q;
                reg [5:0]    g_row_q;
                reg [KW-1:0] g_tk_q;
                reg [31:0]   g_out_q, g_prev_q;

                // input row: read data of this engine's copy of the input bank, zero-extended
                reg [31:0] in_da, in_db;
                always @(*) begin
                    case (blk_q)
                        2'd0:    begin in_da = (e == 0) ? m0_qa0 : m0_qa1;
                                       in_db = (e == 0) ? m0_qb0 : m0_qb1; end
                        2'd1:    begin in_da = {16'd0, (e == 0) ? m1_qa0 : m1_qa1};
                                       in_db = {16'd0, (e == 0) ? m1_qb0 : m1_qb1}; end
                        2'd2:    begin in_da = {24'd0, (e == 0) ? m2_qa0 : m2_qa1};
                                       in_db = {24'd0, (e == 0) ? m2_qb0 : m2_qb1}; end
                        default: begin in_da = {28'd0, (e == 0) ? m3_qa0 : m3_qa1};
                                       in_db = {28'd0, (e == 0) ? m3_qb0 : m3_qb1}; end
                    endcase
                end

                // C: leaves
                reg [31:0] leaf_w [0:7];
                integer j;
                always @(*) begin
                    for (j = 0; j < 8; j = j + 1) begin : leaves
                        reg [31:0] r;
                        case ({c_d_q[5*j], c_d_q[5*j+2 -: 2]})   // {sel, dy}
                            3'b000:  r = ra_m1_q;  3'b001: r = ra_0_q;  3'b010: r = ra_p1_q;
                            3'b100:  r = rb_m1_q;  3'b101: r = rb_0_q;  3'b110: r = rb_p1_q;
                            default: r = 32'd0;
                        endcase
                        case (c_d_q[5*j+4 -: 2])                 // dx: column x reads x + dx - 1
                            2'd0:    leaf_w[j] = r << 1;
                            2'd2:    leaf_w[j] = r >> 1;
                            default: leaf_w[j] = r;
                        endcase
                    end
                end

                // G: 7 gates
                wire [31:0] g1_0 = gate32(l_op_q[3:0],   l_leaf_q[0], l_leaf_q[1]);
                wire [31:0] g1_1 = gate32(l_op_q[7:4],   l_leaf_q[2], l_leaf_q[3]);
                wire [31:0] g1_2 = gate32(l_op_q[11:8],  l_leaf_q[4], l_leaf_q[5]);
                wire [31:0] g1_3 = gate32(l_op_q[15:12], l_leaf_q[6], l_leaf_q[7]);
                wire [31:0] g2_0 = gate32(l_op_q[19:16], g1_0, g1_1);
                wire [31:0] g2_1 = gate32(l_op_q[23:20], g1_2, g1_3);
                wire [31:0] root = gate32(l_op_q[27:24], g2_0, g2_1);

                // P: OR pooling of rows g_prev, g_out and of column pairs
                wire [31:0] pv = g_prev_q | g_out_q;
                reg  [15:0] pool_w;
                integer x;
                always @(*) begin
                    for (x = 0; x < 16; x = x + 1)
                        pool_w[x] = pv[2*x] | pv[2*x+1];
                end
                assign pwe_w[e] = g_v_q && g_row_q[0];
                assign pad_w[e] = ({{(16-KW){1'b0}}, g_tk_q} << (ls_w - 1'b1)) + {11'd0, g_row_q[5:1]};
                assign pd_w[e]  = pool_w;

                integer c;
                always @(posedge clk_sys) begin
                    f_v_q     <= fetch;
                    f_first_q <= (ti_q == 6'd0);
                    f_zero_q  <= last_row;
                    f_ti_q    <= ti_q;
                    f_tk_q    <= tp_q * PAR + e;
                    f_d_q     <= cur_q[TW-1:2*CW];
                    if (f_v_q) begin
                        ra_m1_q <= f_first_q ? 32'd0 : ra_0_q;
                        ra_0_q  <= f_first_q ? 32'd0 : ra_p1_q;
                        ra_p1_q <= f_zero_q  ? 32'd0 : in_da;
                        rb_m1_q <= f_first_q ? 32'd0 : rb_0_q;
                        rb_0_q  <= f_first_q ? 32'd0 : rb_p1_q;
                        rb_p1_q <= f_zero_q  ? 32'd0 : in_db;
                    end
                    c_v_q   <= f_v_q && !f_first_q;
                    c_row_q <= f_ti_q - 1'b1;
                    c_tk_q  <= f_tk_q;
                    c_d_q   <= f_d_q;
                    l_v_q   <= c_v_q;
                    l_row_q <= c_row_q;
                    l_tk_q  <= c_tk_q;
                    l_op_q  <= c_d_q[67:40];
                    for (c = 0; c < 8; c = c + 1)
                        l_leaf_q[c] <= leaf_w[c];
                    g_v_q   <= l_v_q;
                    g_row_q <= l_row_q;
                    g_tk_q  <= l_tk_q;
                    g_out_q <= root;
                    if (g_v_q && !g_row_q[0]) g_prev_q <= g_out_q;
                    if (rst) begin
                        f_v_q <= 1'b0;
                        c_v_q <= 1'b0;
                        l_v_q <= 1'b0;
                        g_v_q <= 1'b0;
                    end
                end

                // head lane e: gate PAR*hn + e
                wire [HW-1:0] hq = (e == 0) ? hd_q0 : hd_q1;
                wire [AW-1:0] ha = hq[AW-1:0];
                wire [AW-1:0] hb = hq[2*AW-1:AW];
                reg           h_ca_q, h_cb_q;
                reg [3:0]     h_op_q;
                always @(posedge clk_sys) begin
                    h_ca_q <= ha[0];
                    h_cb_q <= hb[0];
                    h_op_q <= hq[2*AW+3:2*AW];
                end
                // layer 1: M4 word = locator >> 1, column = locator[0]; layer 2: H1 bit index
                assign hra_w[e] = h_l1_q ? {{(16-AW){1'b0}}, ha} : {{(17-AW){1'b0}}, ha[AW-1:1]};
                assign hrb_w[e] = h_l1_q ? {{(16-AW){1'b0}}, hb} : {{(17-AW){1'b0}}, hb[AW-1:1]};
                wire [1:0] m4a = (e == 0) ? m4_qa0 : m4_qa1;
                wire [1:0] m4b = (e == 0) ? m4_qb0 : m4_qb1;
                wire hva = h_l2_q ? ((e == 0) ? h1_qa0 : h1_qa1) : (h_ca_q ? m4a[1] : m4a[0]);
                wire hvb = h_l2_q ? ((e == 0) ? h1_qb0 : h1_qb1) : (h_cb_q ? m4b[1] : m4b[0]);
                wire [31:0] hres = gate32(h_op_q, {31'd0, hva}, {31'd0, hvb});
                assign hr_w[e] = hres[0];
            end else begin : g_off
                assign rda_w[e] = 16'd0;
                assign rdb_w[e] = 16'd0;
                assign pwe_w[e] = 1'b0;
                assign pad_w[e] = 16'd0;
                assign pd_w[e]  = 16'd0;
                assign hra_w[e] = 16'd0;
                assign hrb_w[e] = 16'd0;
                assign hr_w[e]  = 1'b0;
            end
        end
    endgenerate

    // ------------------------------------------------------------------ sequential control
    wire [1:0] hsum = {1'b0, hr_w[0]} + {1'b0, (PAR > 1) ? hr_w[1] : 1'b0};
    integer c;
    always @(posedge clk_sys) begin
        if (in_fire)
            for (c = 0; c < C0; c = c + 1)
                rowbuf_q[c*32 + lx_q] <= enc_w[c];
        h_v1_q <= (st_q == ST_HEAD);
        h_l1_q <= hl_q;
        h_n1_q <= hn_q;
        h_v2_q <= h_v1_q;
        h_l2_q <= h_l1_q;
        h_n2_q <= h_n1_q;
        if (rst) begin
            st_q   <= ST_LOAD;
            lx_q   <= 5'd0;
            ly_q   <= 5'd0;
            fc_q   <= 5'd0;
            blk_q  <= 2'd0;
            tp_q   <= {KW{1'b0}};
            ti_q   <= 6'd0;
            dr_q   <= 3'd0;
            hl_q   <= 1'b0;
            hn_q   <= {NW{1'b0}};
            cls_q  <= 2'd0;
            cin_q  <= {NW{1'b0}};
            for (c = 0; c < 4; c = c + 1) cnt_q[c] <= {CNTW{1'b0}};
            h_v1_q <= 1'b0;
            h_v2_q <= 1'b0;
        end else begin
            // layer-2 results -> class counts (G / PAR steps per class)
            if (h_v2_q && h_l2_q) begin
                cnt_q[cls_q] <= cnt_q[cls_q] + hsum;
                if (cin_q == G / PAR - 1) begin
                    cin_q <= {NW{1'b0}};
                    cls_q <= cls_q + 1'b1;
                end else begin
                    cin_q <= cin_q + 1'b1;
                end
            end
            case (st_q)
                ST_LOAD: if (in_fire) begin
                    lx_q <= lx_q + 1'b1;
                    if (lx_q == 5'd31) begin
                        fc_q <= 5'd0;
                        st_q <= ST_FLUSH;
                    end
                end
                ST_FLUSH: begin                             // C0 words of row ly_q into M0
                    if (fc_q == C0 - 1) begin
                        ly_q <= ly_q + 1'b1;
                        if (ly_q == 5'd31) begin
                            blk_q <= 2'd0;
                            tp_q  <= {KW{1'b0}};
                            st_q  <= ST_PREP;
                        end else begin
                            st_q <= ST_LOAD;
                        end
                    end else begin
                        fc_q <= fc_q + 1'b1;
                    end
                end
                ST_PREP: begin                              // words of the first trees of the block
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd1) begin
                        ti_q <= 6'd0;
                        dr_q <= 3'd0;
                        st_q <= ST_CONV;
                    end
                end
                ST_CONV: begin
                    if (last_row) begin
                        ti_q <= 6'd0;
                        if (last_step) begin
                            dr_q <= 3'd0;
                            st_q <= ST_DRAIN;
                        end else begin
                            tp_q <= tp_q + 1'b1;
                        end
                    end else begin
                        ti_q <= ti_q + 1'b1;
                    end
                end
                ST_DRAIN: begin                             // last rows through D, C, G, P
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd5) begin
                        dr_q <= 3'd0;
                        tp_q <= {KW{1'b0}};
                        if (blk_q == 2'd3) begin
                            hl_q <= 1'b0;
                            hn_q <= {NW{1'b0}};
                            st_q <= ST_HEAD;
                        end else begin
                            blk_q <= blk_q + 1'b1;
                            st_q  <= ST_PREP;
                        end
                    end
                end
                ST_HEAD: begin                              // PAR head gates per cycle
                    if (hn_q == (hl_q ? HG2 / PAR - 1 : HG1 / PAR - 1)) begin
                        hn_q <= {NW{1'b0}};
                        dr_q <= 3'd0;
                        st_q <= ST_HDRAIN;
                    end else begin
                        hn_q <= hn_q + 1'b1;
                    end
                end
                ST_HDRAIN: begin
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd3) begin
                        dr_q <= 3'd0;
                        if (hl_q) begin
                            st_q <= ST_OUT;
                        end else begin
                            hl_q <= 1'b1;
                            st_q <= ST_HEAD;
                        end
                    end
                end
                default: if (out_ready) begin               // ST_OUT
                    for (c = 0; c < 4; c = c + 1) cnt_q[c] <= {CNTW{1'b0}};
                    cls_q <= 2'd0;
                    cin_q <= {NW{1'b0}};
                    lx_q  <= 5'd0;
                    ly_q  <= 5'd0;
                    blk_q <= 2'd0;
                    st_q  <= ST_LOAD;
                end
            endcase
        end
    end

    // ------------------------------------------------------------------ result
    wire [CNTW-1:0] n0 = cnt_q[0], n1 = cnt_q[1], n2 = cnt_q[2], n3 = cnt_q[3];
    wire [1:0]      b01  = (n1 > n0) ? 2'd1 : 2'd0;
    wire [CNTW-1:0] v01  = (n1 > n0) ? n1 : n0;
    wire [1:0]      b012 = (n2 > v01) ? 2'd2 : b01;
    wire [CNTW-1:0] v012 = (n2 > v01) ? n2 : v01;
    assign out_label = (n3 > v012) ? 2'd3 : b012;
    assign out_valid = (st_q == ST_OUT);
    assign out_count = {n3, n2, n1, n0};
endmodule
