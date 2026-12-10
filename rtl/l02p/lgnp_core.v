// L02-P: BRAM-programmed convolutional logic gate network core (padded 4-block networks of
// python/l02_lgn.py --pad). Same ports as the hardwired rtl/l02/lgn_core.v.
// The network is data, not logic: tree wiring and gates in lgnp_tree.mem, head gates in
// lgnp_head.mem, sizes in lgnp_cfg.vh, thresholds in lgnp_enc.v (python/l02p_pack.py writes all
// four). Bit-exact with python/l02_golden.py.
//
// Feature maps are bit rows: word (channel c, row r) of memory Mb holds the pixels of that row,
// bit x = column x. M0 = thermometer bits of the image (32 x 32), M1..M4 = pooled outputs of
// blocks 1..4 (16, 8, 4, 2 pixels wide). A tree is evaluated on a whole row per cycle:
//   F  read row i of its two input channels (ports A and B of the input memory)
//   D  shift them into 3-row registers (rows i-2, i-1, i; zero above and below the image)
//   C  8 leaves = one of the 6 rows shifted by -1, 0 or +1 column (zero padding at the sides)
//   G  7 gates on all columns at once -> conv row i-1
//   P  rows 2j and 2j+1 OR-pooled, column pairs OR-ed -> output word (tree, j)
// One tree takes S + 1 cycles (S = input width); the next tree's word is read meanwhile.
// Head: one gate per cycle, layer 1 reads two bits of M4, layer 2 two bits of the layer-1
// outputs and adds its output to the count of its class (G gates per class, in order).
// Cycles per image: 1,024 pixels + 32 x C0 row writes, sum K x (S + 1), HG1 + HG2, plus a few
// cycles of pipeline drain per block. out_label = first class with the largest count.
`ifndef LGNP_TREE_FILE
`define LGNP_TREE_FILE "lgnp_tree.mem"
`endif
`ifndef LGNP_HEAD_FILE
`define LGNP_HEAD_FILE "lgnp_head.mem"
`endif
module lgnp_core #(
    parameter TREE_FILE = `LGNP_TREE_FILE,          // Vivado: read_mem the files, names are enough
    parameter HEAD_FILE = `LGNP_HEAD_FILE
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

    // ------------------------------------------------------------------ memories
    wire [C0-1:0] enc_w;
    lgnp_enc u_enc (.in_data(in_data), .enc(enc_w));

    reg           m0_we;  reg [A0-1:0] m0_aa, m0_ab;  reg [31:0] m0_din;  wire [31:0] m0_da, m0_db;
    reg           m1_we;  reg [A1-1:0] m1_aa, m1_ab;  reg [15:0] m1_din;  wire [15:0] m1_da, m1_db;
    reg           m2_we;  reg [A2-1:0] m2_aa, m2_ab;  reg [7:0]  m2_din;  wire [7:0]  m2_da, m2_db;
    reg           m3_we;  reg [A3-1:0] m3_aa, m3_ab;  reg [3:0]  m3_din;  wire [3:0]  m3_da, m3_db;
    reg           m4_we;  reg [A4-1:0] m4_aa, m4_ab;  reg [1:0]  m4_din;  wire [1:0]  m4_da, m4_db;
    reg           h1_we;  reg [AG-1:0] h1_aa, h1_ab;  reg        h1_din;  wire       h1_da, h1_db;
    lgnp_ram #(.DW(32), .AW(A0), .DEPTH(C0 * 32)) u_m0 (.clk_sys(clk_sys), .we_a(m0_we), .addr_a(m0_aa),
        .din_a(m0_din), .dout_a(m0_da), .addr_b(m0_ab), .dout_b(m0_db));
    lgnp_ram #(.DW(16), .AW(A1), .DEPTH(K1 * 16)) u_m1 (.clk_sys(clk_sys), .we_a(m1_we), .addr_a(m1_aa),
        .din_a(m1_din), .dout_a(m1_da), .addr_b(m1_ab), .dout_b(m1_db));
    lgnp_ram #(.DW(8), .AW(A2), .DEPTH(K2 * 8)) u_m2 (.clk_sys(clk_sys), .we_a(m2_we), .addr_a(m2_aa),
        .din_a(m2_din), .dout_a(m2_da), .addr_b(m2_ab), .dout_b(m2_db));
    lgnp_ram #(.DW(4), .AW(A3), .DEPTH(K3 * 4)) u_m3 (.clk_sys(clk_sys), .we_a(m3_we), .addr_a(m3_aa),
        .din_a(m3_din), .dout_a(m3_da), .addr_b(m3_ab), .dout_b(m3_db));
    lgnp_ram #(.DW(2), .AW(A4), .DEPTH(K4 * 2)) u_m4 (.clk_sys(clk_sys), .we_a(m4_we), .addr_a(m4_aa),
        .din_a(m4_din), .dout_a(m4_da), .addr_b(m4_ab), .dout_b(m4_db));
    lgnp_ram #(.DW(1), .AW(AG), .DEPTH(HG1)) u_h1 (.clk_sys(clk_sys), .we_a(h1_we), .addr_a(h1_aa),
        .din_a(h1_din), .dout_a(h1_da), .addr_b(h1_ab), .dout_b(h1_db));

    reg  [AT-1:0] tr_addr;
    wire [TW-1:0] tr_dout;
    lgnp_rom #(.DW(TW), .AW(AT), .DEPTH(NT), .FILE(TREE_FILE)) u_trees (
        .clk_sys(clk_sys), .addr(tr_addr), .dout(tr_dout));
    reg  [AH-1:0] hd_addr;
    wire [HW-1:0] hd_dout;
    lgnp_rom #(.DW(HW), .AW(AH), .DEPTH(HG1 + HG2), .FILE(HEAD_FILE)) u_head (
        .clk_sys(clk_sys), .addr(hd_addr), .dout(hd_dout));

    // ------------------------------------------------------------------ control registers
    reg [4:0]      lx_q, ly_q;                  // load: column, row
    reg [C0*32-1:0] rowbuf_q;                   // load: one image row, channel c at [c*32 +: 32]
    reg [4:0]      fc_q;                        // flush: channel
    reg [1:0]      blk_q;                       // conv block 0..3
    reg [KW-1:0]   tk_q;                        // tree within the block
    reg [5:0]      ti_q;                        // fetch row 0..S
    reg [TW-1:0]   cur_q;                       // word of the tree being fetched
    reg [2:0]      dr_q;                        // drain counter
    reg            hl_q;                        // head layer 0 / 1
    reg [NW-1:0]   hn_q;                        // head gate
    reg [CNTW-1:0] cnt_q [0:3];
    reg [1:0]      cls_q;                       // class of the next layer-2 result
    reg [NW-1:0]   cin_q;                       // results counted in this class

    // block parameters
    reg [5:0]      s_w;                         // input width S
    reg [2:0]      ls_w;                        // log2(S)
    reg [KW-1:0]   k_w;
    reg [AT-1:0]   tb_w;
    always @(*) begin
        case (blk_q)
            2'd0:    begin s_w = 6'd32; ls_w = 3'd5; k_w = K1; tb_w = 0;   end
            2'd1:    begin s_w = 6'd16; ls_w = 3'd4; k_w = K2; tb_w = TB2; end
            2'd2:    begin s_w = 6'd8;  ls_w = 3'd3; k_w = K3; tb_w = TB3; end
            default: begin s_w = 6'd4;  ls_w = 3'd2; k_w = K4; tb_w = TB4; end
        endcase
    end

    wire          in_fire  = (st_q == ST_LOAD) && in_valid;
    assign        in_ready = (st_q == ST_LOAD);
    wire          fetch    = (st_q == ST_CONV);
    wire          last_row = (ti_q == s_w);
    wire          last_tree = (tk_q == k_w - 1'b1);
    wire [CW-1:0] c0_w     = cur_q[CW-1:0];
    wire [CW-1:0] c1_w     = cur_q[2*CW-1:CW];
    wire [15:0]   rd_a     = ({{(16-CW){1'b0}}, c0_w} << ls_w) + {10'd0, ti_q};
    wire [15:0]   rd_b     = ({{(16-CW){1'b0}}, c1_w} << ls_w) + {10'd0, ti_q};

    // ------------------------------------------------------------------ conv pipeline registers
    reg          f_v_q, f_first_q, f_zero_q;          // F -> D
    reg [5:0]    f_ti_q;
    reg [KW-1:0] f_tk_q;
    reg [67:0]   f_d_q;                           // leaves + ops of the fetched tree
    reg [31:0]   ra_m1_q, ra_0_q, ra_p1_q, rb_m1_q, rb_0_q, rb_p1_q;   // D: rows i-2, i-1, i of c0, c1
    reg          c_v_q;                           // D -> C
    reg [5:0]    c_row_q;
    reg [KW-1:0] c_tk_q;
    reg [67:0]   c_d_q;
    reg          l_v_q;                           // C -> G
    reg [5:0]    l_row_q;
    reg [KW-1:0] l_tk_q;
    reg [27:0]   l_op_q;
    reg [31:0]   l_leaf_q [0:7];
    reg          g_v_q;                           // G -> P
    reg [5:0]    g_row_q;
    reg [KW-1:0] g_tk_q;
    reg [31:0]   g_out_q, g_prev_q;

    // input row of the block: read data of the input memory, zero-extended to 32 bits
    reg [31:0] in_da, in_db;
    always @(*) begin
        case (blk_q)
            2'd0:    begin in_da = m0_da;            in_db = m0_db;            end
            2'd1:    begin in_da = {16'd0, m1_da};   in_db = {16'd0, m1_db};   end
            2'd2:    begin in_da = {24'd0, m2_da};   in_db = {24'd0, m2_db};   end
            default: begin in_da = {28'd0, m3_da};   in_db = {28'd0, m3_db};   end
        endcase
    end

    // C: leaves
    reg [31:0] leaf_w [0:7];
    integer j;
    always @(*) begin
        for (j = 0; j < 8; j = j + 1) begin : leaves
            reg [31:0] r;
            case ({c_d_q[5*j], c_d_q[5*j+2 -: 2]})            // {sel, dy}
                3'b000:  r = ra_m1_q;  3'b001: r = ra_0_q;  3'b010: r = ra_p1_q;
                3'b100:  r = rb_m1_q;  3'b101: r = rb_0_q;  3'b110: r = rb_p1_q;
                default: r = 32'd0;
            endcase
            case (c_d_q[5*j+4 -: 2])                        // dx: column x reads x + dx - 1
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

    // P: OR pooling of rows g_prev_q, g_out_q and of column pairs
    wire [31:0] pv = g_prev_q | g_out_q;
    reg  [15:0] pool_w;
    integer x;
    always @(*) begin
        for (x = 0; x < 16; x = x + 1)
            pool_w[x] = pv[2*x] | pv[2*x+1];
    end
    wire        p_we   = g_v_q && g_row_q[0];
    wire [15:0] p_addr = ({{(16-KW){1'b0}}, g_tk_q} << (ls_w - 1'b1)) + {11'd0, g_row_q[5:1]};

    // ------------------------------------------------------------------ head pipeline
    reg          h_v1_q, h_v2_q;                    // ROM data valid, memory data valid
    reg          h_l1_q, h_l2_q;                    // layer of the gate in that stage
    reg [NW-1:0] h_n1_q, h_n2_q;
    reg          h_ca_q, h_cb_q;                    // layer 1: column bit of a, b
    reg [3:0]    h_op_q;
    wire [AW-1:0] hd_a  = hd_dout[AW-1:0];
    wire [AW-1:0] hd_b  = hd_dout[2*AW-1:AW];
    wire [3:0]    hd_op = hd_dout[2*AW+3:2*AW];
    wire          hva   = h_l2_q ? h1_da : (h_ca_q ? m4_da[1] : m4_da[0]);
    wire          hvb   = h_l2_q ? h1_db : (h_cb_q ? m4_db[1] : m4_db[0]);
    wire [31:0]   hres  = gate32(h_op_q, {31'd0, hva}, {31'd0, hvb});

    // ------------------------------------------------------------------ memory ports
    always @(*) begin
        m0_we = 1'b0; m0_aa = rd_a[A0-1:0]; m0_ab = rd_b[A0-1:0]; m0_din = rowbuf_q[fc_q*32 +: 32];
        m1_we = 1'b0; m1_aa = rd_a[A1-1:0]; m1_ab = rd_b[A1-1:0]; m1_din = pool_w;
        m2_we = 1'b0; m2_aa = rd_a[A2-1:0]; m2_ab = rd_b[A2-1:0]; m2_din = pool_w[7:0];
        m3_we = 1'b0; m3_aa = rd_a[A3-1:0]; m3_ab = rd_b[A3-1:0]; m3_din = pool_w[3:0];
        m4_we = 1'b0; m4_aa = rd_a[A4-1:0]; m4_ab = rd_b[A4-1:0]; m4_din = pool_w[1:0];
        h1_we = 1'b0; h1_aa = hd_a[AG-1:0]; h1_ab = hd_b[AG-1:0]; h1_din = hres[0];
        if (st_q == ST_FLUSH) begin
            m0_we = 1'b1;
            m0_aa = ({{(A0-5){1'b0}}, fc_q} << 5) + {{(A0-5){1'b0}}, ly_q};
        end
        case (blk_q)                                      // pooled rows of the current block
            2'd0:    begin m1_we = p_we; m1_aa = p_addr[A1-1:0]; end
            2'd1:    begin m2_we = p_we; m2_aa = p_addr[A2-1:0]; end
            2'd2:    begin m3_we = p_we; m3_aa = p_addr[A3-1:0]; end
            default: begin m4_we = p_we; m4_aa = p_addr[A4-1:0]; end
        endcase
        if (st_q == ST_HEAD || st_q == ST_HDRAIN) begin   // layer 1: M4 bits; layer 2: layer-1 bits
            m4_we = 1'b0;
            m4_aa = hd_a[A4:1];
            m4_ab = hd_b[A4:1];
            h1_we = h_v2_q && !h_l2_q;
            if (h_v2_q && !h_l2_q) h1_aa = h_n2_q[AG-1:0];
        end
        tr_addr = tb_w + tk_q + ((st_q == ST_CONV) ? 1'b1 : 1'b0);
        hd_addr = hl_q ? (HG1 + hn_q) : hn_q;
    end

    // ------------------------------------------------------------------ sequential
    integer c;
    always @(posedge clk_sys) begin
        // load: image row into rowbuf
        if (in_fire)
            for (c = 0; c < C0; c = c + 1)
                rowbuf_q[c*32 + lx_q] <= enc_w[c];
        // conv F -> D
        f_v_q     <= fetch;
        f_first_q <= (ti_q == 6'd0);
        f_zero_q  <= last_row;
        f_ti_q    <= ti_q;
        f_tk_q    <= tk_q;
        f_d_q     <= cur_q[TW-1:2*CW];
        // D: row registers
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
        // C -> G
        l_v_q   <= c_v_q;
        l_row_q <= c_row_q;
        l_tk_q  <= c_tk_q;
        l_op_q  <= c_d_q[67:40];
        for (c = 0; c < 8; c = c + 1)
            l_leaf_q[c] <= leaf_w[c];
        // G -> P
        g_v_q   <= l_v_q;
        g_row_q <= l_row_q;
        g_tk_q  <= l_tk_q;
        g_out_q <= root;
        if (g_v_q && !g_row_q[0]) g_prev_q <= g_out_q;
        // head pipeline
        h_v1_q <= (st_q == ST_HEAD);
        h_l1_q <= hl_q;
        h_n1_q <= hn_q;
        h_v2_q <= h_v1_q;
        h_l2_q <= h_l1_q;
        h_n2_q <= h_n1_q;
        h_ca_q <= hd_a[0];
        h_cb_q <= hd_b[0];
        h_op_q <= hd_op;
        if (rst) begin
            st_q  <= ST_LOAD;
            lx_q  <= 5'd0;
            ly_q  <= 5'd0;
            fc_q  <= 5'd0;
            blk_q <= 2'd0;
            tk_q  <= {KW{1'b0}};
            ti_q  <= 6'd0;
            dr_q  <= 3'd0;
            hl_q  <= 1'b0;
            hn_q  <= {NW{1'b0}};
            cls_q <= 2'd0;
            cin_q <= {NW{1'b0}};
            for (c = 0; c < 4; c = c + 1) cnt_q[c] <= {CNTW{1'b0}};
            f_v_q   <= 1'b0;
            c_v_q   <= 1'b0;
            l_v_q   <= 1'b0;
            g_v_q   <= 1'b0;
            h_v1_q  <= 1'b0;
            h_v2_q  <= 1'b0;
        end else begin
            // layer-2 results -> class counts
            if (h_v2_q && h_l2_q) begin
                cnt_q[cls_q] <= cnt_q[cls_q] + hres[0];
                if (cin_q == G - 1) begin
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
                            tk_q  <= {KW{1'b0}};
                            st_q  <= ST_PREP;
                        end else begin
                            st_q <= ST_LOAD;
                        end
                    end else begin
                        fc_q <= fc_q + 1'b1;
                    end
                end
                ST_PREP: begin                              // word of tree 0 of the block
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd1) begin
                        cur_q <= tr_dout;
                        ti_q  <= 6'd0;
                        dr_q  <= 3'd0;
                        st_q  <= ST_CONV;
                    end
                end
                ST_CONV: begin
                    if (last_row) begin
                        ti_q  <= 6'd0;
                        cur_q <= tr_dout;                   // next tree (read during this one)
                        if (last_tree) begin
                            dr_q <= 3'd0;
                            st_q <= ST_DRAIN;
                        end else begin
                            tk_q <= tk_q + 1'b1;
                        end
                    end else begin
                        ti_q <= ti_q + 1'b1;
                    end
                end
                ST_DRAIN: begin                             // last rows through D, C, G, P
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd5) begin
                        dr_q <= 3'd0;
                        tk_q <= {KW{1'b0}};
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
                ST_HEAD: begin                              // one head gate per cycle
                    if (hn_q == (hl_q ? HG2 - 1 : HG1 - 1)) begin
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
    wire [1:0]      b01 = (n1 > n0) ? 2'd1 : 2'd0;
    wire [CNTW-1:0] v01 = (n1 > n0) ? n1 : n0;
    wire [1:0]      b012 = (n2 > v01) ? 2'd2 : b01;
    wire [CNTW-1:0] v012 = (n2 > v01) ? n2 : v01;
    assign out_label = (n3 > v012) ? 2'd3 : b012;
    assign out_valid = (st_q == ST_OUT);
    assign out_count = {n3, n2, n1, n0};
endmodule
