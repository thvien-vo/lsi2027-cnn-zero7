// L02-P Hash-Wire 2-Model Sequential Ensemble Core (k=256, 3-layer head, PAR=1, Ping-Pong RAM).
// Exact drop-in replacement for lgnp_core inside top_logic_l02.v (ZERO changes to SPI/top_zero7).
//
// Architecture highlights for XC7S25 (45 BRAM, 0 DSP, 100 MHz):
//   1. Shared dual YCoCg-R encoder (lgnp_enc2) writes Model 0 m0 -> u_ping and Model 1 m0 -> u_m0_1.
//   2. Unified Ping-Pong feature/head buffer: TWO 2048x32b TDP banks (u_ping + u_pong = 4 BRAM)
//      replace all 7 intermediate layer memories (m0_0, m1, m2, m3, m4, h1, h2) with zero stalls.
//   3. Runs Model 0 (mdl_q=0) then Model 1 (mdl_q=1) sequentially on the single PAR=1 logic engine,
//      summing exact integer GroupSum counts across both models into cnt_q[0..3] (13-bit, max 4096).
`ifndef ENS2_TREE_B0
`ifdef SYNTHESIS
`define ENS2_TREE_B0 "tree_b0.mem"
`define ENS2_TREE_B1 "tree_b1.mem"
`define ENS2_TREE_B2 "tree_b2.mem"
`define ENS2_TREE_B3 "tree_b3.mem"
`define ENS2_HEAD_B0 "head_b0.mem"
`define ENS2_HEAD_B1 "head_b1.mem"
`define ENS2_HEAD_B2 "head_b2.mem"
`else
`define ENS2_TREE_B0 "mem/tree_b0.mem"
`define ENS2_TREE_B1 "mem/tree_b1.mem"
`define ENS2_TREE_B2 "mem/tree_b2.mem"
`define ENS2_TREE_B3 "mem/tree_b3.mem"
`define ENS2_HEAD_B0 "mem/head_b0.mem"
`define ENS2_HEAD_B1 "mem/head_b1.mem"
`define ENS2_HEAD_B2 "mem/head_b2.mem"
`endif
`endif

module lgnp_core #(
    parameter TREE_B0 = `ENS2_TREE_B0,
    parameter TREE_B1 = `ENS2_TREE_B1,
    parameter TREE_B2 = `ENS2_TREE_B2,
    parameter TREE_B3 = `ENS2_TREE_B3,
    parameter HEAD_B0 = `ENS2_HEAD_B0,
    parameter HEAD_B1 = `ENS2_HEAD_B1,
    parameter HEAD_B2 = `ENS2_HEAD_B2
) (
    clk_sys, rst, in_valid, in_ready, in_data, out_valid, out_ready, out_label, out_count
);
`include "lgnp_cfg.vh"
    localparam KW = 14;  // fits K4 = 8192
    localparam NW = 16;  // fits HG1 = 32768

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
    reg             mdl_q;          // 0 = Model 0, 1 = Model 1
    reg [4:0]       lx_q, ly_q;
    reg [C0*32-1:0] rowbuf0_q, rowbuf1_q;
    reg [4:0]       fc_q;
    reg [1:0]       blk_q;
    reg [KW-1:0]    tp_q;
    reg [5:0]       ti_q;
    reg [2:0]       dr_q;
    reg [1:0]       hl_q;           // head layer 0 / 1 / 2
    reg [NW-1:0]    hn_q;
    reg [CNTW-1:0]  cnt_q [0:3];
    reg [1:0]       cls_q;
    reg [NW-1:0]    cin_q;
    reg [31:0]      wpack_q;        // sequential 32-bit word packer for ping-pong BRAM writes

    // block parameters & per-model seeds
    reg [5:0]    s_w;
    reg [2:0]    ls_w;
    reg [KW-1:0] np_w;
    reg [14:0]   tb_w;
    reg [15:0]   cseed_w;
    always @(*) begin
        case (blk_q)
            2'd0:    begin s_w = 6'd32; ls_w = 3'd5; np_w = K1; tb_w = 15'd0;    cseed_w = mdl_q ? SEED_M1_C0 : SEED_M0_C0; end
            2'd1:    begin s_w = 6'd16; ls_w = 3'd4; np_w = K2; tb_w = TB2;      cseed_w = mdl_q ? SEED_M1_C1 : SEED_M0_C1; end
            2'd2:    begin s_w = 6'd8;  ls_w = 3'd3; np_w = K3; tb_w = TB3;      cseed_w = mdl_q ? SEED_M1_C2 : SEED_M0_C2; end
            default: begin s_w = 6'd4;  ls_w = 3'd2; np_w = K4; tb_w = TB4;      cseed_w = mdl_q ? SEED_M1_C3 : SEED_M0_C3; end
        endcase
    end

    reg [16:0]   hbase_w;
    reg [NW-1:0] hlast_w;
    reg [15:0]   hseed_w;
    always @(*) begin
        case (hl_q)
            2'd0:    begin hbase_w = 17'd0;         hlast_w = HG1 - 1; hseed_w = mdl_q ? SEED_M1_H0 : SEED_M0_H0; end
            2'd1:    begin hbase_w = HG1;           hlast_w = HG2 - 1; hseed_w = mdl_q ? SEED_M1_H1 : SEED_M0_H1; end
            default: begin hbase_w = HG1 + HG2;     hlast_w = HG3 - 1; hseed_w = mdl_q ? SEED_M1_H2 : SEED_M0_H2; end
        endcase
    end

    wire in_fire   = (st_q == ST_LOAD) && in_valid;
    assign in_ready = (st_q == ST_LOAD);
    wire flush     = (st_q == ST_FLUSH);
    wire fetch     = (st_q == ST_CONV);
    wire last_row  = (ti_q == s_w);
    wire last_step = (tp_q == np_w - 1'b1);
    wire load_cur  = ((st_q == ST_PREP) && (dr_q == 3'd3)) || (fetch && last_row);
    wire head_rd   = (st_q == ST_HEAD) || (st_q == ST_HDRAIN);

    // ------------------------------------------------------------------ single-port op ROMs (both models)
    wire [14:0]   nt_off  = mdl_q ? 15'd13568 : 15'd0;
    wire [KW-1:0] next_tp = tp_q + (fetch ? 1'b1 : 1'b0);
    wire [14:0]   tr_addr = nt_off + tb_w + {1'b0, next_tp};
    wire [27:0]   tr_q;
    lgnp_ens2_tree_rom #(
        .B0_FILE(TREE_B0), .B1_FILE(TREE_B1), .B2_FILE(TREE_B2), .B3_FILE(TREE_B3)
    ) u_trees (.clk_sys(clk_sys), .addr(tr_addr), .dout(tr_q));

    wire [16:0]   nh_off  = mdl_q ? 17'd57344 : 17'd0;
    wire [16:0]   hd_addr = nh_off + hbase_w + {1'b0, hn_q};
    wire [3:0]    hd_q;
    lgnp_ens2_head_rom #(
        .B0_FILE(HEAD_B0), .B1_FILE(HEAD_B1), .B2_FILE(HEAD_B2)
    ) u_head (.clk_sys(clk_sys), .addr(hd_addr), .dout(hd_q));

    // ------------------------------------------------------------------ dual encoder
    wire [C0-1:0] enc0_w, enc1_w;
    lgnp_enc2 u_enc (.in_data(in_data), .enc0(enc0_w), .enc1(enc1_w));

    // ------------------------------------------------------------------ PAR=1 wire generators
    wire [11:0] tw_c0_q, tw_c1_q;
    wire [39:0] tw_lv_q;
    lgnp_tree_wire u_tw (
        .clk_sys(clk_sys), .blk(blk_q), .tree_idx(next_tp[12:0]), .seed(cseed_w),
        .c0_out(tw_c0_q), .c1_out(tw_c1_q), .leaves_out(tw_lv_q)
    );

    reg [11:0] cur_c0_q, cur_c1_q;
    reg [39:0] cur_lv_q;
    reg [27:0] cur_op_q;
    always @(posedge clk_sys) begin
        if (load_cur) begin
            cur_c0_q <= tw_c0_q;
            cur_c1_q <= tw_c1_q;
            cur_lv_q <= tw_lv_q;
            cur_op_q <= tr_q;
        end
    end

    wire [15:0] rda_w = ({4'd0, cur_c0_q} << ls_w) + {10'd0, ti_q};
    wire [15:0] rdb_w = ({4'd0, cur_c1_q} << ls_w) + {10'd0, ti_q};

    // Head wire generator + pipeline metadata
    reg          h_v1_q, h_v2_q;
    reg [1:0]    h_l1_q, h_l2_q;
    reg [NW-1:0] h_n1_q, h_n2_q;

    wire [14:0] ha_gen_w, hb_gen_w;
    lgnp_head_wire u_hw (
        .hl(hl_q), .gate_idx(hn_q[14:0]), .seed(hseed_w),
        .a_out(ha_gen_w), .b_out(hb_gen_w)
    );
    reg [14:0] ha_q, hb_q;
    reg [3:0]  h_op_q;
    always @(posedge clk_sys) begin
        ha_q   <= ha_gen_w;
        hb_q   <= hb_gen_w;
        h_op_q <= hd_q;
    end

    // ------------------------------------------------------------------ conv pipeline (forward decls for writes)
    wire        pwe_w;
    wire [15:0] pad_w;
    wire [15:0] pd_w;
    wire        hr_w;

    // ------------------------------------------------------------------ Ping-Pong RAM + Model-1 M0 RAM
    wire [9:0]  fl_a = ({5'd0, fc_q} << 5) + {5'd0, ly_q};

    // u_m0_1 (672 x 32b TDP = 1 BRAM): written during ST_FLUSH, read during blk=0 of Model 1
    wire [31:0] m01_qa, m01_qb;
    lgnp_tdp #(.DW(32), .AW(10), .DEPTH(C0 * 32)) u_m0_1 (
        .clk_sys(clk_sys),
        .we_a(flush), .addr_a(flush ? fl_a : rda_w[9:0]), .din_a(rowbuf1_q[fc_q*32 +: 32]), .dout_a(m01_qa),
        .we_b(1'b0),  .addr_b(rdb_w[9:0]),                .din_b(32'd0),                     .dout_b(m01_qb)
    );

    // Ping write decode (ST_FLUSH m0_0, blk 1 -> m2, blk 3 -> m4, head 1 -> h2)
    wire ping_we_b1 = (blk_q == 2'd1) && pwe_w && (pad_w[1:0] == 2'd3);
    wire ping_we_b3 = (blk_q == 2'd3) && pwe_w && (pad_w[3:0] == 4'd15);
    wire ping_we_h1 = h_v2_q && (h_l2_q == 2'd1) && (h_n2_q[4:0] == 5'd31);
    wire ping_we    = flush || ping_we_b1 || ping_we_b3 || ping_we_h1;

    wire [10:0] ping_wa = flush      ? {1'b0, fl_a} :
                          ping_we_b1 ? pad_w[12:2] :
                          ping_we_b3 ? {1'b0, pad_w[13:4]} :
                                       {2'b00, h_n2_q[13:5]};
    wire [31:0] ping_wd = flush      ? rowbuf0_q[fc_q*32 +: 32] :
                          ping_we_b1 ? {pd_w[7:0], wpack_q[23:0]} :
                          ping_we_b3 ? {pd_w[1:0], wpack_q[29:0]} :
                                       {hr_w, wpack_q[30:0]};

    // Ping read address (blk 0 m0_0, blk 2 m2, head 0 m4, head 2 h2)
    wire [10:0] ping_ra = head_rd ? ((h_l1_q == 2'd0) ? {1'b0, ha_q[12:3]} : {2'b00, ha_q[13:5]}) :
                                    ((blk_q == 2'd0)  ? {1'b0, rda_w[9:0]} : rda_w[12:2]);
    wire [10:0] ping_rb = head_rd ? ((h_l1_q == 2'd0) ? {1'b0, hb_q[12:3]} : {2'b00, hb_q[13:5]}) :
                                    ((blk_q == 2'd0)  ? {1'b0, rdb_w[9:0]} : rdb_w[12:2]);

    wire [31:0] ping_qa, ping_qb;
    lgnp_tdp #(.DW(32), .AW(11), .DEPTH(2048)) u_ping (
        .clk_sys(clk_sys),
        .we_a(ping_we), .addr_a(ping_we ? ping_wa : ping_ra), .din_a(ping_wd), .dout_a(ping_qa),
        .we_b(1'b0),    .addr_b(ping_rb),                     .din_b(32'd0),   .dout_b(ping_qb)
    );

    // Pong write decode (blk 0 -> m1, blk 2 -> m3, head 0 -> h1)
    wire pong_we_b0 = (blk_q == 2'd0) && pwe_w && (pad_w[0] == 1'b1);
    wire pong_we_b2 = (blk_q == 2'd2) && pwe_w && (pad_w[2:0] == 3'd7);
    wire pong_we_h0 = h_v2_q && (h_l2_q == 2'd0) && (h_n2_q[4:0] == 5'd31);
    wire pong_we    = pong_we_b0 || pong_we_b2 || pong_we_h0;

    wire [10:0] pong_wa = pong_we_b0 ? pad_w[11:1] :
                          pong_we_b2 ? pad_w[13:3] :
                                       {1'b0, h_n2_q[14:5]};
    wire [31:0] pong_wd = pong_we_b0 ? {pd_w[15:0], wpack_q[15:0]} :
                          pong_we_b2 ? {pd_w[3:0],  wpack_q[27:0]} :
                                       {hr_w, wpack_q[30:0]};

    // Pong read address (blk 1 m1, blk 3 m3, head 1 h1)
    wire [10:0] pong_ra = head_rd ? {1'b0, ha_q[14:5]} :
                                    ((blk_q == 2'd1) ? rda_w[11:1] : rda_w[13:3]);
    wire [10:0] pong_rb = head_rd ? {1'b0, hb_q[14:5]} :
                                    ((blk_q == 2'd1) ? rdb_w[11:1] : rdb_w[13:3]);

    wire [31:0] pong_qa, pong_qb;
    lgnp_tdp #(.DW(32), .AW(11), .DEPTH(2048)) u_pong (
        .clk_sys(clk_sys),
        .we_a(pong_we), .addr_a(pong_we ? pong_wa : pong_ra), .din_a(pong_wd), .dout_a(pong_qa),
        .we_b(1'b0),    .addr_b(pong_rb),                     .din_b(32'd0),   .dout_b(pong_qb)
    );

    // Registered sub-word selectors aligned to 1-cycle BRAM read output
    reg [2:0] ra_sub_q, rb_sub_q;
    reg [4:0] h_bita_q, h_bitb_q;
    always @(posedge clk_sys) begin
        ra_sub_q <= rda_w[2:0];
        rb_sub_q <= rdb_w[2:0];
        h_bita_q <= (h_l1_q == 2'd0) ? {ha_q[2:0], ha_q[14], ha_q[13]} : ha_q[4:0];
        h_bitb_q <= (h_l1_q == 2'd0) ? {hb_q[2:0], hb_q[14], hb_q[13]} : hb_q[4:0];
    end

    // ------------------------------------------------------------------ conv datapath (PAR=1)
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

    reg [31:0] in_da, in_db;
    always @(*) begin
        case (blk_q)
            2'd0: begin
                in_da = mdl_q ? m01_qa : ping_qa;
                in_db = mdl_q ? m01_qb : ping_qb;
            end
            2'd1: begin
                in_da = {16'd0, ra_sub_q[0] ? pong_qa[31:16] : pong_qa[15:0]};
                in_db = {16'd0, rb_sub_q[0] ? pong_qb[31:16] : pong_qb[15:0]};
            end
            2'd2: begin
                in_da = {24'd0, ping_qa[ra_sub_q[1:0]*8 +: 8]};
                in_db = {24'd0, ping_qb[rb_sub_q[1:0]*8 +: 8]};
            end
            default: begin
                in_da = {28'd0, pong_qa[ra_sub_q[2:0]*4 +: 4]};
                in_db = {28'd0, pong_qb[rb_sub_q[2:0]*4 +: 4]};
            end
        endcase
    end

    reg [31:0] leaf_w [0:7];
    integer j;
    always @(*) begin
        for (j = 0; j < 8; j = j + 1) begin : leaves
            reg [31:0] r;
            case ({c_d_q[5*j], c_d_q[5*j+2 -: 2]})
                3'b000:  r = ra_m1_q;  3'b001: r = ra_0_q;  3'b010: r = ra_p1_q;
                3'b100:  r = rb_m1_q;  3'b101: r = rb_0_q;  3'b110: r = rb_p1_q;
                default: r = 32'd0;
            endcase
            case (c_d_q[5*j+4 -: 2])
                2'd0:    leaf_w[j] = r << 1;
                2'd2:    leaf_w[j] = r >> 1;
                default: leaf_w[j] = r;
            endcase
        end
    end

    wire [31:0] g1_0 = gate32(l_op_q[3:0],   l_leaf_q[0], l_leaf_q[1]);
    wire [31:0] g1_1 = gate32(l_op_q[7:4],   l_leaf_q[2], l_leaf_q[3]);
    wire [31:0] g1_2 = gate32(l_op_q[11:8],  l_leaf_q[4], l_leaf_q[5]);
    wire [31:0] g1_3 = gate32(l_op_q[15:12], l_leaf_q[6], l_leaf_q[7]);
    wire [31:0] g2_0 = gate32(l_op_q[19:16], g1_0, g1_1);
    wire [31:0] g2_1 = gate32(l_op_q[23:20], g1_2, g1_3);
    wire [31:0] root = gate32(l_op_q[27:24], g2_0, g2_1);

    wire [31:0] pv = g_prev_q | g_out_q;
    reg  [15:0] pool_w;
    integer x;
    always @(*) begin
        for (x = 0; x < 16; x = x + 1)
            pool_w[x] = pv[2*x] | pv[2*x+1];
    end
    assign pwe_w = g_v_q && g_row_q[0];
    assign pad_w = ({{(16-KW){1'b0}}, g_tk_q} << (ls_w - 1'b1)) + {11'd0, g_row_q[5:1]};
    assign pd_w  = pool_w;

    // Head gate evaluation (Stage 2)
    wire hva = (h_l2_q == 2'd1) ? pong_qa[h_bita_q] : ping_qa[h_bita_q];
    wire hvb = (h_l2_q == 2'd1) ? pong_qb[h_bitb_q] : ping_qb[h_bitb_q];
    wire [31:0] hres = gate32(h_op_q, {31'd0, hva}, {31'd0, hvb});
    assign hr_w = hres[0];

    // ------------------------------------------------------------------ sequential pipeline & FSM
    integer c;
    always @(posedge clk_sys) begin
        // Conv pipeline registers
        f_v_q     <= fetch;
        f_first_q <= (ti_q == 6'd0);
        f_zero_q  <= last_row;
        f_ti_q    <= ti_q;
        f_tk_q    <= tp_q;
        f_d_q     <= {cur_op_q, cur_lv_q};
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

        // 32-bit sequential word packer
        if (pwe_w) begin
            case (blk_q)
                2'd0: if (pad_w[0] == 1'b0)     wpack_q[15:0]             <= pd_w[15:0];
                2'd1: if (pad_w[1:0] != 2'd3)   wpack_q[pad_w[1:0]*8 +: 8] <= pd_w[7:0];
                2'd2: if (pad_w[2:0] != 3'd7)   wpack_q[pad_w[2:0]*4 +: 4] <= pd_w[3:0];
                default: if (pad_w[3:0] != 4'd15) wpack_q[pad_w[3:0]*2 +: 2] <= pd_w[1:0];
            endcase
        end else if (h_v2_q && (h_l2_q != 2'd2) && (h_n2_q[4:0] != 5'd31)) begin
            wpack_q[h_n2_q[4:0]] <= hr_w;
        end

        // Dual row buffers during ST_LOAD
        if (in_fire) begin
            for (c = 0; c < C0; c = c + 1) begin
                rowbuf0_q[c*32 + lx_q] <= enc0_w[c];
                rowbuf1_q[c*32 + lx_q] <= enc1_w[c];
            end
        end

        // Head pipeline metadata
        h_v1_q <= (st_q == ST_HEAD);
        h_l1_q <= hl_q;
        h_n1_q <= hn_q;
        h_v2_q <= h_v1_q;
        h_l2_q <= h_l1_q;
        h_n2_q <= h_n1_q;

        if (rst) begin
            st_q   <= ST_LOAD;
            mdl_q  <= 1'b0;
            lx_q   <= 5'd0;
            ly_q   <= 5'd0;
            fc_q   <= 5'd0;
            blk_q  <= 2'd0;
            tp_q   <= {KW{1'b0}};
            ti_q   <= 6'd0;
            dr_q   <= 3'd0;
            hl_q   <= 2'd0;
            hn_q   <= {NW{1'b0}};
            cls_q  <= 2'd0;
            cin_q  <= {NW{1'b0}};
            for (c = 0; c < 4; c = c + 1) cnt_q[c] <= {CNTW{1'b0}};
            f_v_q  <= 1'b0;
            c_v_q  <= 1'b0;
            l_v_q  <= 1'b0;
            g_v_q  <= 1'b0;
            h_v1_q <= 1'b0;
            h_v2_q <= 1'b0;
        end else begin
            // Accumulate final head layer into shared 2-model cnt_q[0..3]
            if (h_v2_q && (h_l2_q == 2'd2)) begin
                cnt_q[cls_q] <= cnt_q[cls_q] + {{(CNTW-1){1'b0}}, hr_w};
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
                ST_FLUSH: begin
                    if (fc_q == C0 - 1) begin
                        ly_q <= ly_q + 1'b1;
                        if (ly_q == 5'd31) begin
                            mdl_q <= 1'b0;
                            blk_q <= 2'd0;
                            tp_q  <= {KW{1'b0}};
                            dr_q  <= 3'd0;
                            st_q  <= ST_PREP;
                        end else begin
                            st_q <= ST_LOAD;
                        end
                    end else begin
                        fc_q <= fc_q + 1'b1;
                    end
                end
                ST_PREP: begin
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd3) begin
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
                ST_DRAIN: begin
                    dr_q <= dr_q + 1'b1;
                    if (dr_q == 3'd5) begin
                        dr_q <= 3'd0;
                        tp_q <= {KW{1'b0}};
                        if (blk_q == 2'd3) begin
                            hl_q <= 2'd0;
                            hn_q <= {NW{1'b0}};
                            st_q <= ST_HEAD;
                        end else begin
                            blk_q <= blk_q + 1'b1;
                            st_q  <= ST_PREP;
                        end
                    end
                end
                ST_HEAD: begin
                    if (hn_q == hlast_w) begin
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
                        if (hl_q == 2'd2) begin
                            if (!mdl_q) begin
                                // Transition cleanly to Model 1, keeping cnt_q[0..3]!
                                mdl_q <= 1'b1;
                                blk_q <= 2'd0;
                                tp_q  <= {KW{1'b0}};
                                ti_q  <= 6'd0;
                                hl_q  <= 2'd0;
                                hn_q  <= {NW{1'b0}};
                                cls_q <= 2'd0;
                                cin_q <= {NW{1'b0}};
                                st_q  <= ST_PREP;
                            end else begin
                                st_q <= ST_OUT;
                            end
                        end else begin
                            hl_q <= hl_q + 2'd1;
                            st_q <= ST_HEAD;
                        end
                    end
                end
                default: if (out_ready) begin
                    for (c = 0; c < 4; c = c + 1) cnt_q[c] <= {CNTW{1'b0}};
                    mdl_q <= 1'b0;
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

    wire [CNTW-1:0] n0 = cnt_q[0], n1 = cnt_q[1], n2 = cnt_q[2], n3 = cnt_q[3];
    wire [1:0]      b01  = (n1 > n0) ? 2'd1 : 2'd0;
    wire [CNTW-1:0] v01  = (n1 > n0) ? n1 : n0;
    wire [1:0]      b012 = (n2 > v01) ? 2'd2 : b01;
    wire [CNTW-1:0] v012 = (n2 > v01) ? n2 : v01;
    assign out_label = (n3 > v012) ? 2'd3 : b012;
    assign out_valid = (st_q == ST_OUT);
    assign out_count = {n3, n2, n1, n0};
endmodule
