// W1A2 ResNet core, widths 48-80-96-128: 1-bit weights, 2-bit activations, zero DSP.
// 16 spatial PEs compute 16 neighbouring output pixels (one tile) with one shared 72-bit weight
// stream. While one tile runs, the next tile is loaded into the second cache page and the
// previous results are written back. Three feature faces rotate as source, skip and destination.
// The scores of up to four views (image, flip, flip moved left 1, image moved right 1) are added.
// MODE 0: 1 view, 1: 1 or 2, 2: 2, 3: 1, 2 or 4, 4: 4 views. The adaptive modes stop after view 0
// if top1 - top2 >= M1 and, in mode 3, after view 1 if top1 - top2 of the sum >= M2.
module w1a2_core #(
    parameter [2:0]  MODE = 3'd3,
    parameter [17:0] M1   = 18'd220,
    parameter [17:0] M2   = 18'd440
) (
    input  wire        clk_sys,
    input  wire        rst,
    input  wire        wr_en,
    input  wire [11:0] wr_addr,
    input  wire [7:0]  wr_data,
    input  wire        start,        // one-cycle pulse: a complete image is in the buffer
    output wire        out_valid,
    input  wire        out_ready,
    output reg  [1:0]  label_q,
    output wire [71:0] scores        // four signed 18-bit scores, class 0 at [17:0]
);
    localparam [2:0] S_IDLE = 3'd0, S_CFG = 3'd1, S_GO = 3'd2, S_RUN = 3'd3, S_HEAD = 3'd4,
                     S_RANK = 3'd5, S_RESULT = 3'd6, S_DECIDE = 3'd7;
    reg [2:0] state_q;
    reg [3:0] layer_q;
    reg [1:0] cnt_q;
    reg [1:0] view_q;
    wire      go = (state_q == S_GO);
    wire      layer_done;

    // ------------------------------------------------------------------ layer table
    reg [55:0] cfg;
    reg [55:0] cfg_q;
    `include "layers.vh"
    always @(posedge clk_sys) cfg_q <= cfg;
    wire        stem, sc, skip_en, stride2;
    wire [2:0]  lgo;                 // log2 of the output size: 5, 4, 3, 2
    wire [1:0]  nwi, nwo;            // words per pixel, code 0..3 = 3, 5, 6, 8
    wire [4:0]  nk_m1;
    wire [7:0]  co_m1;
    wire [1:0]  src, skf, dst;
    wire [13:0] wbase;
    wire [11:0] tbase;
    assign {stem, sc, skip_en, stride2, lgo, nwi, nwo, nk_m1, co_m1, src, skf, dst, wbase, tbase} = cfg_q;

    function [2:0] nw_m1;
        input [1:0] code;
        case (code)
            2'd0:    nw_m1 = 3'd2;
            2'd1:    nw_m1 = 3'd4;
            2'd2:    nw_m1 = 3'd5;
            default: nw_m1 = 3'd7;
        endcase
    endfunction
    // pixel * words per pixel = term_a + term_b
    function [11:0] term_a;
        input [9:0] p;
        input [1:0] code;
        case (code)
            2'd0:    term_a = {1'b0, p, 1'b0};
            2'd3:    term_a = {p[8:0], 3'b0};
            default: term_a = {p, 2'b0};
        endcase
    endfunction
    function [11:0] term_b;
        input [9:0] p;
        input [1:0] code;
        case (code)
            2'd2:    term_b = {1'b0, p, 1'b0};
            2'd3:    term_b = 12'd0;
            default: term_b = {2'b0, p};
        endcase
    endfunction
    function [4:0] col_of;           // output column of a pixel index
        input [9:0] p;
        input [2:0] lg;
        case (lg)
            3'd5:    col_of = p[4:0];
            3'd4:    col_of = {1'b0, p[3:0]};
            3'd3:    col_of = {2'b0, p[2:0]};
            default: col_of = {3'b0, p[1:0]};
        endcase
    endfunction
    function [4:0] row_of;
        input [9:0] p;
        input [2:0] lg;
        case (lg)
            3'd5:    row_of = p[9:5];
            3'd4:    row_of = p[8:4];
            3'd3:    row_of = p[7:3];
            default: row_of = p[6:2];
        endcase
    endfunction

    wire [2:0] lgi = lgo + {2'b0, stride2};
    reg  [4:0] in_max;               // input size - 1
    reg  [5:0] tile_last;            // tiles - 1
    always @* begin
        case (lgi)
            3'd5:    in_max = 5'd31;
            3'd4:    in_max = 5'd15;
            3'd3:    in_max = 5'd7;
            default: in_max = 5'd3;
        endcase
        case (lgo)
            3'd5:    tile_last = 6'd63;
            3'd4:    tile_last = 6'd15;
            3'd3:    tile_last = 6'd3;
            default: tile_last = 6'd0;
        endcase
    end

    // ------------------------------------------------------------------ loader control
    localparam [1:0] L_IDLE = 2'd0, L_GEO = 2'd1, L_LOAD = 2'd2, L_FLUSH = 2'd3;
    reg [1:0] lst_q;
    reg       lact_q;
    reg [5:0] ltile_q;
    reg [3:0] lcnt_q;
    reg [1:0] occ_q, ready_q;        // pages claimed, pages loaded and not started
    wire      claim  = (lst_q == L_IDLE) && lact_q && (occ_q != 2'd2);
    wire      loaded = (lst_q == L_FLUSH) && (lcnt_q == 4'd14);
    wire      take, freed;

    // tile window in the input image
    wire [4:0] oy0  = row_of({ltile_q, 4'd0}, lgo);
    wire [4:0] oyl  = row_of({ltile_q, 4'd15}, lgo);
    wire [4:0] cy0  = stride2 ? {oy0[3:0], 1'b0} : oy0;
    wire [4:0] cyl  = stride2 ? {oyl[3:0], 1'b0} : oyl;
    reg  [4:0] x0_q, x1_q, y0_q, y1_q;
    always @(posedge clk_sys) begin
        x0_q <= (lgo == 3'd5 && ltile_q[0])  ? 5'd15 : 5'd0;
        x1_q <= (lgo == 3'd5 && !ltile_q[0]) ? 5'd16 : in_max;
        y0_q <= (cy0 == 5'd0)   ? 5'd0   : cy0 - 5'd1;
        y1_q <= (cyl == in_max) ? in_max : cyl + 5'd1;
    end

    // loop nest: position (x, y, then one padding step; or the lane for a shortcut) > word > h
    reg  [4:0] x_q, y_q;
    reg  [3:0] lane_q;
    reg        pad_q;
    reg  [2:0] w_q;
    reg  [1:0] h_q;
    wire       h_end   = (h_q == ((stem || sc) ? 2'd3 : 2'd1));
    wire       w_end   = stem || (w_q == nw_m1(nwi));
    wire       pos_end = sc ? (lane_q == 4'd15) : pad_q;
    wire       ld_v    = (lst_q == L_LOAD);
    always @(posedge clk_sys) begin
        if (rst) begin
            lst_q   <= L_IDLE;
            lact_q  <= 1'b0;
            ltile_q <= 6'd0;
            lcnt_q  <= 4'd0;
        end else if (go) begin
            lst_q   <= L_IDLE;
            lact_q  <= 1'b1;
            ltile_q <= 6'd0;
        end else begin
            lcnt_q <= lcnt_q + 4'd1;
            case (lst_q)
                L_IDLE: if (claim) begin lst_q <= L_GEO; lcnt_q <= 4'd0; end
                L_GEO: if (lcnt_q == 4'd2) lst_q <= L_LOAD;
                L_LOAD: if (h_end && w_end && pos_end) begin lst_q <= L_FLUSH; lcnt_q <= 4'd0; end
                default: if (loaded) begin
                    lst_q   <= L_IDLE;
                    ltile_q <= ltile_q + 6'd1;
                    if (ltile_q == tile_last) lact_q <= 1'b0;
                end
            endcase
        end
    end
    always @(posedge clk_sys) begin
        if (!ld_v) begin
            x_q    <= x0_q;
            y_q    <= y0_q;
            lane_q <= 4'd0;
            pad_q  <= 1'b0;
            w_q    <= 3'd0;
            h_q    <= 2'd0;
        end else begin
            h_q <= h_end ? 2'd0 : h_q + 2'd1;
            if (h_end) w_q <= w_end ? 3'd0 : w_q + 3'd1;
            if (h_end && w_end) begin
                lane_q <= lane_q + 4'd1;
                x_q    <= (x_q == x1_q) ? x0_q : x_q + 5'd1;
                if (x_q == x1_q) begin
                    y_q <= y_q + 5'd1;
                    if (y_q == y1_q) pad_q <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------ loader pipeline
    // tag = {v, px, py, h, w, pad, lane}; tag_q[i] belongs to pipeline cycle C(i)
    reg  [20:0] tag_q [1:9];
    wire [4:0]  sc_x = col_of({ltile_q, lane_q}, lgo);
    wire [4:0]  sc_y = row_of({ltile_q, lane_q}, lgo);
    integer i;
    always @(posedge clk_sys) begin
        tag_q[1] <= {ld_v && !rst, sc ? {sc_x[3:0], h_q[0]} : x_q, sc ? {sc_y[3:0], h_q[1]} : y_q,
                     h_q, w_q, pad_q, lane_q};
        for (i = 2; i < 10; i = i + 1) tag_q[i] <= tag_q[i-1];
    end
    reg  [9:0] lpix;
    always @* begin
        case (lgi)
            3'd5:    lpix = {tag_q[1][14:10], tag_q[1][19:15]};
            3'd4:    lpix = {1'b0, tag_q[1][14:10], tag_q[1][18:15]};
            3'd3:    lpix = {2'b0, tag_q[1][14:10], tag_q[1][17:15]};
            default: lpix = {3'b0, tag_q[1][14:10], tag_q[1][16:15]};
        endcase
    end
    reg [11:0] la_q, lb_q, laddr_q;
    reg [9:0]  iaddr_q, iaddr2_q;
    // image column of a view: views 1 and 2 are mirrored, views 2 and 3 read one column lower
    wire [4:0] rx0 = tag_q[1][19:15] ^ {5{view_q[1] ^ view_q[0]}};
    wire [4:0] rx  = (view_q[1] && rx0 != 5'd0) ? rx0 - 5'd1 : rx0;
    always @(posedge clk_sys) begin
        la_q     <= term_a(lpix, nwi);
        lb_q     <= term_b(lpix, nwi);
        laddr_q  <= la_q + lb_q + {9'd0, tag_q[2][7:5]};
        iaddr_q  <= {tag_q[1][14:10], rx};
        iaddr2_q <= iaddr_q;
    end

    // skip pixels of the same tile: 16 lanes x words, always shorter than the window load
    reg        sk_v_q, sk_done_q;
    reg  [3:0] sk_lane_q;
    reg  [2:0] sk_w_q;
    reg  [7:0] sk_tag_q [1:5];       // {v, lane, w}
    reg [11:0] sa_q, sb_q, saddr_q;
    always @(posedge clk_sys) begin
        if (!ld_v) begin
            sk_v_q    <= 1'b0;
            sk_done_q <= !skip_en;
            sk_lane_q <= 4'd0;
            sk_w_q    <= 3'd0;
        end else begin
            sk_v_q <= !sk_done_q;
            if (sk_v_q && !sk_done_q) begin
                sk_w_q <= (sk_w_q == nw_m1(nwo)) ? 3'd0 : sk_w_q + 3'd1;
                if (sk_w_q == nw_m1(nwo)) begin
                    sk_lane_q <= sk_lane_q + 4'd1;
                    if (sk_lane_q == 4'd15) begin
                        sk_done_q <= 1'b1;
                        sk_v_q    <= 1'b0;
                    end
                end
            end
        end
        sk_tag_q[1] <= {sk_v_q && !rst, sk_lane_q, sk_w_q};
        for (i = 2; i < 6; i = i + 1) sk_tag_q[i] <= sk_tag_q[i-1];
        sa_q    <= term_a({ltile_q, sk_lane_q}, nwo);
        sb_q    <= term_b({ltile_q, sk_lane_q}, nwo);
        saddr_q <= sa_q + sb_q + {9'd0, sk_tag_q[1][2:0]};
    end

    // ------------------------------------------------------------------ feature faces
    reg         st_we_q;
    reg  [11:0] st_addr_q;
    reg  [31:0] st_data_q;
    wire [31:0] face [0:2];
    wire [23:0] img;
    reg  [31:0] sw_q, skw_q;
    genvar g, k;
    generate
        for (g = 0; g < 3; g = g + 1) begin : g_face
            feat_ram u_face (
                .clk_sys(clk_sys), .we(st_we_q && dst == g), .waddr(st_addr_q), .wdata(st_data_q),
                .raddr((src == g) ? laddr_q : saddr_q), .rdata_q(face[g])
            );
        end
    endgenerate
    img_ram u_img (
        .clk_sys(clk_sys), .rst(rst), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .raddr(iaddr2_q), .rdata_q(img)
    );
    always @(posedge clk_sys) begin
        sw_q  <= face[src];          // C6
        skw_q <= face[skf];          // valid with sk_tag_q[5]
    end

    // shortcut input: rounded 2x2 average (a+b+c+d+2)>>2 of 16 channels
    reg  [63:0] psum_q;              // C7
    reg  [31:0] pavg_q;              // C8
    always @(posedge clk_sys) begin
        for (i = 0; i < 16; i = i + 1) begin
            psum_q[4*i +: 4] <= ((tag_q[6][9:8] == 2'd0) ? 4'd2 : psum_q[4*i +: 4])
                                + {2'b0, sw_q[2*i +: 2]};
            if (tag_q[7][9:8] == 2'd3) pavg_q[2*i +: 2] <= psum_q[4*i+2 +: 2];
        end
    end

    // cache write stage X, then one register per quartet / PE
    // Shortcut filters do not fill the last 72-bit word, so its two words are cleared first.
    wire        sc_clr = sc && lst_q == L_GEO && !lcnt_q[1];
    wire        sc_h0 = tag_q[8][20] && (tag_q[8][9:8] == 2'd3);
    wire        sc_h1 = tag_q[9][20] && (tag_q[9][9:8] == 2'd3);
    wire [3:0]  sc_g  = sc_h1 ? {tag_q[9][7:5], 1'b1} : {tag_q[8][7:5], 1'b0};
    wire [1:0]  pair  = ~tag_q[6][9:8];         // stem: most significant bit pair first
    wire [5:0]  pix_pair = {img[{2'b10, pair, 1'b0} +: 2], img[{2'b01, pair, 1'b0} +: 2],
                            img[{2'b00, pair, 1'b0} +: 2]};
    reg         xv_q, xpad_q, xclr_q;
    reg  [3:0]  xg_q, xk_q, xlane_q;
    reg  [15:0] xd_q;
    always @(posedge clk_sys) begin
        xv_q    <= sc ? (sc_h0 || sc_h1 || sc_clr) : tag_q[6][20];
        xclr_q  <= sc_clr;
        xpad_q  <= tag_q[6][4];
        xlane_q <= sc_h1 ? tag_q[9][3:0] : tag_q[8][3:0];
        xk_q    <= (sc_g >= 4'd9) ? sc_g - 4'd9 : sc_g;
        if (sc)        xg_q <= {3'd0, sc_clr ? lcnt_q[0] : sc_g >= 4'd9};
        else if (stem) xg_q <= {2'd0, tag_q[6][9:8]};
        else           xg_q <= {tag_q[6][7:5], tag_q[6][8]};
        if (sc_clr)            xd_q <= 16'd0;
        else if (sc)           xd_q <= sc_h1 ? pavg_q[31:16] : pavg_q[15:0];
        else if (tag_q[6][4])  xd_q <= (stem && tag_q[6][9:8] == 2'd0) ? 16'h002A : 16'd0;
        else if (stem)         xd_q <= {10'd0, pix_pair};
        else                   xd_q <= tag_q[6][8] ? sw_q[31:16] : sw_q[15:0];
    end

    // ------------------------------------------------------------------ run control
    reg         run_q;
    reg  [4:0]  chunk_q;
    reg  [7:0]  oc_q;
    reg  [13:0] wa_q;
    reg  [11:0] ta_q;
    reg         rpage_q;
    wire        c_last  = (chunk_q == nk_m1);
    wire        t_last  = run_q && c_last && (oc_q == co_m1);
    assign      take    = (ready_q != 2'd0) && (!run_q || t_last);
    always @(posedge clk_sys) begin
        if (rst || go) begin
            run_q   <= 1'b0;
            rpage_q <= 1'b1;         // the first tile toggles it to page 0
            occ_q   <= 2'd0;
            ready_q <= 2'd0;
        end else begin
            occ_q   <= occ_q + {1'b0, claim} - {1'b0, freed};
            ready_q <= ready_q + {1'b0, loaded} - {1'b0, take};
            if (take) begin
                run_q   <= 1'b1;
                rpage_q <= ~rpage_q;
            end else if (t_last) begin
                run_q   <= 1'b0;
            end
        end
    end
    always @(posedge clk_sys) begin
        if (take) begin
            chunk_q <= 5'd0;
            oc_q    <= 8'd0;
            wa_q    <= wbase;
            ta_q    <= tbase;
        end else if (run_q) begin
            chunk_q <= c_last ? 5'd0 : chunk_q + 5'd1;
            wa_q    <= wa_q + 14'd1;
            if (c_last) begin
                oc_q <= oc_q + 8'd1;
                ta_q <= ta_q + (skip_en ? 12'd4 : 12'd1);
            end
        end
    end

    // pipeline tags, index = stage
    reg [12:1] first_q, last_q, grp_q, rel_q;
    always @(posedge clk_sys) begin
        if (rst) begin
            first_q <= 12'd0;
            last_q  <= 12'd0;
            grp_q   <= 12'd0;
            rel_q   <= 12'd0;
        end else begin
            first_q <= {first_q[11:1], run_q && chunk_q == 5'd0};
            last_q  <= {last_q[11:1],  run_q && c_last};
            grp_q   <= {grp_q[11:1],   run_q && c_last && oc_q[3:0] == 4'd15};
            rel_q   <= {rel_q[11:1],   t_last};
        end
    end
    assign freed = rel_q[12];

    // ------------------------------------------------------------------ weights: s1 .. s4
    reg  [13:0] wa1_q;
    wire [71:0] wq [0:23];
    reg  [71:0] wor_q [0:3];
    reg  [71:0] wt_q;
    (* rom_style = "distributed" *) reg [26:0] stem_w [0:63];
    (* rom_style = "distributed" *) reg [38:0] stem_t [0:63];
    initial begin
        $readmemh("stem_w.mem", stem_w);
        $readmemh("stem_t.mem", stem_t);
    end
    reg  [5:0]  oc1_q;
    reg  [26:0] sw2_q, sw3_q;
    wire [71:0] stem_word;
    generate
        for (g = 0; g < 9; g = g + 1) begin : g_stem
            assign stem_word[8*g +: 8] = stem ? {5'h1F, sw3_q[3*g +: 3]} : 8'd0;
        end
        for (g = 0; g < 24; g = g + 1) begin : g_w
            localparam [7:0] TENS = 8'd48 + g / 10;
            localparam [7:0] ONES = 8'd48 + g % 10;
            rom_bank #(.W(72), .A(9), .FILE({"w", TENS, ONES, ".mem"})) u_rom (
                .clk_sys(clk_sys), .sel(!stem && wa1_q[13:9] == g), .addr(wa1_q[8:0]), .dout_q(wq[g]));
        end
    endgenerate
    always @(posedge clk_sys) begin
        wa1_q <= wa_q;
        oc1_q <= oc_q[5:0];
        sw2_q <= stem_w[oc1_q];
        sw3_q <= sw2_q;
        for (i = 0; i < 4; i = i + 1)
            wor_q[i] <= wq[6*i] | wq[6*i+1] | wq[6*i+2] | wq[6*i+3] | wq[6*i+4] | wq[6*i+5];
        wt_q <= wor_q[0] | wor_q[1] | wor_q[2] | wor_q[3] | stem_word;
    end

    // ------------------------------------------------------------------ thresholds: s1 .. s10
    reg  [11:0] td_q [1:7];
    reg  [9:1]  tv_q;
    reg  [1:0]  ti_q [1:9];
    wire [35:0] tq [0:2];
    reg  [38:0] stem_t_q, tw_q;
    reg  [155:0] thr_q;
    generate
        for (g = 0; g < 3; g = g + 1) begin : g_t
            localparam [7:0] ONES = 8'd48 + g;
            rom_bank #(.W(36), .A(10), .FILE({"t", ONES, ".mem"})) u_rom (
                .clk_sys(clk_sys), .sel(!stem && td_q[7][11:10] == g), .addr(td_q[7][9:0]), .dout_q(tq[g]));
        end
    endgenerate
    wire [35:0] tor = tq[0] | tq[1] | tq[2];
    always @(posedge clk_sys) begin
        td_q[1] <= ta_q + (skip_en ? {10'd0, chunk_q[1:0]} : 12'd0);
        ti_q[1] <= skip_en ? chunk_q[1:0] : 2'd0;
        tv_q    <= {tv_q[8:1], run_q && (skip_en ? chunk_q < 5'd4 : chunk_q == 5'd0)};
        for (i = 2; i < 8; i = i + 1) td_q[i] <= td_q[i-1];
        for (i = 2; i < 10; i = i + 1) ti_q[i] <= ti_q[i-1];
        stem_t_q <= stem ? stem_t[td_q[7][5:0]] : 39'd0;
        tw_q     <= {1'b0, tor[35:24], 1'b0, tor[23:12], 1'b0, tor[11:0]} | stem_t_q;
        if (tv_q[9]) thr_q[39*ti_q[9] +: 39] <= tw_q;
    end

    // ------------------------------------------------------------------ PEs
    reg  [6:0]  oc_d_q [1:9];
    always @(posedge clk_sys) begin
        oc_d_q[1] <= oc_q[6:0];
        for (i = 2; i < 10; i = i + 1) oc_d_q[i] <= oc_d_q[i-1];
    end
    reg  [4:0]  ck_q [1:3];          // {page, chunk}
    reg  [8:1]  pg_q;
    always @(posedge clk_sys) begin
        ck_q[1] <= {rpage_q, chunk_q[3:0]};
        ck_q[2] <= ck_q[1];
        ck_q[3] <= ck_q[2];
        pg_q    <= {pg_q[7:1], rpage_q};
    end
    wire [71:0] w_rep  [0:1];
    wire [4:0]  ra_rep [0:3];
    wire [4:0]  wa_rep [0:3];
    wire [15:0] wd_rep [0:3];
    wire [31:0] res    [0:15];
    generate
        for (g = 0; g < 2; g = g + 1) begin : g_oct
            (* DONT_TOUCH = "TRUE" *) reg [71:0] weight_q;
            always @(posedge clk_sys) weight_q <= wt_q;
            assign w_rep[g] = weight_q;
        end
        for (g = 0; g < 4; g = g + 1) begin : g_quad
            (* DONT_TOUCH = "TRUE" *) reg [4:0]  raddr_q, waddr_q;
            (* DONT_TOUCH = "TRUE" *) reg [15:0] wdata_q;
            always @(posedge clk_sys) begin
                raddr_q <= ck_q[3];
                waddr_q <= {ltile_q[0], xg_q};
                wdata_q <= xd_q;
            end
            assign ra_rep[g] = raddr_q;
            assign wa_rep[g] = waddr_q;
            assign wd_rep[g] = wdata_q;
        end
        for (g = 0; g < 16; g = g + 1) begin : g_pe
            localparam [3:0] LANE = g;
            reg  [4:0] cx_q, cy_q;             // centre of the window in the input image
            reg  [2:0] hx_q, hy_q;
            reg  [8:0] we_q;
            wire [4:0] ox = col_of({ltile_q, LANE}, lgo);
            wire [4:0] oy = row_of({ltile_q, LANE}, lgo);
            wire [2:0] px = {cx_q == in_max, 1'b0, cx_q == 5'd0};
            wire [2:0] py = {cy_q == in_max, 1'b0, cy_q == 5'd0};
            wire [5:0] dx = {1'b0, tag_q[6][19:15]} + 6'd1 - {1'b0, cx_q};
            wire [5:0] dy = {1'b0, tag_q[6][14:10]} + 6'd1 - {1'b0, cy_q};
            always @(posedge clk_sys) begin
                cx_q <= stride2 ? {ox[3:0], 1'b0} : ox;
                cy_q <= stride2 ? {oy[3:0], 1'b0} : oy;
                hx_q <= {dx == 6'd2, dx == 6'd1, dx == 6'd0};
                hy_q <= {dy == 6'd2, dy == 6'd1, dy == 6'd0};
            end
            for (k = 0; k < 9; k = k + 1) begin : g_we
                always @(posedge clk_sys)
                    we_q[k] <= xv_q && (sc     ? (xclr_q || (xlane_q == LANE && xk_q == k)) :
                                        xpad_q ? (px[k%3] || py[k/3]) : (hx_q[k%3] && hy_q[k/3]));
            end
            w1a2_pe u_pe (
                .clk_sys(clk_sys),
                .we(we_q), .waddr(wa_rep[g/4]), .wdata(wd_rep[g/4]), .raddr(ra_rep[g/4]),
                .weight(w_rep[g/8]), .stem(stem), .first(first_q[10]), .last(last_q[11]),
                .skip_en(skip_en), .sk_we(sk_tag_q[5][7] && sk_tag_q[5][6:3] == LANE),
                .sk_waddr({ltile_q[0], sk_tag_q[5][2:0]}), .sk_wdata(skw_q),
                .sk_raddr({pg_q[8], oc_d_q[8][6:4]}), .sk_sel(oc_d_q[9][3:0]),
                .thr(thr_q), .res_q(res[g])
            );
        end
    endgenerate

    // ------------------------------------------------------------------ store: 16 words per group
    reg  [31:0] hold_q [0:15];
    reg         st_v_q;
    reg  [3:0]  st_lane_q;
    reg  [5:0]  st_tile_q;
    reg  [2:0]  st_grp_q;
    reg         st1_v_q, st1_end_q, st2_end_q;
    reg  [2:0]  st1_grp_q, st2_grp_q;
    reg  [11:0] wra_q, wrb_q;
    reg  [31:0] wr1_q;
    wire        st_end = st_v_q && st_lane_q == 4'd15;
    wire        st_fin = st_end && st_grp_q == nw_m1(nwo);
    always @(posedge clk_sys) begin
        if (rst || go) begin
            st_v_q    <= 1'b0;
            st_lane_q <= 4'd0;
            st_tile_q <= 6'd0;
            st_grp_q  <= 3'd0;
            st1_v_q   <= 1'b0;
            st1_end_q <= 1'b0;
            st2_end_q <= 1'b0;
            st_we_q   <= 1'b0;
        end else begin
            if (grp_q[12])   st_v_q <= 1'b1;
            else if (st_end) st_v_q <= 1'b0;
            if (st_v_q) st_lane_q <= st_lane_q + 4'd1;
            if (st_end) st_grp_q  <= st_fin ? 3'd0 : st_grp_q + 3'd1;
            if (st_fin) st_tile_q <= st_tile_q + 6'd1;
            st1_v_q   <= st_v_q;
            st1_end_q <= st_fin && st_tile_q == tile_last;
            st_we_q   <= st1_v_q;
            st2_end_q <= st1_end_q;
        end
    end
    always @(posedge clk_sys) begin
        for (i = 0; i < 16; i = i + 1) if (grp_q[12]) hold_q[i] <= res[i];
        wr1_q     <= hold_q[st_lane_q];
        wra_q     <= term_a({st_tile_q, st_lane_q}, nwo);
        wrb_q     <= term_b({st_tile_q, st_lane_q}, nwo);
        st1_grp_q <= st_grp_q;
        st2_grp_q <= st1_grp_q;
        st_data_q <= wr1_q;
        st_addr_q <= wra_q + wrb_q + {9'd0, st1_grp_q};
    end
    assign layer_done = st2_end_q;

    // ------------------------------------------------------------------ head
    // score = sum over 16 pixels and 128 channels of +/-1 * a, computed on the words of the last
    // layer while they are stored. head_b = bias - 3 * 16 * Nneg.
    (* rom_style = "distributed" *) reg [63:0] head_w [0:7];
    (* rom_style = "distributed" *) reg signed [15:0] head_b [0:3];
    initial begin
        $readmemh("head_w.mem", head_w);
        $readmemh("head_b.mem", head_b);
    end
    function [4:0] pop16;
        input [15:0] v;
        integer n;
        begin
            pop16 = 5'd0;
            for (n = 0; n < 16; n = n + 1) pop16 = pop16 + {4'd0, v[n]};
        end
    endfunction
    reg         h1_v_q, h2_v_q, h3_v_q;
    reg  [63:0] hw_q;
    reg  [31:0] hd_q;
    reg  [4:0]  hp0_q [0:3], hp1_q [0:3];
    reg  [6:0]  hs_q [0:3];
    reg signed [17:0] acc_q [0:3];       // range checked by gen.py
    wire        h_bias = (state_q == S_HEAD) && (cnt_q == 2'd3);
    wire [15:0] ev, od;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_plane
            assign ev[g] = hd_q[2*g];
            assign od[g] = hd_q[2*g+1];
        end
    endgenerate
    always @(posedge clk_sys) begin
        h1_v_q <= !rst && st_we_q && layer_q == 4'd15;
        h2_v_q <= !rst && h1_v_q;
        hw_q   <= head_w[st2_grp_q];
        hd_q   <= st_data_q;
        h3_v_q <= !rst && h2_v_q;
        for (i = 0; i < 4; i = i + 1) begin
            hp0_q[i] <= pop16(~(hw_q[16*i +: 16] ^ ev));
            hp1_q[i] <= pop16(~(hw_q[16*i +: 16] ^ od));
            hs_q[i]  <= {1'b0, hp1_q[i], 1'b0} + {2'b0, hp0_q[i]};
            // the bias is added once per view, in the last S_HEAD cycle, when no word is left
            if (state_q == S_IDLE) begin
                if (start) acc_q[i] <= 18'sd0;
            end else if (h3_v_q || h_bias) begin
                acc_q[i] <= acc_q[i] + (h3_v_q ? $signed({11'd0, hs_q[i]}) : $signed({{2{head_b[i][15]}}, head_b[i]}));
            end
        end
    end
    assign scores = {acc_q[3], acc_q[2], acc_q[1], acc_q[0]};

    // ------------------------------------------------------------------ main control
    // S_RANK visits the four sums once, keeps the two largest and the label (ties keep the lower
    // class). S_DECIDE then compares their difference with the margin of this view.
    reg signed [17:0] best_q, second_q;
    reg        [17:0] margin_q;          // top1 - top2, never negative
    reg               enough_q;
    wire signed [17:0] rank = acc_q[cnt_q];
    wire stop = (view_q == 2'd0) ? (MODE == 3'd0 || ((MODE == 3'd1 || MODE == 3'd3) && enough_q)) :
                (view_q == 2'd1) ? (MODE == 3'd1 || MODE == 3'd2 || (MODE == 3'd3 && enough_q)) :
                                   (view_q == 2'd3);
    assign out_valid = (state_q == S_RESULT);
    always @(posedge clk_sys) begin
        margin_q <= best_q - second_q;
        enough_q <= margin_q >= (view_q[0] ? M2 : M1);
        if (state_q == S_RANK) begin
            if (cnt_q == 2'd0 || rank > best_q) begin
                best_q   <= rank;
                second_q <= (cnt_q == 2'd0) ? {1'b1, 17'd0} : best_q;
                label_q  <= cnt_q;
            end else if (rank > second_q) begin
                second_q <= rank;
            end
        end
    end
    always @(posedge clk_sys) begin
        if (rst) begin
            state_q <= S_IDLE;
            layer_q <= 4'd0;
            cnt_q   <= 2'd0;
            view_q  <= 2'd0;
        end else begin
            case (state_q)
                S_IDLE: if (start) begin
                    state_q <= S_CFG;
                    view_q  <= 2'd0;
                end
                S_CFG: begin         // layer table register settles
                    cnt_q <= cnt_q + 2'd1;
                    if (cnt_q == 2'd3) state_q <= S_GO;
                end
                S_GO: state_q <= S_RUN;
                S_RUN: if (layer_done) begin
                    layer_q <= layer_q + 4'd1;
                    state_q <= (layer_q == 4'd15) ? S_HEAD : S_CFG;
                end
                S_HEAD: begin        // last word leaves the head pipeline
                    cnt_q <= cnt_q + 2'd1;
                    if (cnt_q == 2'd3) state_q <= S_RANK;
                end
                S_RANK: begin
                    cnt_q <= cnt_q + 2'd1;
                    if (cnt_q == 2'd3) state_q <= S_DECIDE;
                end
                S_DECIDE: begin      // margin_q, then enough_q, then the decision
                    cnt_q <= cnt_q + 2'd1;
                    if (cnt_q == 2'd2) begin
                        cnt_q   <= 2'd0;
                        state_q <= stop ? S_RESULT : S_CFG;
                        if (!stop) view_q <= view_q + 2'd1;
                    end
                end
                S_RESULT: if (out_ready) state_q <= S_IDLE;
                default: state_q <= S_IDLE;
            endcase
        end
    end
endmodule
