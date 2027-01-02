// W1A2-R4 core: the network, weights and results of W1A2-R3, with another schedule and less memory.
// 16 spatial PEs compute 16 neighbouring output pixels (one tile) with one shared 72-bit weight
// stream. The 295 tiles of a view run in the order of a schedule ROM (python/r4/schedule.py): all
// layers advance row by row while the image still arrives, and every layer keeps only 2, 4 or 8 rows
// in a circular buffer. Loading, running and storing work on three consecutive tiles, which may
// belong to three layers, so each of the three units decodes its own layer table.
// The scores of up to four views (image, flip, flip moved left 1, image moved right 1) are added.
// MODE 0: 1 view, 1: 1 or 2, 2: 2, 3: 1, 2 or 4, 4: 4 views. The adaptive modes stop after view 0
// if top1 - top2 >= M1 and, in mode 3, after view 1 if top1 - top2 of the sum >= M2.
// commit says that the frame was complete, abort that it was not; a result is only given after commit.
module w1a2r4_core #(
    parameter [2:0]  MODE = 3'd3,
    parameter [18:0] M1   = 19'd5000,
    parameter [18:0] M2   = 19'd10000
) (
    input  wire        clk_sys,
    input  wire        rst,
    input  wire        wr_en,
    input  wire [11:0] wr_addr,      // address 0 starts an image
    input  wire [7:0]  wr_data,
    input  wire        commit,       // one-cycle pulse: the frame had exactly 3,072 bytes
    input  wire        abort,        // one-cycle pulse: the frame is dropped
    output wire        out_valid,
    input  wire        out_ready,
    output reg  [1:0]  label_q,
    output wire [75:0] scores        // four signed 19-bit scores, class 0 at [18:0]
);
    `include "r4_layers.vh"
    localparam [2:0] S_IDLE = 3'd0, S_GO = 3'd1, S_RUN = 3'd3, S_HEAD = 3'd4,
                     S_RANK = 3'd5, S_RESULT = 3'd6, S_DECIDE = 3'd7;
    reg [2:0] state_q;
    reg [1:0] cnt_q;
    reg [1:0] view_q;
    wire      view_done;
    reg       clr_q;                 // reset or dropped frame
    always @(posedge clk_sys) clr_q <= rst || abort;
    wire      restart = clr_q || (state_q == S_GO);
    integer   i;
    genvar    g, k;

    // ------------------------------------------------------------------ geometry
    function [2:0] nw_m1;            // words per pixel - 1, code 0..3 = 3, 5, 6, 8 words
        input [1:0] code;
        case (code)
            2'd0:    nw_m1 = 3'd2;
            2'd1:    nw_m1 = 3'd4;
            2'd2:    nw_m1 = 3'd5;
            default: nw_m1 = 3'd7;
        endcase
    endfunction
    // pixel * words per pixel = term_a + term_b
    function [9:0] term_a;
        input [6:0] p;
        input [1:0] code;
        case (code)
            2'd0:    term_a = {2'b0, p, 1'b0};
            2'd3:    term_a = {p, 3'b0};
            default: term_a = {1'b0, p, 2'b0};
        endcase
    endfunction
    function [7:0] term_b;
        input [6:0] p;
        input [1:0] code;
        case (code)
            2'd2:    term_b = {p, 1'b0};
            2'd3:    term_b = 8'd0;
            default: term_b = {1'b0, p};
        endcase
    endfunction
    function [4:0] col_of;           // output column of lane n of tile t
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
    function [6:0] slot_of;          // pixel index in a circular buffer, r = row & (rows - 1)
        input [4:0] x;
        input [2:0] r;
        input [2:0] lg;
        case (lg)
            3'd5:    slot_of = {r[1:0], x};
            3'd4:    slot_of = {r, x[3:0]};
            3'd3:    slot_of = {1'b0, r, x[2:0]};
            default: slot_of = {2'b0, r, x[1:0]};
        endcase
    endfunction

    // ------------------------------------------------------------------ schedule
    // {wait, tile, layer}. wait 1: the tile before this one must be stored, 2: the one before that.
    (* rom_style = "distributed" *) reg [11:0] sched [0:511];
    initial $readmemh("sched.mem", sched);
    reg  [8:0]  sp_q;
    reg  [11:0] next_q;              // schedule entry sp_q
    reg         more_q;              // tiles of this view are left
    reg  [1:0]  wait_q;              // the entry is valid two cycles after a restart
    reg  [1:0]  fly_q;               // tiles claimed and not stored
    reg  [1:0]  occ_q;               // cache pages in use
    reg         can_q;
    wire [5:0]  rows;                // complete image rows in the buffer
    wire        claim, freed, stored;
    wire [5:0]  need_row = {1'b0, next_q[9:5]} + 6'd1;
    always @(posedge clk_sys) begin
        next_q <= sched[sp_q];
        can_q  <= more_q && !wait_q[1] && (occ_q != 2'd2) &&
                  (next_q[3:0] != 4'd0 || rows[5] || rows > need_row) &&
                  (next_q[11:10] == 2'd0 || fly_q == 2'd0 || (next_q[11] && fly_q == 2'd1));
        if (restart) begin
            sp_q   <= 9'd0;
            more_q <= !clr_q;
            wait_q <= 2'd3;
            fly_q  <= 2'd0;
            occ_q  <= 2'd0;
            can_q  <= 1'b0;
        end else begin
            wait_q <= {wait_q[0], 1'b0};
            fly_q  <= fly_q + {1'b0, claim} - {1'b0, stored};
            occ_q  <= occ_q + {1'b0, claim} - {1'b0, freed};
            if (claim) begin
                sp_q <= sp_q + 9'd1;
                if (sp_q == LAST_OP) more_q <= 1'b0;
            end
        end
    end

    // ------------------------------------------------------------------ loader control
    localparam [1:0] L_IDLE = 2'd0, L_GEO = 2'd1, L_LOAD = 2'd2, L_FLUSH = 2'd3;
    reg [1:0]  lst_q;
    reg [3:0]  lcnt_q;
    reg [3:0]  llayer_q;
    reg [5:0]  ltile_q;
    reg        lpage_q;
    reg [44:0] lcfg_q;
    wire        stem, sc, stride2, skip_en, src_g;
    wire [2:0]  lgi, lgo;            // log2 of the input and output size: 5, 4, 3, 2
    wire [1:0]  nwi, nwo;
    wire [2:0]  src_m, skp_m;        // rows in the buffer - 1
    wire [11:0] src_b, skp_b;
    assign {stem, sc, stride2, lgi, lgo, nwi, nwo, skip_en, src_g, src_m, src_b, skp_m, skp_b} = lcfg_q;
    reg  [4:0]  in_max;              // input size - 1
    always @* begin
        case (lgi)
            3'd5:    in_max = 5'd31;
            3'd4:    in_max = 5'd15;
            3'd3:    in_max = 5'd7;
            default: in_max = 5'd3;
        endcase
    end
    assign claim = (lst_q == L_IDLE) && can_q;
    // The run unit reads the page six cycles after it has started, the last words may still be on
    // their way. The loader keeps its registers until they are written.
    wire   loaded = (lst_q == L_FLUSH) && (lcnt_q == (sc ? 4'd6 : 4'd3));
    wire   l_end  = (lst_q == L_FLUSH) && (lcnt_q == (sc ? 4'd10 : 4'd7));

    // tile window in the input image
    wire [4:0] oy0  = row_of({ltile_q, 4'd0}, lgo);
    wire [4:0] oyl  = row_of({ltile_q, 4'd15}, lgo);
    wire [4:0] cy0  = stride2 ? {oy0[3:0], 1'b0} : oy0;
    wire [4:0] cyl  = stride2 ? {oyl[3:0], 1'b0} : oyl;
    reg  [4:0] x0_q, x1_q, y0_q, y1_q;
    always @(posedge clk_sys) begin
        lcfg_q <= load_cfg(llayer_q);
        x0_q   <= (lgo == 3'd5 && ltile_q[0])  ? 5'd15 : 5'd0;
        x1_q   <= (lgo == 3'd5 && !ltile_q[0]) ? 5'd16 : in_max;
        y0_q   <= (cy0 == 5'd0)   ? 5'd0   : cy0 - 5'd1;
        y1_q   <= (cyl == in_max) ? in_max : cyl + 5'd1;
    end

    // loop nest: position (x, y, then one padding step; or the lane for a shortcut) > word > h
    reg  [4:0] x_q, y_q;
    reg  [3:0] lane_q;
    reg        pad_q;
    reg  [2:0] w_q;
    reg  [1:0] h_q;
    wire       h_end   = stem || (h_q == (sc ? 2'd3 : 2'd1));
    wire       w_end   = (w_q == nw_m1(nwi));       // stem: five words, see the cache write stage
    wire       pos_end = sc ? (lane_q == 4'd15) : pad_q;
    wire       ld_v    = (lst_q == L_LOAD);
    always @(posedge clk_sys) begin
        lcnt_q <= lcnt_q + 4'd1;
        if (claim) begin
            llayer_q <= next_q[3:0];
            ltile_q  <= next_q[9:4];
        end
        if (restart) begin
            lst_q   <= L_IDLE;
            lpage_q <= 1'b1;         // the first tile toggles it to page 0
        end else begin
            case (lst_q)
                L_IDLE: if (claim) begin
                    lst_q   <= L_GEO;
                    lcnt_q  <= 4'd0;
                    lpage_q <= ~lpage_q;
                end
                L_GEO: if (lcnt_q == 4'd2) lst_q <= L_LOAD;
                L_LOAD: if (h_end && w_end && pos_end) begin lst_q <= L_FLUSH; lcnt_q <= 4'd0; end
                default: if (l_end) lst_q <= L_IDLE;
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
    reg  [20:0] tag_q [1:11];
    wire [4:0]  sc_x = col_of({ltile_q, lane_q}, lgo);
    wire [4:0]  sc_y = row_of({ltile_q, lane_q}, lgo);
    always @(posedge clk_sys) begin
        tag_q[1] <= {ld_v && !clr_q, sc ? {sc_x[3:0], h_q[0]} : x_q, sc ? {sc_y[3:0], h_q[1]} : y_q,
                     h_q, w_q, pad_q, lane_q};
        for (i = 2; i < 12; i = i + 1) tag_q[i] <= tag_q[i-1];
    end
    // C8: input column and row of the pixel, minus one, as it is, plus one (bit 5: outside)
    reg [5:0]  xm_q, xe_q, xp_q, ym_q, ye_q, yp_q;
    always @(posedge clk_sys) begin
        xm_q <= {1'b0, tag_q[7][19:15]} - 6'd1;
        xe_q <= {1'b0, tag_q[7][19:15]};
        xp_q <= {1'b0, tag_q[7][19:15]} + 6'd1;
        ym_q <= {1'b0, tag_q[7][14:10]} - 6'd1;
        ye_q <= {1'b0, tag_q[7][14:10]};
        yp_q <= {1'b0, tag_q[7][14:10]} + 6'd1;
    end
    reg [6:0]  lpix_q;               // C2
    reg [9:0]  la_q;                 // C3
    reg [11:0] lb_q, laddr_q;        // C3, C4
    reg [9:0]  iaddr_q;              // C5
    // image column of a view: views 1 and 2 are mirrored, views 2 and 3 read one column lower
    wire [4:0] rx0 = tag_q[4][19:15] ^ {5{view_q[1] ^ view_q[0]}};
    wire [4:0] rx  = (view_q[1] && rx0 != 5'd0) ? rx0 - 5'd1 : rx0;
    always @(posedge clk_sys) begin
        lpix_q  <= slot_of(tag_q[1][19:15], tag_q[1][12:10] & src_m, lgi);
        la_q    <= term_a(lpix_q, nwi);
        lb_q    <= {4'd0, term_b(lpix_q, nwi)} + src_b;
        laddr_q <= {2'd0, la_q} + lb_q + {9'd0, tag_q[3][7:5]};
        iaddr_q <= {tag_q[4][14:10], rx};
    end

    // skip pixels of the same tile: 16 lanes x words, always shorter than the window load
    reg        sk_v_q, sk_done_q;
    reg  [3:0] sk_lane_q;
    reg  [2:0] sk_w_q;
    reg  [7:0] sk_tag_q [1:7];       // {v, lane, w}
    reg  [6:0] spix_q;
    reg  [9:0] sa_q;
    reg [11:0] sb_q, saddr_q;
    wire [4:0] sk_y = row_of({ltile_q, sk_lane_q}, lgo);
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
        sk_tag_q[1] <= {sk_v_q && !clr_q, sk_lane_q, sk_w_q};
        for (i = 2; i < 8; i = i + 1) sk_tag_q[i] <= sk_tag_q[i-1];
        spix_q  <= slot_of(col_of({ltile_q, sk_lane_q}, lgo), sk_y[2:0] & skp_m, lgo);
        sa_q    <= term_a(spix_q, nwo);
        sb_q    <= {4'd0, term_b(spix_q, nwo)} + skp_b;
        saddr_q <= {2'd0, sa_q} + sb_q + {9'd0, sk_tag_q[2][2:0]};
    end

    // ------------------------------------------------------------------ feature buffers
    // Source and skip input of every layer lie in different groups.
    reg  [1:0]  st_we_q;
    reg  [11:0] st_addr_q;
    reg  [31:0] st_data_q;
    wire [31:0] buf0, buf1;
    wire [23:0] img;
    reg  [31:0] sw_q, skw_q;
    feat_ram_r4 #(.N(3)) u_buf0 (
        .clk_sys(clk_sys), .we(st_we_q[0]), .waddr(st_addr_q), .wdata(st_data_q),
        .raddr(src_g ? saddr_q : laddr_q), .rdata_q(buf0));
    feat_ram_r4 #(.N(2)) u_buf1 (
        .clk_sys(clk_sys), .we(st_we_q[1]), .waddr(st_addr_q), .wdata(st_data_q),
        .raddr(src_g ? laddr_q : saddr_q), .rdata_q(buf1));
    img_ram_r3 u_img (
        .clk_sys(clk_sys), .rst(rst), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .rows_q(rows), .raddr(iaddr_q), .rdata_q(img)
    );
    always @(posedge clk_sys) begin
        sw_q  <= src_g ? buf1 : buf0;    // C8
        skw_q <= src_g ? buf0 : buf1;    // valid with sk_tag_q[7]
    end

    // shortcut input: rounded 2x2 average (a+b+c+d+2)>>2 of 16 channels
    reg  [63:0] psum_q;              // C9
    reg  [31:0] pavg_q;              // C10
    always @(posedge clk_sys) begin
        for (i = 0; i < 16; i = i + 1) begin
            psum_q[4*i +: 4] <= ((tag_q[8][9:8] == 2'd0) ? 4'd2 : psum_q[4*i +: 4])
                                + {2'b0, sw_q[2*i +: 2]};
            if (tag_q[9][9:8] == 2'd3) pavg_q[2*i +: 2] <= psum_q[4*i+2 +: 2];
        end
    end

    // cache write stage X, then one register per quartet / PE
    // Shortcut filters do not fill the last 72-bit word, so its two words are cleared first.
    wire        sc_clr = sc && lst_q == L_GEO && lcnt_q != 4'd0;
    wire        sc_h0 = tag_q[10][20] && (tag_q[10][9:8] == 2'd3);
    wire        sc_h1 = tag_q[11][20] && (tag_q[11][9:8] == 2'd3);
    wire [3:0]  sc_g  = sc_h1 ? {tag_q[11][7:5], 1'b1} : {tag_q[10][7:5], 1'b0};
    // Stem word t = 0..4 of a pixel: channels 0..2 hold bit pair 3-t of B, G, R (0 for t = 4) and
    // channels 3..5 pair 4-t (0 for t = 0), which is what the previous word had in channels 0..2.
    // A padding pixel is 128, the zero of the stem.
    wire [2:0]  st_t  = tag_q[8][7:5];
    wire [1:0]  pair  = ~st_t[1:0];
    wire [5:0]  pix_pair = {img[{2'b10, pair, 1'b0} +: 2], img[{2'b01, pair, 1'b0} +: 2],
                            img[{2'b00, pair, 1'b0} +: 2]};
    wire [5:0]  stem_a = st_t[2] ? 6'd0 : tag_q[8][4] ? ((st_t == 3'd0) ? 6'h2A : 6'd0) : pix_pair;
    reg         xv_q, xpad_q, xclr_q;
    reg  [3:0]  xg_q, xk_q, xlane_q;
    reg  [15:0] xd_q;
    always @(posedge clk_sys) begin
        xv_q    <= sc ? (sc_h0 || sc_h1 || sc_clr) : tag_q[8][20];
        xclr_q  <= sc_clr;
        xpad_q  <= tag_q[8][4];
        xlane_q <= sc_h1 ? tag_q[11][3:0] : tag_q[10][3:0];
        xk_q    <= (sc_g >= 4'd9) ? sc_g - 4'd9 : sc_g;
        if (sc)        xg_q <= {3'd0, sc_clr ? lcnt_q[0] : sc_g >= 4'd9};
        else if (stem) xg_q <= {1'b0, st_t};
        else           xg_q <= {tag_q[8][7:5], tag_q[8][8]};
        if (sc_clr)            xd_q <= 16'd0;
        else if (sc)           xd_q <= sc_h1 ? pavg_q[31:16] : pavg_q[15:0];
        else if (stem)         xd_q <= {4'd0, (st_t == 3'd0) ? 6'd0 : xd_q[5:0], stem_a};
        else if (tag_q[8][4])  xd_q <= 16'd0;
        else                   xd_q <= tag_q[8][8] ? sw_q[31:16] : sw_q[15:0];
    end

    // ------------------------------------------------------------------ run control
    // wcfg / wop: the loaded tile that waits; r*: the running tile
    reg         ready_q, run_q, rpage_q;
    reg  [9:0]  wop_q, rop_q;        // {tile, layer}
    reg  [44:0] wcfg_q;
    reg         rstem_q, rskip_q, rhead_q;
    reg  [4:0]  rnk_q, rc0_q;        // last and first value of chunk_q
    reg  [6:0]  rco_q;
    reg  [4:0]  chunk_q;             // word of a channel; 30 and 31 = -2 and -1 are idle cycles
    reg  [6:0]  oc_q;
    reg         oc_last_q;           // one cycle late, used from the third cycle of a channel on
    reg  [13:0] wa_q;
    reg  [10:0] ta_q;
    // The thresholds are compared one after the other, so channels end at least three cycles apart.
    // Shortcut filters have only one or two words: they start with idle cycles.
    wire        c_word  = run_q && !chunk_q[4];
    wire        c_last  = run_q && (chunk_q == rnk_q);
    wire        t_last  = c_last && oc_last_q;
    wire        take    = ready_q && (!run_q || t_last);
    // stem chunks 0..9 use words 0 1 | 2 3 | 2 3 | 2 3 | 4 5 of a channel
    wire        w_back  = rstem_q && (chunk_q == 5'd3 || chunk_q == 5'd5);
    always @(posedge clk_sys) begin
        if (lst_q == L_FLUSH && lcnt_q == 4'd0) wop_q <= {ltile_q, llayer_q};
        wcfg_q    <= run_cfg(wop_q[3:0]);
        oc_last_q <= (oc_q == rco_q);
        if (restart) begin
            run_q   <= 1'b0;
            rpage_q <= 1'b1;
            ready_q <= 1'b0;
        end else begin
            if (loaded)    ready_q <= 1'b1;
            else if (take) ready_q <= 1'b0;
            if (take) begin
                run_q   <= 1'b1;
                rpage_q <= ~rpage_q;
            end else if (t_last) begin
                run_q   <= 1'b0;
            end
        end
        if (take) begin
            {rstem_q, rskip_q, rhead_q, rnk_q, rc0_q, rco_q, wa_q, ta_q} <= wcfg_q;
            rop_q   <= wop_q;
            chunk_q <= wcfg_q[36:32];
            oc_q    <= 7'd0;
        end else if (run_q) begin
            chunk_q <= c_last ? rc0_q : chunk_q + 5'd1;
            if (c_word) wa_q <= wa_q + (w_back ? 14'h3FFF : 14'd1);
            if (c_last) begin
                oc_q <= oc_q + 7'd1;
                ta_q <= ta_q + (rskip_q ? 11'd2 : 11'd1);
            end
        end
    end

    // pipeline tags, index = stage
    reg  [16:1] add_q, first_q, last_q, grp_q, stem_q, skip_q, head_q, rel_q;
    reg  [6:0]  oc_d_q [1:16];
    reg  [10:0] ta_d_q [1:6];
    reg  [9:0]  op_d_q [1:16];
    reg  [4:0]  ck_q [1:4];          // {page, chunk}
    reg  [10:1] pg_q;
    always @(posedge clk_sys) begin
        add_q   <= {add_q[15:1],   c_word};
        first_q <= {first_q[15:1], chunk_q == 5'd0};
        stem_q  <= {stem_q[15:1],  rstem_q};
        skip_q  <= {skip_q[15:1],  rskip_q};
        head_q  <= {head_q[15:1],  rhead_q};
        if (clr_q) begin
            last_q <= 16'd0;
            grp_q  <= 16'd0;
            rel_q  <= 16'd0;
        end else begin
            last_q <= {last_q[15:1], c_last};
            grp_q  <= {grp_q[15:1],  c_last && oc_q[3:0] == 4'd15};
            rel_q  <= {rel_q[15:1],  t_last};
        end
        oc_d_q[1] <= oc_q;
        op_d_q[1] <= rop_q;
        ta_d_q[1] <= ta_q;
        ck_q[1]   <= {rpage_q, rstem_q ? {1'b0, chunk_q[3:1]} : chunk_q[3:0]};
        pg_q      <= {pg_q[9:1], rpage_q};
        for (i = 2; i < 17; i = i + 1) oc_d_q[i] <= oc_d_q[i-1];
        for (i = 2; i < 17; i = i + 1) op_d_q[i] <= op_d_q[i-1];
        for (i = 2; i < 7; i = i + 1)  ta_d_q[i] <= ta_d_q[i-1];
        for (i = 2; i < 5; i = i + 1)  ck_q[i]   <= ck_q[i-1];
    end
    assign freed = rel_q[1];         // new data reaches the page at least four cycles later

    // ------------------------------------------------------------------ weights: s1 .. s5
    reg  [13:0] wa1_q;
    wire [71:0] wq [0:23];
    reg  [71:0] wor_q [0:3];         // s4
    reg  [71:0] wt_q;                // s5
    (* rom_style = "distributed" *) reg [38:0] stem_t [0:63];
    initial $readmemh("stem_t.mem", stem_t);
    generate
        for (g = 0; g < 24; g = g + 1) begin : g_w
            localparam [7:0] TENS = 8'd48 + g / 10;
            localparam [7:0] ONES = 8'd48 + g % 10;
            rom_bank_r4 #(.W(72), .A(9), .FILE({"w", TENS, ONES, ".mem"})) u_rom (
                .clk_sys(clk_sys), .sel(wa1_q[13:9] == g), .addr(wa1_q[8:0]), .dout_q(wq[g]));
        end
    endgenerate
    always @(posedge clk_sys) begin
        wa1_q <= wa_q;
        for (i = 0; i < 4; i = i + 1)
            wor_q[i] <= wq[6*i] | wq[6*i+1] | wq[6*i+2] | wq[6*i+3] | wq[6*i+4] | wq[6*i+5];
        wt_q <= wor_q[0] | wor_q[1] | wor_q[2] | wor_q[3];
    end

    // ------------------------------------------------------------------ thresholds: s7 .. s13
    // Word order per channel: the odd word with S and T3 (skip input only), then the even word. The
    // head weights of the channel follow in the last layer. See python/r4/gen.py for the layout.
    reg  [10:0] td_q;                // s7: first word, s8: second word, s14: head weights
    reg         tstem_q;
    wire [35:0] tq [0:1];            // s10
    reg  [38:0] stem_t_q;
    reg  [38:0] tw_q;                // s11
    reg  [23:0] t12_q;               // s12 .. s14: T2[14:3], T1[14:3]
    reg  [5:0]  t12l_q;              // T2[2:0], T1[2:0]
    reg  [1:0]  t12x_q;              // bit 15 of T2, T1 (stem only)
    reg  [14:0] t3_q;
    reg         t3x_q;
    reg  [8:0]  step_q;
    generate
        for (g = 0; g < 2; g = g + 1) begin : g_t
            localparam [7:0] ONES = 8'd48 + g;
            rom_bank_r4 #(.W(36), .A(10), .FILE({"t", ONES, ".mem"})) u_rom (
                .clk_sys(clk_sys), .sel(!tstem_q && td_q[10] == g), .addr(td_q[9:0]), .dout_q(tq[g]));
        end
    endgenerate
    always @(posedge clk_sys) begin
        if (last_q[6]) begin
            td_q    <= {ta_d_q[6][10:1], ta_d_q[6][0] || skip_q[6]};
            tstem_q <= stem_q[6];
        end else if (last_q[13] && head_q[13]) begin
            td_q    <= {4'hF, oc_d_q[13]};
        end else if (last_q[7] && skip_q[7]) begin
            td_q[0] <= 1'b0;
        end
        stem_t_q <= tstem_q ? stem_t[td_q[5:0]] : 39'd0;
        // {T3[12], T2[12], T1[12], T3[11:0], T2[11:0], T1[11:0]}, the stem thresholds are 8 * T
        tw_q <= {3'd0, tq[0] | tq[1]} |
                {stem_t_q[38], stem_t_q[25], stem_t_q[12], stem_t_q[37:26], stem_t_q[24:13], stem_t_q[11:0]};
        if (last_q[11]) begin
            t12_q  <= tw_q[23:0];
            t12l_q <= skip_q[11] ? tw_q[35:30] : 6'd0;
            t12x_q <= tw_q[37:36];
        end
        if (last_q[10] && skip_q[10]) begin
            t3_q   <= {tw_q[35:24], tw_q[2:0]};
            t3x_q  <= 1'b0;
            step_q <= tw_q[11:3];
        end else if (last_q[11] && !skip_q[11]) begin
            t3_q   <= {tw_q[35:24], 3'd0};
            t3x_q  <= tw_q[38];
        end
    end
    wire [15:0] cut_d = last_q[12] ? {t12x_q[0], t12_q[11:0],  t12l_q[2:0]} :
                        last_q[13] ? {t12x_q[1], t12_q[23:12], t12l_q[5:3]} : {t3x_q, t3_q};

    // ------------------------------------------------------------------ PEs
    wire [71:0] w_rep [0:1];
    wire [63:0] shared [0:3];
    wire [31:0] res   [0:15];
    generate
        for (g = 0; g < 2; g = g + 1) begin : g_oct
            (* DONT_TOUCH = "TRUE" *) reg [71:0] weight_q;      // s6
            always @(posedge clk_sys) weight_q <= wt_q;
            assign w_rep[g] = weight_q;
        end
        for (g = 0; g < 4; g = g + 1) begin : g_quad
            // one copy of every shared PE input for four PEs
            (* DONT_TOUCH = "TRUE" *) reg [4:0]  waddr_q;
            (* DONT_TOUCH = "TRUE" *) reg [15:0] wdata_q;
            (* DONT_TOUCH = "TRUE" *) reg        add11_q, first11_q, stem11_q, last12_q, scmp_q, cmp1_q, cmp23_q;
            (* DONT_TOUCH = "TRUE" *) reg [8:0]  step1_q;
            (* DONT_TOUCH = "TRUE" *) reg [10:0] step3_q;
            (* DONT_TOUCH = "TRUE" *) reg [15:0] cut_q;
            always @(posedge clk_sys) begin
                waddr_q   <= {lpage_q, xg_q};
                wdata_q   <= xd_q;
                add11_q   <= add_q[10];
                first11_q <= first_q[10];
                stem11_q  <= stem_q[10];
                last12_q  <= last_q[11];
                step1_q   <= step_q;
                step3_q   <= {2'd0, step_q} + {1'b0, step_q, 1'b0};
                cut_q     <= cut_d;
                if (last_q[12]) scmp_q <= stem_q[12];
                cmp1_q    <= last_q[12];
                cmp23_q   <= last_q[13] || last_q[14];
            end
            assign shared[g] = {waddr_q, wdata_q, add11_q, first11_q, stem11_q, last12_q, step1_q, step3_q,
                                scmp_q, cut_q, cmp1_q, cmp23_q};
        end
        for (g = 0; g < 16; g = g + 1) begin : g_pe
            localparam [3:0] LANE = g;
            (* DONT_TOUCH = "TRUE" *) reg [4:0] raddr_q;       // s5
            reg  [4:0] cx_q, cy_q;             // centre of the window in the input image
            reg  [2:0] hx_q, hy_q;             // kernel column / row that the pixel feeds
            reg  [2:0] px_q, py_q;             // kernel columns / rows outside the image
            reg  [8:0] we_q;
            wire [4:0] ox = col_of({ltile_q, LANE}, lgo);
            wire [4:0] oy = row_of({ltile_q, LANE}, lgo);
            always @(posedge clk_sys) begin
                raddr_q <= ck_q[4];
                cx_q <= stride2 ? {ox[3:0], 1'b0} : ox;
                cy_q <= stride2 ? {oy[3:0], 1'b0} : oy;
                px_q <= {cx_q == in_max, 1'b0, cx_q == 5'd0};
                py_q <= {cy_q == in_max, 1'b0, cy_q == 5'd0};
                hx_q <= {{1'b0, cx_q} == xm_q, {1'b0, cx_q} == xe_q, {1'b0, cx_q} == xp_q};
                hy_q <= {{1'b0, cy_q} == ym_q, {1'b0, cy_q} == ye_q, {1'b0, cy_q} == yp_q};
            end
            for (k = 0; k < 9; k = k + 1) begin : g_we
                always @(posedge clk_sys)
                    we_q[k] <= xv_q && (sc     ? (xclr_q || (xlane_q == LANE && xk_q == k)) :
                                        xpad_q ? (px_q[k%3] || py_q[k/3]) : (hx_q[k%3] && hy_q[k/3]));
            end
            wire [4:0]  waddr;
            wire [15:0] wdata, cut;
            wire        add, first, stem_acc, last, stem_cmp, cmp1, cmp23;
            wire [8:0]  step1;
            wire [10:0] step3;
            assign {waddr, wdata, add, first, stem_acc, last, step1, step3, stem_cmp, cut, cmp1, cmp23} = shared[g/4];
            w1a2r4_pe #(.STEM_HI(STEM_HI)) u_pe (
                .clk_sys(clk_sys),
                .we(we_q), .waddr(waddr), .wdata(wdata), .raddr(raddr_q), .weight(w_rep[g/8]),
                .add(add), .first(first), .stem(stem_acc), .last(last), .skip_en(skip_q[11]),
                .sk_we(sk_tag_q[7][7] && sk_tag_q[7][6:3] == LANE),
                .sk_waddr({lpage_q, sk_tag_q[7][2:0]}), .sk_wdata(skw_q),
                .sk_raddr({pg_q[10], oc_d_q[10][6:4]}), .sk_sel(oc_d_q[11][3:0]),
                .step1(step1), .step3(step3), .stem_cmp(stem_cmp), .cut(cut), .cmp1(cmp1), .cmp23(cmp23),
                .res_q(res[g])
            );
        end
    endgenerate

    // ------------------------------------------------------------------ store: 16 words per group
    reg  [31:0] hold_q [0:15];
    reg  [21:0] scfg_q;
    wire        st_keep, st_g;
    wire [2:0]  st_lg, st_m;
    wire [1:0]  st_nw;
    wire [11:0] st_b;
    assign {st_keep, st_g, st_lg, st_nw, st_m, st_b} = scfg_q;
    reg  [5:0]  st_tile_q;
    reg  [2:0]  st_grp_q;
    reg         st_v_q, st1_v_q, st2_v_q;
    reg  [3:0]  st_lane_q, st1_lane_q;
    reg  [6:0]  wpix_q;
    reg  [9:0]  wra_q;
    reg  [11:0] wrb_q;
    reg  [31:0] wr2_q;
    wire [4:0]  st_y    = row_of({st_tile_q, st_lane_q}, st_lg);
    wire        st_fin  = st_v_q && (st_grp_q == nw_m1(st_nw));          // last group of the tile
    // the last word is written before a tile that waited for this pulse can read
    assign      stored    = st_fin && st_lane_q == 4'd9;
    assign      view_done = st_fin && st_lane_q == 4'd15 && !st_keep;    // the last layer is not stored
    always @(posedge clk_sys) begin
        if (restart) begin
            st_v_q    <= 1'b0;
            st_lane_q <= 4'd0;
            st1_v_q   <= 1'b0;
            st2_v_q   <= 1'b0;
            st_we_q   <= 2'd0;
        end else begin
            if (grp_q[16])                st_v_q <= 1'b1;
            else if (st_lane_q == 4'd15)  st_v_q <= 1'b0;
            if (st_v_q) st_lane_q <= st_lane_q + 4'd1;
            st1_v_q <= st_v_q;
            st2_v_q <= st1_v_q;
            st_we_q <= {st2_v_q && st_keep && st_g, st2_v_q && st_keep && !st_g};
        end
        if (grp_q[16]) begin
            for (i = 0; i < 16; i = i + 1) hold_q[i] <= res[i];
            scfg_q    <= store_cfg(op_d_q[16][3:0]);
            st_tile_q <= op_d_q[16][9:4];
            st_grp_q  <= oc_d_q[16][6:4];
        end
        wpix_q     <= slot_of(col_of({st_tile_q, st_lane_q}, st_lg), st_y[2:0] & st_m, st_lg);
        st1_lane_q <= st_lane_q;
        wra_q      <= term_a(wpix_q, st_nw);
        wrb_q      <= {4'd0, term_b(wpix_q, st_nw)} + st_b;
        wr2_q      <= hold_q[st1_lane_q];
        st_addr_q  <= {2'd0, wra_q} + wrb_q + {9'd0, st_grp_q};
        st_data_q  <= wr2_q;
    end

    // ------------------------------------------------------------------ head
    // score[c] = bias[c] + sum over channels of weight[c] * (sum of the 16 pixels of the channel).
    // The last layer finishes one channel every 16 cycles, so one shift-and-add unit takes the four
    // classes one after the other: three cycles for the base-4 digits of the channel sum (0..48),
    // the fourth for the accumulator. The accumulators form a ring, class 0 is first again after
    // every channel.
    function [4:0] pop16;
        input [15:0] v;
        integer n;
        begin
            pop16 = 5'd0;
            for (n = 0; n < 16; n = n + 1) pop16 = pop16 + {4'd0, v[n]};
        end
    endfunction
    (* rom_style = "distributed" *) reg signed [15:0] head_b [0:3];
    initial $readmemh("head_b.mem", head_b);
    wire [15:0] ev, od;              // newest result of the 16 PEs
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_plane
            assign ev[g] = res[g][30];
            assign od[g] = res[g][31];
        end
    endgenerate
    reg  [4:0]  pe_q, po_q;          // s17
    reg  [5:0]  sum_q;               // channel sum, held for 16 cycles
    reg  [31:0] hw_q;                // its four weights
    reg         hld_q, hrun_q;
    reg  [3:0]  hph_q;               // class, digit
    wire [1:0]  digit  = (hph_q[1:0] == 2'd0) ? sum_q[5:4] : (hph_q[1:0] == 2'd1) ? sum_q[3:2] : sum_q[1:0];
    wire signed [9:0] hw_s = {{2{hw_q[{hph_q[3:2], 3'd7}]}}, hw_q[{hph_q[3:2], 3'd0} +: 8]};
    reg signed [9:0]  prod_q;        // weight * digit
    reg signed [13:0] part_q;        // weight * sum, |..| <= 127 * 48
    reg         hv_q, hadd_q;
    reg  [1:0]  hd1_q;
    wire        h_bias = (state_q == S_HEAD) && !hrun_q && !hv_q && !hadd_q;
    reg signed [18:0] acc_q [0:3];   // range checked by python/r3/gen.py
    wire signed [15:0] bias = head_b[cnt_q];
    wire signed [18:0] addend = h_bias ? {{3{bias[15]}}, bias} : {{5{part_q[13]}}, part_q};
    always @(posedge clk_sys) begin
        pe_q  <= pop16(ev);
        po_q  <= pop16(od);
        hld_q <= !clr_q && last_q[16] && head_q[16];
        if (hld_q) begin
            sum_q <= {1'b0, pe_q} + {po_q, 1'b0};
            hw_q  <= tw_q[31:0];
        end
        if (clr_q)               hrun_q <= 1'b0;
        else if (hld_q)          hrun_q <= 1'b1;
        else if (hph_q == 4'd15) hrun_q <= 1'b0;
        hph_q  <= (hld_q || !hrun_q) ? 4'd0 : hph_q + 4'd1;
        hv_q   <= !clr_q && hrun_q && hph_q[1:0] != 2'd3;
        hd1_q  <= hph_q[1:0];
        prod_q <= (digit[0] ? hw_s : 10'sd0) + (digit[1] ? (hw_s <<< 1) : 10'sd0);
        if (hv_q) part_q <= ((hd1_q == 2'd0) ? 14'sd0 : (part_q <<< 2)) + {{4{prod_q[9]}}, prod_q};
        hadd_q <= !clr_q && hv_q && hd1_q == 2'd2;
        if (state_q == S_IDLE) begin
            for (i = 0; i < 4; i = i + 1) acc_q[i] <= 19'sd0;
        end else if (hadd_q || h_bias || state_q == S_RANK) begin
            acc_q[0] <= acc_q[1];
            acc_q[1] <= acc_q[2];
            acc_q[2] <= acc_q[3];
            acc_q[3] <= (state_q == S_RANK) ? acc_q[0] : acc_q[0] + addend;
        end
    end
    assign scores = {acc_q[3], acc_q[2], acc_q[1], acc_q[0]};

    // ------------------------------------------------------------------ main control
    // S_RANK visits the four sums once, keeps the two largest and the label (ties keep the lower
    // class). S_DECIDE then compares their difference with the margin of this view.
    reg signed [18:0] best_q, second_q;
    reg        [18:0] margin_q;          // top1 - top2, never negative
    reg               enough_q;
    wire signed [18:0] rank = acc_q[0];
    reg               full_q;            // commit was seen for this image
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
                second_q <= (cnt_q == 2'd0) ? {1'b1, 18'd0} : best_q;
                label_q  <= cnt_q;
            end else if (rank > second_q) begin
                second_q <= rank;
            end
        end
    end
    always @(posedge clk_sys) begin
        if (clr_q) begin
            state_q <= S_IDLE;
            cnt_q   <= 2'd0;
            view_q  <= 2'd0;
            full_q  <= 1'b0;
        end else begin
            if (commit) full_q <= 1'b1;
            case (state_q)
                S_IDLE: if (wr_en && wr_addr == 12'd0) begin
                    state_q <= S_GO;
                    view_q  <= 2'd0;
                    full_q  <= 1'b0;
                end
                S_GO: state_q <= S_RUN;
                S_RUN: if (view_done) state_q <= S_HEAD;
                S_HEAD: if (h_bias) begin        // the head unit is idle: add the four biases
                    cnt_q <= cnt_q + 2'd1;
                    if (cnt_q == 2'd3) state_q <= S_RANK;
                end
                S_RANK: begin
                    cnt_q <= cnt_q + 2'd1;
                    if (cnt_q == 2'd3) state_q <= S_DECIDE;
                end
                S_DECIDE: begin      // margin_q, then enough_q, then the decision
                    if (cnt_q != 2'd2) cnt_q <= cnt_q + 2'd1;
                    else if (!stop || full_q) begin
                        cnt_q   <= 2'd0;
                        state_q <= stop ? S_RESULT : S_GO;
                        if (!stop) view_q <= view_q + 2'd1;
                    end
                end
                S_RESULT: if (out_ready) begin
                    state_q <= S_IDLE;
                    full_q  <= 1'b0;
                end
                default: state_q <= S_IDLE;
            endcase
        end
    end
endmodule
