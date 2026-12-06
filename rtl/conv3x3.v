// 3x3 convolution, stride 1, no padding, + bias + ReLU/requantization (spec section 3).
// Input stream: one pixel (C_IN channels, channel ci in in_data[8ci +: 8]) per transfer,
// row order, valid/ready (spec section 4). Output stream: one uint8 value per transfer in the
// order row, column, output channel (HWC), (H-2) x (W-2) x C_OUT values per image.
//
// For each 3x3 window the C_OUT output channels are computed in G = C_OUT/P groups of P
// channels. A group takes K = 9*C_IN cycles; term k = (ci*3 + ky)*3 + kx (the order of the
// weight files). Weights come from the packed file convL_w_p{P}.mem (python/pack_weights.py):
// line g*K + k holds the P weights of channels g*P .. g*P+P-1, lane 0 in the low byte.
// The P sums of a finished group are copied to a shadow register and sent through one
// requant block (P cycles) while the next group accumulates, so this needs P <= K.
// The accumulator is truncated to 25-bit signed for requant (spec v4 section 3).
// DSP48E1: P MAC lanes + 1 requant.
module conv3x3 #(
    parameter W      = 32,
    parameter H      = 32,
    parameter C_IN   = 3,
    parameter C_OUT  = 16,
    parameter P      = 8,
    parameter W_FILE = "conv1_w_p8.mem",
    parameter B_FILE = "conv1_b.mem",
    parameter M_FILE = "conv1_m.mem",
    parameter N_FILE = "conv1_n.mem"
) (
    input  wire               clk_sys,
    input  wire               rst,
    input  wire               in_valid,
    output wire               in_ready,
    input  wire [C_IN*8-1:0]  in_data,
    output wire               out_valid,
    input  wire               out_ready,
    output wire [7:0]         out_data
);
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

    localparam K    = 9 * C_IN;
    localparam G    = C_OUT / P;
    localparam DW   = C_IN * 8;
    localparam FD   = 2 * P;                                   // output FIFO depth
    localparam CW   = (clog2(C_IN) < 1) ? 1 : clog2(C_IN);
    localparam GW   = (clog2(G) < 1) ? 1 : clog2(G);
    localparam RAW  = (clog2(G * K) < 1) ? 1 : clog2(G * K);
    localparam JW   = (clog2(P) < 1) ? 1 : clog2(P);
    localparam OW   = (clog2(C_OUT) < 1) ? 1 : clog2(C_OUT);
    localparam FW   = (clog2(FD) < 1) ? 1 : clog2(FD);
    localparam CRW  = clog2(FD + 1);

    // sized constants: computed as 32-bit integers, then cut to the counter width
    localparam integer CI_LAST_I = C_IN - 1;
    localparam integer G_LAST_I  = G - 1;
    localparam integer RA_LAST_I = G * K - 1;
    localparam integer J_LAST_I  = P - 1;
    localparam integer F_LAST_I  = FD - 1;
    localparam integer CR_FULL_I = FD;
    localparam integer CR_P_I    = P;
    localparam [CW-1:0]  CI_LAST = CI_LAST_I[CW-1:0];
    localparam [GW-1:0]  G_LAST  = G_LAST_I[GW-1:0];
    localparam [RAW-1:0] RA_LAST = RA_LAST_I[RAW-1:0];
    localparam [JW-1:0]  J_LAST  = J_LAST_I[JW-1:0];
    localparam [FW-1:0]  F_LAST  = F_LAST_I[FW-1:0];
    localparam [CRW-1:0] CR_FULL = CR_FULL_I[CRW-1:0];
    localparam [CRW-1:0] CR_P    = CR_P_I[CRW-1:0];

    // parameter checks: an unknown module stops elaboration in simulation and synthesis
    generate
        if ((C_OUT % P) != 0) begin : g_err_p_divides_c_out
            conv3x3_parameter_error_p_must_divide_c_out u_err ();
        end
        if (P > K) begin : g_err_p_le_k
            conv3x3_parameter_error_p_must_not_exceed_9_c_in u_err ();
        end
    endgenerate

    // ---------------------------------------------------------------- window
    wire             win_valid;
    wire [9*DW-1:0]  win_data;
    reg              run_q;
    wire             in_fire = in_valid && in_ready;

    // a pushed pixel that completes a window raises win_valid in the next cycle; no pixel is
    // accepted in that cycle nor while the window is being computed, so win_data stays stable
    assign in_ready = !run_q && !win_valid;

    window3x3 #(.W(W), .H(H), .DW(DW)) u_win (
        .clk_sys  (clk_sys),
        .rst      (rst),
        .in_en    (in_fire),
        .in_data  (in_data),
        .out_valid(win_valid),
        .out_data (win_data)
    );

    // ---------------------------------------------------------------- parameter memories
    (* rom_style = "block" *) reg [P*8-1:0] w_rom [0:G*K-1];
    reg [31:0] b_mem [0:C_OUT-1];
    reg [15:0] m_mem [0:C_OUT-1];
    reg [7:0]  n_mem [0:C_OUT-1];
    initial begin
        $readmemh(W_FILE, w_rom);
        $readmemh(B_FILE, b_mem);
        $readmemh(M_FILE, m_mem);
        $readmemh(N_FILE, n_mem);
    end

    // ---------------------------------------------------------------- issue control
    reg [1:0]     kx_q, ky_q;
    reg [CW-1:0]  ci_q;
    reg [GW-1:0]  g_q;
    reg [RAW-1:0] ra_q;              // weight ROM address = g*K + k
    reg [CRW-1:0] cred_q;            // free output FIFO slots not yet reserved

    wire k_first = (kx_q == 2'd0) && (ky_q == 2'd0) && (ci_q == {CW{1'b0}});
    wire k_last  = (kx_q == 2'd2) && (ky_q == 2'd2) && (ci_q == CI_LAST);
    wire g_last  = (g_q == G_LAST);
    wire issue   = run_q && (!k_first || (cred_q >= CR_P));
    wire start_g = issue && k_first;
    wire out_fire;

    always @(posedge clk_sys) begin
        if (rst) begin
            run_q  <= 1'b0;
            kx_q   <= 2'd0;
            ky_q   <= 2'd0;
            ci_q   <= {CW{1'b0}};
            g_q    <= {GW{1'b0}};
            ra_q   <= {RAW{1'b0}};
            cred_q <= CR_FULL;
        end else begin
            if (win_valid) run_q <= 1'b1;
            if (issue) begin
                ra_q <= (ra_q == RA_LAST) ? {RAW{1'b0}} : ra_q + 1'b1;
                if (kx_q != 2'd2) begin
                    kx_q <= kx_q + 2'd1;
                end else begin
                    kx_q <= 2'd0;
                    if (ky_q != 2'd2) begin
                        ky_q <= ky_q + 2'd1;
                    end else begin
                        ky_q <= 2'd0;
                        if (ci_q != CI_LAST) begin
                            ci_q <= ci_q + 1'b1;
                        end else begin
                            ci_q <= {CW{1'b0}};
                            if (g_last) begin
                                g_q   <= {GW{1'b0}};
                                run_q <= 1'b0;
                            end else begin
                                g_q <= g_q + 1'b1;
                            end
                        end
                    end
                end
            end
            cred_q <= cred_q - (start_g ? CR_P : {CRW{1'b0}}) + {{(CRW-1){1'b0}}, out_fire};
        end
    end

    // ---------------------------------------------------------------- stage 1: operands
    // pixel of term k: window position (ky, kx), channel ci
    wire [3:0]  pos_w = {2'b00, ky_q} * 4'd3 + {2'b00, kx_q};
    wire [31:0] xi_w  = {28'd0, pos_w} * C_IN + {{(32-CW){1'b0}}, ci_q};   // byte index in window
    wire [7:0]  x_w   = win_data[xi_w * 8 +: 8];

    reg [P*8-1:0] w1_q;
    reg [7:0]     x1_q;
    reg [GW-1:0]  g1_q;
    reg           v1_q, f1_q, l1_q;

    always @(posedge clk_sys) begin
        w1_q <= w_rom[ra_q];
        x1_q <= x_w;
        g1_q <= g_q;
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            v1_q <= 1'b0;
            f1_q <= 1'b0;
            l1_q <= 1'b0;
        end else begin
            v1_q <= issue;
            f1_q <= k_first;
            l1_q <= k_last;
        end
    end

    // bias of the P channels of group g1
    wire [P*32-1:0] bias_w;
    genvar p;
    generate
        for (p = 0; p < P; p = p + 1) begin : g_bias
            assign bias_w[32*p +: 32] = b_mem[g1_q * P + p];
        end
    endgenerate

    // ---------------------------------------------------------------- MAC lanes
    wire            mac_last;
    wire [P*32-1:0] mac_acc;

    mac_array #(.P(P)) u_mac (
        .clk_sys (clk_sys),
        .rst     (rst),
        .in_valid(v1_q),
        .in_first(f1_q),
        .in_last (l1_q),
        .in_w    (w1_q),
        .in_x    (x1_q),
        .in_bias (bias_w),
        .out_last(mac_last),
        .out_acc (mac_acc)
    );

    // ---------------------------------------------------------------- shadow + drain
    reg [P*32-1:0] sh_q;
    reg [GW-1:0]   gcnt_q;           // group index of the next finished group
    reg [GW-1:0]   gsh_q;            // group index held in sh_q
    reg            dr_q;             // draining sh_q
    reg [JW-1:0]   j_q;              // lane being drained

    always @(posedge clk_sys) begin
        if (mac_last) begin
            sh_q  <= mac_acc;
            gsh_q <= gcnt_q;
        end
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            gcnt_q <= {GW{1'b0}};
            dr_q   <= 1'b0;
            j_q    <= {JW{1'b0}};
        end else begin
            if (mac_last) begin
                gcnt_q <= (gcnt_q == G_LAST) ? {GW{1'b0}} : gcnt_q + 1'b1;
                dr_q   <= 1'b1;
                j_q    <= {JW{1'b0}};
            end else if (dr_q) begin
                j_q <= j_q + 1'b1;
                if (j_q == J_LAST) dr_q <= 1'b0;
            end
        end
    end

    // Bits not used by the hardware: drain_acc_w[31:25] (the testbench reads them to check that
    // every accumulator fits in 25 bits, spec v4) and ch_full_w[31:OW] (always 0, ch < C_OUT).
    /* verilator lint_off UNUSEDSIGNAL */
    wire [31:0]   drain_acc_w = sh_q[j_q * 32 +: 32];
    wire [31:0]   ch_full_w   = {{(32-GW){1'b0}}, gsh_q} * P + {{(32-JW){1'b0}}, j_q};
    /* verilator lint_on UNUSEDSIGNAL */
    wire [OW-1:0] ch_w        = ch_full_w[OW-1:0];

    wire       rq_valid;
    wire [7:0] rq_y;

    requant u_rq (
        .clk_sys  (clk_sys),
        .rst      (rst),
        .in_valid (dr_q),
        .acc      (drain_acc_w[24:0]),                         // spec v4: 25-bit signed
        .m        (m_mem[ch_w]),
        .n        (n_mem[ch_w][4:0]),
        .out_valid(rq_valid),
        .y_q      (rq_y)
    );

    // ---------------------------------------------------------------- output FIFO
    reg [7:0]    fifo [0:FD-1];
    reg [FW-1:0] wp_q, rp_q;
    reg [CRW-1:0] cnt_q;

    assign out_valid = (cnt_q != {CRW{1'b0}});
    assign out_data  = fifo[rp_q];
    assign out_fire  = out_valid && out_ready;

    always @(posedge clk_sys) begin
        if (rq_valid) fifo[wp_q] <= rq_y;
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            wp_q  <= {FW{1'b0}};
            rp_q  <= {FW{1'b0}};
            cnt_q <= {CRW{1'b0}};
        end else begin
            if (rq_valid) wp_q <= (wp_q == F_LAST) ? {FW{1'b0}} : wp_q + 1'b1;
            if (out_fire) rp_q <= (rp_q == F_LAST) ? {FW{1'b0}} : rp_q + 1'b1;
            cnt_q <= cnt_q + {{(CRW-1){1'b0}}, rq_valid} - {{(CRW-1){1'b0}}, out_fire};
        end
    end
endmodule
