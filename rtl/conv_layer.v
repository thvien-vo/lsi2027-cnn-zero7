// One 3x3 convolution layer (stride 1, no padding) with per-channel requantization and
// ReLU (clamp 0..255), bit-exact with golden.conv3x3 + golden.requant.
//
// Input : one pixel per transfer (in_valid && in_ready), all C_IN channels, row order;
//         channel c at in_data[c*8 +: 8] (uint8).
// Output: one pixel per transfer (out_valid && out_ready), all C_OUT channels, row order;
//         channel o at out_data[o*8 +: 8] (uint8). (W-2) x (H-2) pixels per frame.
//
// Datapath: window3x3 gives the 3x3xC_IN window. For each window the engine issues
// C_OUT * G steps (G = C_IN / CP); each step multiplies 9*CP window bytes by 9*CP weights
// (one ROM word, see python/pack_weights.py), sums them and accumulates over the G groups of
// one output channel. The int32 sum (bias included) goes to requant (1 DSP48E1).
// No new pixel is accepted while a window is being processed, so the window registers stay
// stable and are read directly (no copy).
//
// Pipeline of one step: s0 ROM read + window slice -> s1 9*CP products -> s2 per-tap sums ->
// s3 window sum -> s4 accumulator -> requant (4 cycles) -> out_data.
// Cycles per window = C_OUT * G + 9 (fill/drain). Multipliers: 9*CP (uint8 x int8),
// built in LUTs (USE_DSP = 0, default) or in DSP48E1 slices (USE_DSP = 1).
module conv_layer #(
    parameter W      = 32,
    parameter H      = 32,
    parameter C_IN   = 3,
    parameter C_OUT  = 16,
    parameter CP     = 1,                 // input channels per step, must divide C_IN
    parameter WFILE  = "conv1_wp1.mem",   // packed weights, python/pack_weights.py
    parameter BFILE  = "conv1_b.mem",     // int32 bias per output channel
    parameter MFILE  = "conv1_m.mem",     // uint16 M per output channel
    parameter NFILE  = "conv1_n.mem",     // shift n per output channel
    parameter USE_DSP = 0                 // 0: multipliers in LUTs (default), 1: in DSP48E1
) (
    input  wire                 clk_sys,
    input  wire                 rst,
    input  wire                 in_valid,
    output wire                 in_ready,
    input  wire [C_IN*8-1:0]    in_data,
    output reg                  out_valid,
    input  wire                 out_ready,
    output reg  [C_OUT*8-1:0]   out_data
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

    localparam G    = C_IN / CP;          // steps per output channel
    localparam NK   = 9 * CP;             // products per step
    localparam WW   = NK * 8;             // ROM word width
    localparam RD   = C_OUT * G;          // ROM depth
    localparam AW   = (clog2(RD) < 1) ? 1 : clog2(RD);
    localparam OW   = (clog2(C_OUT) < 1) ? 1 : clog2(C_OUT);
    localparam GW   = (clog2(G) < 1) ? 1 : clog2(G);
    localparam PW   = 17;                 // uint8 x int8 product, signed
    localparam TW   = PW + clog2(CP);     // sum of CP products of one tap
    localparam SW   = TW + 4;             // sum of 9 taps
    localparam DW   = C_IN * 8;

    // ------------------------------------------------------------------ parameters
    reg [WW-1:0] wrom [0:RD-1];
    reg [31:0]   brom [0:C_OUT-1];
    reg [15:0]   mrom [0:C_OUT-1];
    reg [7:0]    nrom [0:C_OUT-1];
    initial begin
        $readmemh(WFILE, wrom);
        $readmemh(BFILE, brom);
        $readmemh(MFILE, mrom);
        $readmemh(NFILE, nrom);
    end

    // ------------------------------------------------------------------ window
    wire            win_v;
    wire [9*DW-1:0] win_d;

    localparam S_IDLE = 2'd0, S_PEND = 2'd1, S_RUN = 2'd2, S_DRAIN = 2'd3;
    reg  [1:0] state_q;

    assign in_ready = (state_q == S_IDLE) && !win_v;
    wire   push     = in_valid && in_ready;

    window3x3 #(.W(W), .H(H), .DW(DW)) u_win (
        .clk_sys  (clk_sys),
        .rst      (rst),
        .in_en    (push),
        .in_data  (in_data),
        .out_valid(win_v),
        .out_data (win_d)
    );

    // ------------------------------------------------------------------ control
    reg [AW-1:0] a_q;                     // ROM address = o * G + g
    reg [OW-1:0] o_q;
    reg [GW-1:0] g_q;
    reg [OW-1:0] r_q;                     // next output channel to be written
    wire out_free  = !out_valid || out_ready;
    wire step_glast = (g_q == G - 1);
    wire step_last  = (o_q == C_OUT - 1) && step_glast;
    wire issue      = (state_q == S_RUN);
    wire rq_v;                            // requant result valid
    wire [7:0] rq_y;
    wire res_last   = rq_v && (r_q == C_OUT - 1);

    always @(posedge clk_sys) begin
        if (rst) begin
            state_q <= S_IDLE;
            a_q <= {AW{1'b0}};
            o_q <= {OW{1'b0}};
            g_q <= {GW{1'b0}};
        end else begin
            case (state_q)
                S_IDLE:  if (win_v) state_q <= out_free ? S_RUN : S_PEND;
                S_PEND:  if (out_free) state_q <= S_RUN;
                S_RUN: begin
                    if (step_last) begin
                        state_q <= S_DRAIN;
                        a_q <= {AW{1'b0}};
                        o_q <= {OW{1'b0}};
                        g_q <= {GW{1'b0}};
                    end else begin
                        a_q <= a_q + 1'b1;
                        if (step_glast) begin
                            g_q <= {GW{1'b0}};
                            o_q <= o_q + 1'b1;
                        end else begin
                            g_q <= g_q + 1'b1;
                        end
                    end
                end
                default: if (res_last) state_q <= S_IDLE;   // S_DRAIN
            endcase
        end
    end

    // ------------------------------------------------------------------ s0: ROM + window slice
    // element k = t*CP + j of the step = window tap t, input channel g*CP + j
    wire [WW-1:0] slice_w;
    genvar t, j, k;
    generate
        for (t = 0; t < 9; t = t + 1) begin : g_slt
            for (j = 0; j < CP; j = j + 1) begin : g_slj
                assign slice_w[(t*CP + j)*8 +: 8] = win_d[(t*C_IN + j)*8 + g_q*(CP*8) +: 8];
            end
        end
    endgenerate

    reg [WW-1:0] rom_q, slice_q;
    reg          v1_q, f1_q, l1_q;
    reg [OW-1:0] o1_q;
    always @(posedge clk_sys) begin
        rom_q   <= wrom[a_q];
        slice_q <= slice_w;
        f1_q    <= (g_q == 0);
        l1_q    <= step_glast;
        o1_q    <= o_q;
    end

    // ------------------------------------------------------------------ s1: products
    reg [NK*PW-1:0] prod_q;
    generate
        for (k = 0; k < NK; k = k + 1) begin : g_mul
            wire signed [8:0]    a = {1'b0, slice_q[k*8 +: 8]};
            wire signed [7:0]    b = rom_q[k*8 +: 8];
            wire signed [PW-1:0] p;
            if (USE_DSP) begin : g_dsp
                // Vivado builds a 9x8 multiply in LUTs by default (about 30-40 LUTs each);
                // the DSP48E1 keeps the LUTs for M04 (rom_q/slice_q -> A/B reg, prod_q -> M reg)
                (* use_dsp = "yes" *) wire signed [PW-1:0] pm = a * b;
                assign p = pm;
            end else begin : g_lut
                // keep the DSP48E1 free for the rest of the design (M04: 74 of 80 DSP with USE_DSP = 1)
                (* use_dsp = "no" *) wire signed [PW-1:0] pl = a * b;
                assign p = pl;
            end
            always @(posedge clk_sys) prod_q[k*PW +: PW] <= p;
        end
    endgenerate
    reg          v2_q, f2_q, l2_q;
    reg [OW-1:0] o2_q;
    always @(posedge clk_sys) begin
        f2_q <= f1_q; l2_q <= l1_q; o2_q <= o1_q;
    end

    // ------------------------------------------------------------------ s2: per-tap sums
    reg [9*TW-1:0] tap_q;
    generate
        for (t = 0; t < 9; t = t + 1) begin : g_tap
            reg signed [TW-1:0] s;
            integer jj;
            always @* begin
                s = {TW{1'b0}};
                for (jj = 0; jj < CP; jj = jj + 1)
                    s = s + $signed(prod_q[(t*CP + jj)*PW +: PW]);
            end
            always @(posedge clk_sys) tap_q[t*TW +: TW] <= s;
        end
    endgenerate
    reg          v3_q, f3_q, l3_q;
    reg [OW-1:0] o3_q;
    always @(posedge clk_sys) begin
        f3_q <= f2_q; l3_q <= l2_q; o3_q <= o2_q;
    end

    // ------------------------------------------------------------------ s3: window sum
    reg signed [SW-1:0] sum_w;
    integer tt;
    always @* begin
        sum_w = {SW{1'b0}};
        for (tt = 0; tt < 9; tt = tt + 1)
            sum_w = sum_w + $signed(tap_q[tt*TW +: TW]);
    end
    reg signed [SW-1:0] sum_q;
    reg          v4_q, f4_q, l4_q;
    reg [OW-1:0] o4_q;
    always @(posedge clk_sys) begin
        sum_q <= sum_w;
        f4_q <= f3_q; l4_q <= l3_q; o4_q <= o3_q;
    end

    // ------------------------------------------------------------------ s4: accumulate over groups
    reg signed [31:0] acc_q;
    wire signed [31:0] acc_w = (f4_q ? $signed(brom[o4_q]) : acc_q) + sum_q;
    reg          rq_in_v_q;
    reg [OW-1:0] rq_o_q;
    always @(posedge clk_sys) begin
        if (v4_q) acc_q <= acc_w;
        rq_o_q <= o4_q;
    end

    // valid bits are the only reset control of the pipeline
    always @(posedge clk_sys) begin
        if (rst) begin
            v1_q <= 1'b0; v2_q <= 1'b0; v3_q <= 1'b0; v4_q <= 1'b0;
            rq_in_v_q <= 1'b0;
        end else begin
            v1_q <= issue;
            v2_q <= v1_q;
            v3_q <= v2_q;
            v4_q <= v3_q;
            rq_in_v_q <= v4_q && l4_q;
        end
    end

`ifndef SYNTHESIS
    // the requant stage takes a signed 25-bit accumulator (M02: |acc| < 2^22)
    always @(posedge clk_sys) begin
        if (!rst && v4_q && l4_q && (acc_w > 32'sd16777215 || acc_w < -32'sd16777216))
            $display("CONV_LAYER_ERROR accumulator %0d of channel %0d does not fit 25 bits", acc_w, o4_q);
    end
`endif

    // ------------------------------------------------------------------ requant (4 cycles)
    requant u_rq (
        .clk_sys  (clk_sys),
        .rst      (rst),
        .in_valid (rq_in_v_q),
        .acc      (acc_q[24:0]),
        .m        (mrom[rq_o_q]),
        .n        (nrom[rq_o_q][4:0]),
        .out_valid(rq_v),
        .y_q      (rq_y)
    );

    // ------------------------------------------------------------------ output pixel
    always @(posedge clk_sys) begin
        if (rq_v) out_data[r_q*8 +: 8] <= rq_y;
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            out_valid <= 1'b0;
            r_q       <= {OW{1'b0}};
        end else begin
            if (out_valid && out_ready) out_valid <= 1'b0;
            if (rq_v) begin
                if (r_q == C_OUT - 1) begin
                    r_q       <= {OW{1'b0}};
                    out_valid <= 1'b1;
                end else begin
                    r_q <= r_q + 1'b1;
                end
            end
        end
    end
endmodule
