// Fully connected layer (no ReLU) + argmax, bit-exact with golden.infer:
// logit[o] = b[o] + sum_i x[i] * w[o][i], i = c*NPIX + p (PyTorch flatten of C x 2 x 2),
// label = first index of the largest logit (smallest index on ties).
// Input : NPIX pooled pixels (row order), C channels each, channel c at in_data[c*8 +: 8].
//         A pixel is held on in_data (valid/ready rule) while its NO*C products are
//         computed, then it is accepted (in_ready high for one cycle).
// Output: label and the NO int32 logits, one transfer per frame.
// One multiplier (one DSP48E1): NPIX * NO * C cycles per frame (1,024 for 4 x 4 x 64).
module fc_argmax #(
    parameter NPIX  = 4,
    parameter C     = 64,
    parameter NO    = 4,
    parameter WFILE = "fc_w.mem",     // int8, [o][i], one per line
    parameter BFILE = "fc_b.mem"      // int32 per output
) (
    input  wire              clk_sys,
    input  wire              rst,
    input  wire              in_valid,
    output wire              in_ready,
    input  wire [C*8-1:0]    in_data,
    output reg               out_valid,
    input  wire              out_ready,
    output reg  [1:0]        out_label,
    output reg  [NO*32-1:0]  out_logits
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

    localparam NI = C * NPIX;
    localparam RD = NO * NI;
    localparam AW = (clog2(RD) < 1) ? 1 : clog2(RD);
    localparam OW = (clog2(NO) < 1) ? 1 : clog2(NO);
    localparam CW = (clog2(C) < 1) ? 1 : clog2(C);
    localparam PW = (clog2(NPIX) < 1) ? 1 : clog2(NPIX);

    reg [7:0]  wrom [0:RD-1];
    reg [31:0] brom [0:NO-1];
    initial begin
        $readmemh(WFILE, wrom);
        $readmemh(BFILE, brom);
    end

    localparam S_IDLE = 3'd0, S_RUN = 3'd1, S_ACK = 3'd2, S_DRAIN = 3'd3, S_ARG = 3'd4;
    reg [2:0]    state_q;
    reg [OW-1:0] o_q;
    reg [CW-1:0] c_q;
    reg [PW-1:0] p_q;
    wire step_last = (o_q == NO - 1) && (c_q == C - 1);
    assign in_ready = (state_q == S_ACK);

    // ---------------------------------------------------------------- s0: weight + input byte
    wire [AW-1:0] addr = o_q * NI + c_q * NPIX + p_q;
    reg  [7:0]    w_q, x_q;
    reg           v1_q, f1_q;
    reg [OW-1:0]  o1_q;
    always @(posedge clk_sys) begin
        w_q  <= wrom[addr];
        x_q  <= in_data[c_q*8 +: 8];
        f1_q <= (p_q == 0) && (c_q == 0);
        o1_q <= o_q;
    end

    // ---------------------------------------------------------------- s1: product (DSP48E1)
    wire signed [8:0]  a = {1'b0, x_q};
    wire signed [7:0]  b = w_q;
    (* use_dsp = "yes" *) wire signed [16:0] p_w = a * b;
    reg signed [16:0]  prod_q;
    reg                v2_q, f2_q;
    reg [OW-1:0]       o2_q;
    always @(posedge clk_sys) begin
        prod_q <= p_w;
        f2_q   <= f1_q;
        o2_q   <= o1_q;
    end

    // ---------------------------------------------------------------- s2: accumulate
    reg [31:0] acc_q [0:NO-1];
    always @(posedge clk_sys) begin
        if (v2_q)
            acc_q[o2_q] <= (f2_q ? brom[o2_q] : acc_q[o2_q]) + {{15{prod_q[16]}}, prod_q};
    end

    // ---------------------------------------------------------------- argmax
    wire [NO*32-1:0] acc_vec;
    genvar g;
    generate
        for (g = 0; g < NO; g = g + 1) begin : g_acc
            assign acc_vec[g*32 +: 32] = acc_q[g];
        end
    endgenerate

    reg [OW-1:0]       best_w;
    reg signed [31:0]  bestv_w;
    integer k;
    always @* begin
        best_w  = {OW{1'b0}};
        bestv_w = acc_vec[31:0];
        for (k = 1; k < NO; k = k + 1)
            if ($signed(acc_vec[k*32 +: 32]) > bestv_w) begin   // strict: first max wins
                best_w  = k;
                bestv_w = acc_vec[k*32 +: 32];
            end
    end

    always @(posedge clk_sys) begin
        if (state_q == S_ARG && (!out_valid || out_ready)) begin
            out_label  <= best_w;
            out_logits <= acc_vec;
        end
    end

    // ---------------------------------------------------------------- control
    always @(posedge clk_sys) begin
        if (rst) begin
            state_q   <= S_IDLE;
            o_q       <= {OW{1'b0}};
            c_q       <= {CW{1'b0}};
            p_q       <= {PW{1'b0}};
            v1_q      <= 1'b0;
            v2_q      <= 1'b0;
            out_valid <= 1'b0;
        end else begin
            v1_q <= (state_q == S_RUN);
            v2_q <= v1_q;
            if (out_valid && out_ready) out_valid <= 1'b0;
            case (state_q)
                S_IDLE: if (in_valid) state_q <= S_RUN;
                S_RUN: begin
                    if (step_last) begin
                        o_q <= {OW{1'b0}};
                        c_q <= {CW{1'b0}};
                        state_q <= S_ACK;
                    end else if (c_q == C - 1) begin
                        c_q <= {CW{1'b0}};
                        o_q <= o_q + 1'b1;
                    end else begin
                        c_q <= c_q + 1'b1;
                    end
                end
                S_ACK: begin                       // in_ready = 1: pixel accepted
                    if (p_q == NPIX - 1) begin
                        p_q <= {PW{1'b0}};
                        state_q <= S_DRAIN;
                    end else begin
                        p_q <= p_q + 1'b1;
                        state_q <= S_IDLE;
                    end
                end
                S_DRAIN: if (!v1_q && !v2_q) state_q <= S_ARG;
                default: begin                     // S_ARG
                    if (!out_valid || out_ready) begin
                        out_valid <= 1'b1;
                        state_q   <= S_IDLE;
                    end
                end
            endcase
        end
    end
endmodule
