// P parallel multiply-accumulate lanes: acc[p] += w[p] * x (int8 weight x uint8 pixel).
// Each lane is one DSP48E1: multiplier register (stage 1, M) and accumulator register
// (stage 2, P). When in_first is set the lane loads bias + w*x instead of acc + w*x: the
// bias register maps to the C input and the DSP Z multiplexer selects C or P (dynamic OPMODE).
// use_dsp = "yes": without it Vivado builds these small 8x9-bit products in LUTs.
// The accumulator has int32 semantics (spec section 3); the worst case of the baseline
// network is below 2^22, so it never overflows.
// Timing: inputs sampled at edge 1; out_acc is updated at edge 2. out_last is high during the
// cycle after the edge that accumulated the last term (in_last), while out_acc holds the sums.
(* use_dsp = "yes" *)
module mac_array #(
    parameter P = 8
) (
    input  wire              clk_sys,
    input  wire              rst,
    input  wire              in_valid,
    input  wire              in_first,
    input  wire              in_last,
    input  wire [P*8-1:0]    in_w,      // lane p: in_w[8p +: 8], int8
    input  wire [7:0]        in_x,      // uint8 pixel, shared by all lanes
    input  wire [P*32-1:0]   in_bias,   // lane p: in_bias[32p +: 32], int32
    output reg               out_last,
    output wire [P*32-1:0]   out_acc    // lane p: out_acc[32p +: 32], int32
);
    // control pipeline (reset)
    reg v1_q, f1_q, l1_q;
    always @(posedge clk_sys) begin
        if (rst) begin
            v1_q     <= 1'b0;
            f1_q     <= 1'b0;
            l1_q     <= 1'b0;
            out_last <= 1'b0;
        end else begin
            v1_q     <= in_valid;
            f1_q     <= in_first;
            l1_q     <= in_last;
            out_last <= v1_q && l1_q;
        end
    end

    genvar p;
    generate
        for (p = 0; p < P; p = p + 1) begin : g_lane
            wire signed [7:0]  w_w = in_w[8*p +: 8];
            wire signed [8:0]  x_w = {1'b0, in_x};
            wire signed [31:0] b_w = in_bias[32*p +: 32];

            // datapath registers (DSP M and P registers), no reset
            reg signed [16:0] m_q;
            reg signed [31:0] b_q;
            reg signed [31:0] acc_q;

            always @(posedge clk_sys) begin
                m_q <= w_w * x_w;
                b_q <= b_w;
                if (v1_q) begin
                    if (f1_q) acc_q <= b_q + {{15{m_q[16]}}, m_q};
                    else      acc_q <= acc_q + {{15{m_q[16]}}, m_q};
                end
            end

            assign out_acc[32*p +: 32] = acc_q;
        end
    endgenerate
endmodule
