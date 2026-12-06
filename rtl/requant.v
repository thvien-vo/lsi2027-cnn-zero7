// Requantization: y = clamp((acc * M + (n > 0 ? 2^(n-1) : 0)) >>> n, 0, 255).
// acc is a signed 25-bit accumulator (bias already included), M is an unsigned
// 16-bit multiplier (zero-extended to a signed 18-bit operand), n is 0..31.
// The signed 25x18 multiply plus the rounding constant maps onto one DSP48E1.
// Latency: 4 clock cycles from in_valid to out_valid.
module requant (
    input  wire               clk_sys,
    input  wire               rst,
    input  wire               in_valid,
    input  wire signed [24:0] acc,
    input  wire        [15:0] m,
    input  wire        [4:0]  n,
    output reg                out_valid,
    output reg         [7:0]  y_q
);
    // stage 1: operand registers (DSP A, B, C input registers)
    reg signed [24:0] a_q;
    reg signed [17:0] b_q;
    reg signed [47:0] rnd_q;
    reg        [4:0]  n1_q;
    reg               v1_q;

    // stage 2: multiplier register
    reg signed [42:0] prod_q;
    reg signed [47:0] rnd2_q;
    reg        [4:0]  n2_q;
    reg               v2_q;

    // stage 3: accumulate rounding constant (DSP P register)
    reg signed [47:0] sum_q;
    reg        [4:0]  n3_q;
    reg               v3_q;

    always @(posedge clk_sys) begin
        a_q   <= acc;
        b_q   <= {2'b00, m};
        rnd_q <= (n == 5'd0) ? 48'sd0 : (48'sd1 <<< (n - 5'd1));
        n1_q  <= n;

        prod_q <= a_q * b_q;
        rnd2_q <= rnd_q;
        n2_q   <= n1_q;

        sum_q <= {{5{prod_q[42]}}, prod_q} + rnd2_q;   // sign-extend 43 -> 48 bits
        n3_q  <= n2_q;
    end

    // valid pipeline: only the control bits are reset, datapath is not
    always @(posedge clk_sys) begin
        if (rst) begin
            v1_q      <= 1'b0;
            v2_q      <= 1'b0;
            v3_q      <= 1'b0;
            out_valid <= 1'b0;
        end else begin
            v1_q      <= in_valid;
            v2_q      <= v1_q;
            v3_q      <= v2_q;
            out_valid <= v3_q;
        end
    end

    wire signed [47:0] shifted_w = sum_q >>> n3_q;

    always @(posedge clk_sys) begin
        if (shifted_w < 48'sd0)        y_q <= 8'd0;
        else if (shifted_w > 48'sd255) y_q <= 8'd255;
        else                           y_q <= shifted_w[7:0];
    end
endmodule
