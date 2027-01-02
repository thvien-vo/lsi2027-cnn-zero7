// Three-input adder in one carry chain: one LUT per bit holds the full adder of a, b, c (sum bit and
// carry bit) and the carry chain adds the sum and the shifted carries. W + 1 LUTs, no register.
// Vivado builds small a + b + c in two LUT levels instead, hence the primitives.
module add3_r4 #(
    parameter W = 6
) (
    input  wire [W-1:0] a,
    input  wire [W-1:0] b,
    input  wire [W-1:0] c,
    output wire [W+1:0] y
);
    localparam N = (W + 4) / 4;              // CARRY4 for W + 1 positions
    wire [W:0]     m;                        // m[i + 1] = carry bit of position i
    wire [4*N-1:0] s, di, o, co;
    assign m[0] = 1'b0;
    genvar i;
    generate
        for (i = 0; i < W; i = i + 1) begin : g_bit
            LUT6_2 #(.INIT(64'h69966996E8E8E8E8)) u_fa (
                .I0(a[i]), .I1(b[i]), .I2(c[i]), .I3(m[i]), .I4(1'b0), .I5(1'b1), .O6(s[i]), .O5(m[i+1]));
            assign di[i] = m[i];
        end
        assign s[W]  = m[W];
        assign di[W] = 1'b0;
        for (i = W + 1; i < 4 * N; i = i + 1) begin : g_pad
            assign s[i]  = 1'b0;
            assign di[i] = 1'b0;
        end
        for (i = 0; i < N; i = i + 1) begin : g_c
            if (i == 0) begin : g_0
                CARRY4 u_c (.CI(1'b0), .CYINIT(1'b0), .DI(di[3:0]), .S(s[3:0]), .O(o[3:0]), .CO(co[3:0]));
            end else begin : g_n
                CARRY4 u_c (.CI(co[4*i-1]), .CYINIT(1'b0), .DI(di[4*i +: 4]), .S(s[4*i +: 4]),
                            .O(o[4*i +: 4]), .CO(co[4*i +: 4]));
            end
        end
    endgenerate
    assign y = {co[W], o[W:0]};
endmodule
