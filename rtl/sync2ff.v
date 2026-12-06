// Two flip-flop synchronizer for W independent asynchronous inputs into the clk_sys domain.
// ASYNC_REG keeps both stages in the same slice, which shortens the path between them and
// gives the first stage almost a full cycle to resolve metastability.
// Only for level signals that are sampled (oversampled) by the receiver; it does not keep
// the bits of a multi-bit value consistent with each other.
module sync2ff #(
    parameter W = 1,
    parameter [W-1:0] RST_VAL = {W{1'b0}}
) (
    input  wire         clk_sys,
    input  wire         rst,
    input  wire [W-1:0] d_async,
    output wire [W-1:0] q
);
    (* ASYNC_REG = "TRUE" *) reg [W-1:0] s1_q;
    (* ASYNC_REG = "TRUE" *) reg [W-1:0] s2_q;

    always @(posedge clk_sys) begin
        if (rst) begin
            s1_q <= RST_VAL;
            s2_q <= RST_VAL;
        end else begin
            s1_q <= d_async;
            s2_q <= s1_q;
        end
    end

    assign q = s2_q;
endmodule
