// Test-only stall gate for a valid/ready junction (used by cnn_core when STALL_TEST = 1).
// stall = 1 blocks the transfer, but only while the downstream side has not yet seen valid:
// once dn_valid has been shown without a transfer it stays high until the transfer, so the
// downstream side always sees a stream that keeps the valid-stability rule (spec v6, section 4).
// The data bus is not touched (the upstream block holds it until the transfer).
module stream_stall (
    input  wire clk_sys,
    input  wire rst,
    input  wire stall,
    input  wire up_valid,
    output wire up_ready,
    output wire dn_valid,
    input  wire dn_ready
);
    reg  shown_q;                       // dn_valid was high in the last cycle, no transfer
    wire pass = !stall || shown_q;

    assign dn_valid = up_valid && pass;
    assign up_ready = dn_ready && pass;

    always @(posedge clk_sys) begin
        if (rst) shown_q <= 1'b0;
        else     shown_q <= dn_valid && !dn_ready;
    end
endmodule
