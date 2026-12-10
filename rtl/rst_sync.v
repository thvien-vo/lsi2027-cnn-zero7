// Reset generator for the clk_sys domain (spec section 5).
// locked (from the MMCM, asynchronous to clk_sys) passes through a 2-FF synchronizer; rst is
// held high while the synchronized locked is low and for HOLD more cycles after it goes high
// (rst high for HOLD + 1 cycles after locked is seen). If locked falls, rst rises again at once
// (within the 2-cycle synchronizer delay) and the count restarts.
// This block creates the reset, so it has no reset input: its registers start from their
// INIT values (rst = 1 at configuration).
module rst_sync #(
    parameter HOLD = 16
) (
    input  wire clk_sys,
    input  wire locked,
    output wire rst
);
    function integer clog2;
        input integer v;
        integer r;
        begin
            r = 0;
            while ((1 << r) < v) r = r + 1;
            clog2 = r;
        end
    endfunction

    localparam CW = clog2(HOLD + 1);
    localparam integer HOLD_I = HOLD;
    localparam [CW-1:0] HOLD_C = HOLD_I[CW-1:0];

    // INIT values are the configuration (power-up) state; they are intended here because this
    // block is the source of the reset and cannot be reset itself
    /* verilator lint_off PROCASSINIT */
    (* ASYNC_REG = "TRUE" *) reg l1_q = 1'b0;
    (* ASYNC_REG = "TRUE" *) reg l2_q = 1'b0;
    reg [CW-1:0] cnt_q = {CW{1'b0}};
    reg          rst_q = 1'b1;
    /* verilator lint_on PROCASSINIT */

    always @(posedge clk_sys) begin
        l1_q <= locked;
        l2_q <= l1_q;
        if (!l2_q) begin
            cnt_q <= {CW{1'b0}};
            rst_q <= 1'b1;
        end else if (cnt_q != HOLD_C) begin
            cnt_q <= cnt_q + 1'b1;
            rst_q <= 1'b1;
        end else begin
            rst_q <= 1'b0;
        end
    end

    assign rst = rst_q;
endmodule
