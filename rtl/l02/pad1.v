// Zero padding of one pixel on every side of a W x H pixel stream.
// The output stream is (W+2) x (H+2) pixels in row order. Border pixels (zeros) are sent as
// soon as their turn comes, without waiting for input; inner pixels come from a small FIFO.
// So the top border of the next frame is sent right after the bottom border of this one.
// in_ready is low only when the FIFO is full. Behind a block that cannot be stalled (an OR
// pool) the input rate must leave room for the 2 border pixels per row (it does: a 2x2 pool
// gives at most one pixel every 2 cycles); a lost pixel would show as a mismatch in the test.
// out_valid / out_data are registered, one pixel per cycle at most.
module pad1 #(
    parameter W  = 32,
    parameter H  = 32,
    parameter DW = 21,
    parameter AW = 2                // FIFO depth 2^AW
) (
    input  wire          clk_sys,
    input  wire          rst,
    input  wire          in_valid,
    output wire          in_ready,
    input  wire [DW-1:0] in_data,
    output reg           out_valid,
    output reg  [DW-1:0] out_data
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
    localparam XW = clog2(W + 2);
    localparam YW = clog2(H + 2);
    localparam integer XL_I = W + 1;
    localparam integer YL_I = H + 1;
    localparam [XW-1:0] X_LAST = XL_I[XW-1:0];
    localparam [YW-1:0] Y_LAST = YL_I[YW-1:0];

    reg [DW-1:0] mem [0:(1 << AW) - 1];
    reg [AW-1:0] wp_q, rp_q;
    reg [AW:0]   n_q;
    reg [XW-1:0] x_q;
    reg [YW-1:0] y_q;

    wire border = (x_q == {XW{1'b0}}) || (x_q == X_LAST) || (y_q == {YW{1'b0}}) || (y_q == Y_LAST);
    wire push   = in_valid && in_ready;
    wire pop    = !border && (n_q != {(AW + 1){1'b0}});
    wire emit   = border || pop;
    assign in_ready = (n_q != (1 << AW));

    always @(posedge clk_sys) begin
        if (push) mem[wp_q] <= in_data;
        out_data <= border ? {DW{1'b0}} : mem[rp_q];
        if (rst) begin
            wp_q      <= {AW{1'b0}};
            rp_q      <= {AW{1'b0}};
            n_q       <= {(AW + 1){1'b0}};
            x_q       <= {XW{1'b0}};
            y_q       <= {YW{1'b0}};
            out_valid <= 1'b0;
        end else begin
            out_valid <= emit;
            if (push) wp_q <= wp_q + 1'b1;
            if (pop)  rp_q <= rp_q + 1'b1;
            n_q <= n_q + {{AW{1'b0}}, push} - {{AW{1'b0}}, pop};
            if (emit) begin
                if (x_q == X_LAST) begin
                    x_q <= {XW{1'b0}};
                    y_q <= (y_q == Y_LAST) ? {YW{1'b0}} : y_q + 1'b1;
                end else begin
                    x_q <= x_q + 1'b1;
                end
            end
        end
    end
endmodule
