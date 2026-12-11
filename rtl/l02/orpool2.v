// 2x2 OR pooling, stride 2, on a stream of C-bit pixels (one bit per channel);
// bit-exact with l02_golden.or_pool. Same scan as rtl/maxpool2.v (M04.1) but on bits and
// without back-pressure: every in_valid pixel is accepted, the output is a one-cycle pulse.
// Input : W x H pixels in row order. Output: (W/2) x (H/2) pixels; an odd last row/column is dropped.
// Row 2k  : the OR of each horizontal pair is stored in a W/2-entry row buffer.
// Row 2k+1: the OR of the pair is OR-ed with the stored value and sent out.
module orpool2 #(
    parameter W = 30,
    parameter H = 30,
    parameter C = 64
) (
    input  wire         clk_sys,
    input  wire         rst,
    input  wire         in_valid,
    input  wire [C-1:0] in_data,
    output reg          out_valid,
    output reg  [C-1:0] out_data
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

    localparam WO = W / 2;
    localparam CW = (clog2(W) < 1) ? 1 : clog2(W);
    localparam RW = (clog2(H) < 1) ? 1 : clog2(H);
    localparam BW = (clog2(WO) < 1) ? 1 : clog2(WO);
    localparam [CW-1:0] COL_LAST = W - 1;
    localparam [RW-1:0] ROW_LAST = H - 1;
    localparam [CW:0]   COL_END  = 2 * WO;          // first dropped column (= W when W is even)
    localparam [RW:0]   ROW_END  = 2 * (H / 2);

    reg [CW-1:0] col_q;
    reg [RW-1:0] row_q;

    wire in_pool = ({1'b0, col_q} < COL_END) && ({1'b0, row_q} < ROW_END);
    wire col_odd = col_q[0];
    wire row_odd = row_q[0];

    reg  [C-1:0] left_q;
    (* ram_style = "distributed" *) reg [C-1:0] rowbuf [0:WO-1];
    wire [BW-1:0] bidx  = col_q[BW:1];
    wire [C-1:0]  hor_w = in_data | left_q;
    wire [C-1:0]  above = rowbuf[bidx];

    always @(posedge clk_sys) begin
        if (in_valid && in_pool && !col_odd) left_q <= in_data;
        if (in_valid && in_pool && col_odd && !row_odd) rowbuf[bidx] <= hor_w;
        if (in_valid && in_pool && col_odd && row_odd) out_data <= hor_w | above;
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            col_q     <= {CW{1'b0}};
            row_q     <= {RW{1'b0}};
            out_valid <= 1'b0;
        end else begin
            out_valid <= in_valid && in_pool && col_odd && row_odd;
            if (in_valid) begin
                if (col_q == COL_LAST) begin
                    col_q <= {CW{1'b0}};
                    row_q <= (row_q == ROW_LAST) ? {RW{1'b0}} : row_q + 1'b1;
                end else begin
                    col_q <= col_q + 1'b1;
                end
            end
        end
    end
endmodule
