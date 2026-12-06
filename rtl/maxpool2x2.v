// 2x2 max pooling, stride 2, on a pixel stream; bit-exact with golden.maxpool2.
// Input : W x H pixels in row order, C channels (uint8), channel c at in_data[c*8 +: 8].
// Output: (W/2) x (H/2) pixels in row order; an odd last row/column is dropped.
// Row 2k: the max of each horizontal pair is stored in a W/2-entry row buffer.
// Row 2k+1: the max of the pair is compared with the stored value and sent out.
// One output register; a new pixel is accepted when that register is free.
module maxpool2x2 #(
    parameter W = 30,
    parameter H = 30,
    parameter C = 16
) (
    input  wire           clk_sys,
    input  wire           rst,
    input  wire           in_valid,
    output wire           in_ready,
    input  wire [C*8-1:0] in_data,
    output reg            out_valid,
    input  wire           out_ready,
    output reg  [C*8-1:0] out_data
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
    // sized constants: computed as 32-bit integers, then cut to the counter width
    localparam integer W_LAST_I = W - 1;
    localparam integer H_LAST_I = H - 1;
    localparam [CW-1:0] W_LAST = W_LAST_I[CW-1:0];
    localparam [RW-1:0] H_LAST = H_LAST_I[RW-1:0];
    localparam W_ODD = W % 2;
    localparam H_ODD = H % 2;

    reg [CW-1:0] col_q;
    reg [RW-1:0] row_q;
    assign in_ready = !out_valid || out_ready;
    wire push = in_valid && in_ready;

    wire col_last = (col_q == W_LAST);
    wire row_last = (row_q == H_LAST);
    // an odd last column / row is dropped (spec section 2, golden.maxpool2)
    wire in_pool  = !((W_ODD != 0) && col_last) && !((H_ODD != 0) && row_last);
    wire col_odd = col_q[0];
    wire row_odd = row_q[0];

    // horizontal pair: left pixel held, right pixel gives the pair max
    reg  [C*8-1:0] left_q;
    reg  [C*8-1:0] hmax_w;
    reg  [C*8-1:0] vmax_w;
    (* ram_style = "distributed" *) reg [C*8-1:0] rowbuf [0:WO-1];
    wire [BW-1:0]  bidx = col_q[CW-1:1];
    wire [C*8-1:0] above = rowbuf[bidx];

    integer c;
    always @* begin
        for (c = 0; c < C; c = c + 1) begin
            hmax_w[c*8 +: 8] = (in_data[c*8 +: 8] > left_q[c*8 +: 8]) ? in_data[c*8 +: 8]
                                                                        : left_q[c*8 +: 8];
            vmax_w[c*8 +: 8] = (hmax_w[c*8 +: 8] > above[c*8 +: 8]) ? hmax_w[c*8 +: 8]
                                                                    : above[c*8 +: 8];
        end
    end

    always @(posedge clk_sys) begin
        if (push && in_pool && !col_odd) left_q <= in_data;
        if (push && in_pool && col_odd && !row_odd) rowbuf[bidx] <= hmax_w;
        if (push && in_pool && col_odd && row_odd) out_data <= vmax_w;
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            col_q     <= {CW{1'b0}};
            row_q     <= {RW{1'b0}};
            out_valid <= 1'b0;
        end else begin
            if (out_valid && out_ready) out_valid <= 1'b0;
            if (push) begin
                if (in_pool && col_odd && row_odd) out_valid <= 1'b1;
                if (col_last) begin
                    col_q <= {CW{1'b0}};
                    row_q <= row_last ? {RW{1'b0}} : row_q + 1'b1;
                end else begin
                    col_q <= col_q + 1'b1;
                end
            end
        end
    end
endmodule
