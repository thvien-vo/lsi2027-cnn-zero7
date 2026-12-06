// 3x3 sliding window over a pixel stream (no padding).
// One pixel is accepted whenever in_en is high. The cycle after the push of
// pixel (row, col) with row >= 2 and col >= 2, out_valid is high for one cycle
// and out_data holds the window whose bottom-right pixel is that pixel.
// out_data packs the 9 pixels as {ky,kx} -> out_data[(ky*3+kx)*DW +: DW],
// ky = 0 is the oldest (top) row, kx = 0 the oldest (left) column.
module window3x3 #(
    parameter W  = 32,
    parameter H  = 32,
    parameter DW = 24
) (
    input  wire            clk_sys,
    input  wire            rst,
    input  wire            in_en,
    input  wire [DW-1:0]   in_data,
    output reg             out_valid,
    output wire [9*DW-1:0] out_data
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

    localparam AW = (clog2(W) < 1) ? 1 : clog2(W);
    localparam RW = (clog2(H) < 1) ? 1 : clog2(H);

    reg [AW-1:0] col_q;
    reg [RW-1:0] row_q;

    wire [DW-1:0] row2_w;
    wire [DW-1:0] row1_w;

    line_buffer #(.W(W), .DW(DW), .AW(AW)) u_lb (
        .clk_sys(clk_sys),
        .en     (in_en),
        .addr   (col_q),
        .din    (in_data),
        .row2_q (row2_w),
        .row1_q (row1_w)
    );

    // column shift registers: c0 oldest ... c2 newest, each {row2,row1,row0}
    reg [DW-1:0] c0_r2_q, c0_r1_q, c0_r0_q;
    reg [DW-1:0] c1_r2_q, c1_r1_q, c1_r0_q;
    reg [DW-1:0] c2_r2_q, c2_r1_q, c2_r0_q;

    localparam integer W_LAST_I = W - 1;
    localparam integer H_LAST_I = H - 1;
    localparam [AW-1:0] W_LAST = W_LAST_I[AW-1:0];
    localparam [RW-1:0] H_LAST = H_LAST_I[RW-1:0];

    wire col_last = (col_q == W_LAST);
    wire row_last = (row_q == H_LAST);
    wire win_ok   = (row_q >= 2) && (col_q >= 2);

    always @(posedge clk_sys) begin
        if (rst) begin
            col_q     <= {AW{1'b0}};
            row_q     <= {RW{1'b0}};
            out_valid <= 1'b0;
        end else begin
            out_valid <= in_en && win_ok;
            if (in_en) begin
                if (col_last) begin
                    col_q <= {AW{1'b0}};
                    row_q <= row_last ? {RW{1'b0}} : row_q + 1'b1;
                end else begin
                    col_q <= col_q + 1'b1;
                end
            end
        end
    end

    // pixel data needs no reset
    always @(posedge clk_sys) begin
        if (in_en) begin
            c0_r2_q <= c1_r2_q; c0_r1_q <= c1_r1_q; c0_r0_q <= c1_r0_q;
            c1_r2_q <= c2_r2_q; c1_r1_q <= c2_r1_q; c1_r0_q <= c2_r0_q;
            c2_r2_q <= row2_w;  c2_r1_q <= row1_w;  c2_r0_q <= in_data;
        end
    end

    assign out_data = {c2_r0_q, c1_r0_q, c0_r0_q,
                       c2_r1_q, c1_r1_q, c0_r1_q,
                       c2_r2_q, c1_r2_q, c0_r2_q};
endmodule
