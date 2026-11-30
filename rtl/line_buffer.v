// Two-row line buffer. On each accepted pixel (en) it returns, combinationally,
// the pixels of the two previous rows at the same column, and stores the new
// pixel for the next rows. Row r-2, row r-1 and the incoming pixel form one
// window column.
module line_buffer #(
    parameter W  = 32,          // image width in pixels
    parameter DW = 24,          // bits per pixel (C_IN * 8)
    parameter AW = 5            // address width, 2**AW >= W
) (
    input  wire          clk_sys,
    input  wire          en,    // a pixel is accepted this cycle
    input  wire [AW-1:0] addr,  // column of the accepted pixel
    input  wire [DW-1:0] din,
    output wire [DW-1:0] row2_q,  // same column, two rows above
    output wire [DW-1:0] row1_q   // same column, one row above
);
    (* ram_style = "distributed" *) reg [DW-1:0] mem_a [0:W-1];
    (* ram_style = "distributed" *) reg [DW-1:0] mem_b [0:W-1];

    assign row1_q = mem_a[addr];
    assign row2_q = mem_b[addr];

    always @(posedge clk_sys) begin
        if (en) begin
            mem_a[addr] <= din;
            mem_b[addr] <= mem_a[addr];
        end
    end
endmodule
