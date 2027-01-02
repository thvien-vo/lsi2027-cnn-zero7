// Image buffer, 1,024 pixels x {B, G, R} (one BRAM36). Bytes arrive in HWC order from spi_frame;
// wr_addr = 0 restarts the pixel counter. Read latency is three cycles after raddr.
// rows_q counts the complete rows of the image that is being written (0..32).
module img_ram_r3 (
    input  wire        clk_sys,
    input  wire        rst,
    input  wire        wr_en,
    input  wire [11:0] wr_addr,
    input  wire [7:0]  wr_data,
    output wire [5:0]  rows_q,
    input  wire [9:0]  raddr,
    output reg  [23:0] rdata_q
);
    (* ram_style = "block" *) reg [23:0] mem [0:1023];
    reg [1:0]  lane_q;
    reg [10:0] wpix_q;
    reg [15:0] part_q;
    reg [23:0] d1_q, d2_q;
    wire [1:0] lane = (wr_addr == 12'd0) ? 2'd0 : lane_q;
    wire [10:0] wpix = (wr_addr == 12'd0) ? 11'd0 : wpix_q;
    assign rows_q = wpix_q[10:5];

    always @(posedge clk_sys) begin
        if (wr_en && lane == 2'd2) mem[wpix[9:0]] <= {wr_data, part_q};
        d1_q    <= mem[raddr];
        d2_q    <= d1_q;
        rdata_q <= d2_q;
    end
    always @(posedge clk_sys) begin
        if (rst) begin
            lane_q <= 2'd0;
            wpix_q <= 11'd0;
        end else if (wr_en) begin
            lane_q <= (lane == 2'd2) ? 2'd0 : lane + 2'd1;
            wpix_q <= (lane == 2'd2) ? wpix + 11'd1 : wpix;
            if (lane == 2'd0) part_q[7:0]  <= wr_data;
            if (lane == 2'd1) part_q[15:8] <= wr_data;
        end
    end
endmodule
