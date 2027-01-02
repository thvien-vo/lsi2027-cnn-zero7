// Debug version of top_logic_w1a2r4: the result frame also has the CRC-32 of the image, see
// spi_frame_r4_crc. Everything else is the same.
module top_logic_w1a2r4_crc #(
    parameter [2:0]  MODE = 3'd3,     // see w1a2r4_core
    parameter [18:0] M1   = 19'd5000,
    parameter [18:0] M2   = 19'd10000
) (
    input  wire clk_sys,
    input  wire rst,
    input  wire spi_sclk,
    input  wire spi_mosi,
    input  wire spi_cs_n,
    output wire spi_miso,
    output wire done,
    output reg  led_r,
    output reg  led_g,
    output reg  led_b
);
    wire        wr_en;
    wire [11:0] wr_addr;
    wire [7:0]  wr_data;
    wire        img_ok, img_bad;
    wire        core_valid;
    wire [1:0]  core_label;
    wire [75:0] core_scores;
    reg         res_valid_q;
    reg  [1:0]  res_label_q;
    reg  [31:0] res_cycles_q;
    reg  [31:0] cnt_q;               // cycles since the byte-0 write, minus one
    reg         run_q;

    spi_frame_r4_crc #(.NBYTES(3072)) u_spi (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data), .img_ok(img_ok), .img_bad(img_bad),
        .res_valid(res_valid_q), .res_label(res_label_q), .res_cycles(res_cycles_q),
        .done(done)
    );
    w1a2r4_core #(.MODE(MODE), .M1(M1), .M2(M2)) u_core (
        .clk_sys(clk_sys), .rst(rst), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .commit(img_ok), .abort(img_bad), .out_valid(core_valid), .out_ready(1'b1),
        .label_q(core_label), .scores(core_scores)
    );

    always @(posedge clk_sys) begin
        if (rst) begin
            cnt_q        <= 32'd0;
            run_q        <= 1'b0;
            res_valid_q  <= 1'b0;
            res_label_q  <= 2'd0;
            res_cycles_q <= 32'd0;
            led_r        <= 1'b0;
            led_g        <= 1'b0;
            led_b        <= 1'b0;
        end else begin
            res_valid_q <= 1'b0;
            if (wr_en && wr_addr == 12'd0) begin
                cnt_q <= 32'd0;
                run_q <= 1'b1;
            end else if (run_q) begin
                cnt_q <= cnt_q + 32'd1;
            end
            if (core_valid) begin
                run_q        <= 1'b0;
                res_valid_q  <= 1'b1;
                res_label_q  <= core_label;
                res_cycles_q <= cnt_q + 32'd1;
                led_r        <= (core_label == 2'd0) || (core_label == 2'd3);
                led_g        <= (core_label == 2'd1) || (core_label == 2'd3);
                led_b        <= (core_label == 2'd2) || (core_label == 2'd3);
            end
        end
    end
endmodule
