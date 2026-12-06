// All logic of the design in the clk_sys domain (simulated with cocotb; top_zero7 adds the
// MMCM clock/reset and the pins).
//   spi_frame (spec section 6) -> img_buffer (1,024 x 24) -> cnn_core -> result
// cycles (spec v7, section 6): the count restarts in the cycle in which image byte 0 is written
// to the buffer and stops in the cycle in which cnn_core presents the label (out_valid);
// res_cycles = stop cycle - start cycle.
// LEDs (spec v7, section 7): off after reset, then the label of the latest result:
// cat = red, dog = green, deer = blue, horse = red + green + blue.
module top_logic #(
    parameter MEM_DIR = ""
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
    wire        img_ok;
    reg         res_valid_q;
    reg  [1:0]  res_label_q;
    reg  [31:0] res_cycles_q;

    spi_frame #(.NBYTES(3072)) u_spi (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data), .img_ok(img_ok),
        .res_valid(res_valid_q), .res_label(res_label_q), .res_cycles(res_cycles_q),
        .done(done)
    );

    wire        pix_valid, pix_ready;
    wire [23:0] pix_data;
    img_buffer u_buf (
        .clk_sys(clk_sys), .rst(rst),
        .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data),
        .start(img_ok), .out_valid(pix_valid), .out_ready(pix_ready), .out_data(pix_data)
    );

    wire         core_valid;
    wire [1:0]   core_label;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [127:0] core_logits;           // not sent to the Pi (spec section 6 frame has no logits)
    /* verilator lint_on UNUSEDSIGNAL */
    cnn_core #(.MEM_DIR(MEM_DIR), .STALL_TEST(0)) u_core (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(pix_valid), .in_ready(pix_ready), .in_data(pix_data),
        .out_valid(core_valid), .out_ready(1'b1),
        .out_label(core_label), .out_logits(core_logits),
        .dbg_stall(9'd0)
    );

    // ------------------------------------------------------------------ cycles + result
    reg [31:0] cnt_q;                   // cycles since the byte-0 write, minus one
    reg        run_q;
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
            if (core_valid) begin       // out_ready = 1: one cycle per result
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
