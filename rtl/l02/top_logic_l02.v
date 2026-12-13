// L02 variant of rtl/top_logic.v: the same SPI frame logic, image buffer, cycle counter and
// LEDs, with the logic gate network core rtl/l02/lgn_core.v instead of cnn_core (no DSP48E1).
// With `define L02P the BRAM-programmed core rtl/l02p/lgnp_core.v is used instead (same ports).
// Only the core instance differs from top_logic.v; the Pi side (spec section 6) is unchanged.
//   spi_frame (spec section 6) -> img_buffer (1,024 x 24) -> lgn_core -> result
// cycles (spec v7, section 6): the count restarts in the cycle in which image byte 0 is written
// to the buffer and stops in the cycle in which lgn_core presents the label (out_valid);
// res_cycles = stop cycle - start cycle.
// LEDs (spec v7, section 7): off after reset, then the label of the latest result:
// cat = red, dog = green, deer = blue, horse = red + green + blue.
module top_logic_l02 (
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
`ifdef L02P
    // BRAM-programmed core (rtl/l02p): network in rtl/mem/l02p/lgnp_tree.mem, lgnp_head.mem
    lgnp_core u_core (
`else
    lgn_core u_core (
`endif
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(pix_valid), .in_ready(pix_ready), .in_data(pix_data),
        .out_valid(core_valid), .out_ready(1'b1),
        .out_label(core_label),
        .out_count()                    // class counts: not sent to the Pi (spec section 6);
                                        // left open, its width follows the generated head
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
