// Debug build of W1A2-R4 in MODE 3: the result frame also has the CRC-32 of the image, to test the SPI
// link at a higher speed. Same pins and clock options as top_zero7_w1a2r4.
module top_zero7_w1a2r4_crc (
    input  wire clk_20m,
    input  wire spi_sclk,
    input  wire spi_mosi,
    input  wire spi_cs_n,
    output wire spi_miso,
    output wire done,
    output wire led_r,
    output wire led_g,
    output wire led_b
);
    wire clk_sys, rst;

    clk_rst_r4 u_clk_rst (
        .clk_20m(clk_20m),
        .clk_sys(clk_sys),
        .rst(rst)
    );

    top_logic_w1a2r4_crc u_logic (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .done(done), .led_r(led_r), .led_g(led_g), .led_b(led_b)
    );
endmodule
