module top_zero7_w1a2r4 (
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

    top_logic_w1a2r4 u_logic (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .done(done), .led_r(led_r), .led_g(led_g), .led_b(led_b)
    );
endmodule
