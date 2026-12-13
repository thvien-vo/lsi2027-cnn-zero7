// L02 top level for the ZERO7 board (xc7s25csga225-1): rtl/top_zero7.v with top_logic_l02
// (logic gate network core) instead of top_logic (int8 CNN). Same pins, spec sections 5-7.
//   clk_20m  B13           spi_sclk A8 (GPIO11)   spi_mosi A6 (GPIO10)   spi_miso A7 (GPIO9)
//   spi_cs_n D9 (GPIO8)    done     C9 (GPIO25)
//   led_r    B11 (GPIO19)  led_g    B10 (GPIO13)  led_b    A10 (GPIO6)
// Pin locations and IO standards are set in the project XDC (M05), taken from Zero7.xdc.
module top_zero7_l02 (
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

    clk_rst u_clk_rst (
        .clk_20m(clk_20m),
        .clk_sys(clk_sys),
        .rst(rst)
    );

    top_logic_l02 u_logic (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .done(done), .led_r(led_r), .led_g(led_g), .led_b(led_b)
    );
endmodule
