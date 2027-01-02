`timescale 1ns/1ps
// Activity of one image on the RTL, from the first SPI byte (25 MHz) to done, clk_sys 100 MHz,
// the same method as tb_power of U1-R4. IDX 0 stops after one view, IDX 4 takes four.
module tb_power #(parameter IDX = 4);
bit clk_sys = 0, rst = 1, spi_sclk = 0, spi_mosi = 0, spi_cs_n = 1;
wire spi_miso, done, led_r, led_g, led_b;
top_logic_w1a2 u_logic(.*);
always #5 clk_sys = ~clk_sys;
reg [7:0] img [0:3072*128-1]; reg [15:0] gold [0:16*128-1]; reg [7:0] info [0:5*128];
integer sum, passes;
initial begin
  $readmemh("img.mem", img); $readmemh("gold.mem", gold); $readmemh("info.mem", info);
  passes = info[1+5*IDX+3][6:4];
  #100 rst = 0; #120 spi_cs_n = 0; #80;
  for (integer p = 0; p < 3072; p++)
    for (integer k = 7; k >= 0; k--) begin spi_mosi = img[3072*IDX+p][k]; #20 spi_sclk = 1; #20 spi_sclk = 0; end
  #80 spi_cs_n = 1;
  wait (done);
  for (integer c = 0; c < 4; c++) begin
    sum = 0;
    for (integer v = 0; v < passes; v++) sum += $signed(gold[16*IDX+4*v+c]);
    if ($signed(u_logic.core_scores[18*c+:18]) !== sum) $fatal(1, "POWER_FAIL score");
  end
  $display("POWER_PASS image %0d passes %0d cycles %0d, %0.6f ms", IDX, passes, u_logic.res_cycles_q, $realtime / 1.0e6);
  $finish;
end
endmodule
