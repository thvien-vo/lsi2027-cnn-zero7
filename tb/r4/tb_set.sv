`timescale 1ns/1ps
// Runs images from img.mem through the SPI pins and prints what the RTL computes. It contains no
// expected value: scripts/r4/run_set.py compares the lines with the golden model.
//   V image view s0 s1 s2 s3 margin       summed scores and top1 - top2 after this view
//   R image label views leds spi_label cycles after_last
//     cycles: the 32-bit field of the result frame, clock cycles from the write of byte 0
//     after_last: clock cycles from the write of the last image byte to the label
// Plusargs: +FIRST, +N images; +CLKPS clk_sys period in ps; +HALFPS half SCLK period in ps.
// With the define DUT_R3 the device under test is W1A2-R3.
module tb_set #(parameter [2:0] MODE = 3);
bit clk_sys = 0, rst = 1, spi_sclk = 0, spi_mosi = 0, spi_cs_n = 1;
wire spi_miso, done, led_r, led_g, led_b;
`ifdef DUT_R3
top_logic_w1a2r3 #(.MODE(MODE)) dut(.*);
`else
top_logic_w1a2r4 #(.MODE(MODE)) dut(.*);
`endif
integer first, n, clkps, halfps, idx = 0, tick = 0, last = 0, t0, views, after;
bit seen = 0;
reg [7:0] img [0:3072*256-1];
reg [7:0] rx [0:5], d;
reg [1:0] label;
always #(clkps / 2000.0) clk_sys = ~clk_sys;
always @(posedge clk_sys) begin
  tick = tick + 1;
  if (dut.wr_en && dut.wr_addr == 12'd3071) last = tick;
  // S_DECIDE, third cycle: margin_q belongs to this view
  if (dut.u_core.state_q == 3'd7 && dut.u_core.cnt_q == 2'd2) begin
    if (!seen) $display("V %0d %0d %0d %0d %0d %0d %0d", idx, dut.u_core.view_q,
      $signed(dut.core_scores[0+:19]), $signed(dut.core_scores[19+:19]), $signed(dut.core_scores[38+:19]),
      $signed(dut.core_scores[57+:19]), dut.u_core.margin_q);
    seen = 1;
  end else seen = 0;
  if (dut.core_valid) begin after = tick - last; views = dut.u_core.view_q + 1; label = dut.core_label; end
end
task xfer(input [7:0] b, output [7:0] r);
  for (integer k = 7; k >= 0; k--) begin
    spi_mosi = b[k]; #(halfps / 1000.0) spi_sclk = 1; r[k] = spi_miso; #(halfps / 1000.0) spi_sclk = 0;
  end
endtask
initial begin
  if (!$value$plusargs("FIRST=%d", first) || !$value$plusargs("N=%d", n) ||
      !$value$plusargs("CLKPS=%d", clkps) || !$value$plusargs("HALFPS=%d", halfps)) $fatal(1, "missing plusarg");
  $readmemh("img.mem", img);
  repeat (20) @(negedge clk_sys);
  rst = 0;
  repeat (20) @(negedge clk_sys);
  for (idx = first; idx < first + n; idx++) begin
    #($urandom_range(0, clkps) / 1000.0) spi_cs_n = 0;            // any phase against clk_sys
    #80;
    for (integer p = 0; p < 3072; p++) xfer(img[3072*idx+p], d);
    #80 spi_cs_n = 1;
    t0 = tick;
    while (!done) begin @(negedge clk_sys); if (tick - t0 > 2000000) $fatal(1, "timeout image %0d", idx); end
    spi_cs_n = 0;
    #80;
    for (integer p = 0; p < 6; p++) begin
      for (integer k = 7; k >= 0; k--) begin                      // result frame at 12.5 MHz
        #40 spi_sclk = 1; rx[p][k] = spi_miso; #40 spi_sclk = 0;
      end
    end
    #80 spi_cs_n = 1;
    #200 if (done || rx[0] !== 8'h5A) $fatal(1, "result frame image %0d", idx);
    $display("R %0d %0d %0d %0d %0d %0d %0d", idx, label, views, {led_r, led_g, led_b}, rx[1],
             {rx[2], rx[3], rx[4], rx[5]}, after);
  end
  $display("SET_DONE");
  $finish;
end
endmodule
