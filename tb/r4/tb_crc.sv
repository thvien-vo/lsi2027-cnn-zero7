`timescale 1ns/1ps
// Runs images from img.mem through the SPI pins of top_logic_w1a2r4_crc and prints the result frames of
// ten bytes. It contains no expected value: scripts/r4/run_crc.py compares the label with the golden
// model and the CRC with zlib.
//   C image label leds cycles crc      one line per image
// Before every fourth image a short image frame is sent, which the FPGA must drop. Every result is first
// read with five bytes only, which must not consume it. Every third image is then read with the normal
// frame of six bytes, as an old client does, and sent again for the frame of ten bytes.
// Plusargs: +FIRST, +N images; +CLKPS clk_sys period in ps; +HALFPS half SCLK period in ps.
module tb_crc;
bit clk_sys = 0, rst = 1, spi_sclk = 0, spi_mosi = 0, spi_cs_n = 1;
wire spi_miso, done, led_r, led_g, led_b;
top_logic_w1a2r4_crc dut(.*);
integer first, n, clkps, halfps, idx, tick = 0;
reg [7:0] img [0:3072*256-1];
reg [7:0] rx [0:11], old [0:11], d;
always #(clkps / 2000.0) clk_sys = ~clk_sys;
always @(posedge clk_sys) tick = tick + 1;
task send(input integer bytes);
  #($urandom_range(0, clkps) / 1000.0) spi_cs_n = 0;              // any phase against clk_sys
  #80;
  for (integer p = 0; p < bytes; p++)
    for (integer k = 7; k >= 0; k--) begin
      spi_mosi = img[3072*idx+p][k]; #(halfps / 1000.0) spi_sclk = 1; #(halfps / 1000.0) spi_sclk = 0;
    end
  #80 spi_cs_n = 1;
  #200;
endtask
task wait_done;
  integer t0;
  t0 = tick;
  while (!done) begin @(negedge clk_sys); if (tick - t0 > 2000000) $fatal(1, "timeout image %0d", idx); end
endtask
task read(input integer bytes);                                   // at 12.5 MHz
  spi_cs_n = 0;
  #80;
  for (integer p = 0; p < bytes; p++)
    for (integer k = 7; k >= 0; k--) begin #40 spi_sclk = 1; rx[p][k] = spi_miso; #40 spi_sclk = 0; end
  #80 spi_cs_n = 1;
  #200;
endtask
initial begin
  if (!$value$plusargs("FIRST=%d", first) || !$value$plusargs("N=%d", n) ||
      !$value$plusargs("CLKPS=%d", clkps) || !$value$plusargs("HALFPS=%d", halfps)) $fatal(1, "missing plusarg");
  $readmemh("img.mem", img);
  repeat (20) @(negedge clk_sys);
  rst = 0;
  repeat (20) @(negedge clk_sys);
  for (idx = first; idx < first + n; idx++) begin
    if (idx % 4 == 0) begin send(1000); if (done) $fatal(1, "short frame accepted, image %0d", idx); end
    send(3072);
    wait_done();
    read(5);
    if (!done || rx[0] !== 8'h5A) $fatal(1, "short read, image %0d", idx);
    if (idx % 3 == 0) begin
      read(6);
      if (done || rx[0] !== 8'h5A) $fatal(1, "frame of six bytes, image %0d", idx);
      old = rx;
      send(3072);
      wait_done();
    end
    read(12);
    if (done || rx[0] !== 8'h5A || rx[10] !== 8'h00 || rx[11] !== 8'h00) $fatal(1, "frame of ten bytes, image %0d", idx);
    if (idx % 3 == 0 && rx[1] !== old[1]) $fatal(1, "label differs between the two frames, image %0d", idx);
    $display("C %0d %0d %0d %0d %08x", idx, rx[1], {led_r, led_g, led_b}, {rx[2], rx[3], rx[4], rx[5]},
             {rx[6], rx[7], rx[8], rx[9]});
  end
  $display("CRC_DONE");
  $finish;
end
endmodule
