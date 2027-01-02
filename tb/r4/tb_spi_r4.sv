`timescale 1ns/1ps
// Top test of W1A2-R4 over the SPI pins in MODE 3, derived from tb_spi_r3 with the same vectors.
// SCLK is asynchronous to clk_sys: half period HALF ns for even and 30 ns for odd images, clk_sys
// period CLKPS. Malformed frames while the core already works
// on them, reset during the upload and in views 1 and 2, busy traffic, retry of a short result read,
// scores, labels, cycle counter and LEDs.
module tb_spi_r4 #(parameter FIRST = 0, parameter N = 6, parameter integer CLKPS = 6667, parameter integer HALF = 15);
localparam real HP = CLKPS / 2000.0;
bit clk_sys = 0, rst = 1, spi_sclk = 0, spi_mosi = 0, spi_cs_n = 1;
wire spi_miso, done, led_r, led_g, led_b;
top_logic_w1a2r4 dut(.*);
always #(HP) clk_sys = ~clk_sys;
reg [7:0] img [0:3072*128-1]; reg [19:0] gold [0:16*128-1]; reg [7:0] info [0:5*128];
integer ticks = 0, byte0 = 0, observed = 0, ref_cycles = 0, idx, cur = 0, best, t0, sum [0:3], passes, dropped = 0;
real half = 20.0;
bit aborting = 1;
reg [7:0] rx [0:5], d; reg [2:0] led;
always @(posedge clk_sys) begin
  ticks = ticks + 1;
  if (!rst) begin
    if (dut.wr_en && dut.wr_addr == 0) byte0 = ticks;
    if (dut.img_bad) dropped = dropped + 1;
    if (dut.img_ok && aborting) $fatal(1, "SPI FAIL bad frame accepted");
    if (dut.core_valid) begin
      passes = info[1+5*cur+3][6:4];
      for (integer c = 0; c < 4; c++) begin
        sum[c] = 0;
        for (integer v = 0; v < passes; v++) sum[c] += $signed(gold[16*cur+4*v+c]);
        if ($signed(dut.core_scores[19*c+:19]) !== sum[c]) $fatal(1, "SPI FAIL score image %0d", cur);
      end
      if (dut.u_core.view_q != passes - 1) $fatal(1, "SPI FAIL passes image %0d", cur);
      ref_cycles = ticks - byte0; observed = observed + 1;
    end
  end
end
task adv(input integer n); repeat (n) @(negedge clk_sys); endtask
task cs0; spi_cs_n = 0; #80; endtask
task cs1; #80 spi_cs_n = 1; #120; endtask
task xfer(input [7:0] b, output [7:0] r);
  for (integer k = 7; k >= 0; k--) begin
    spi_mosi = b[k]; #(half) spi_sclk = 1; r[k] = spi_miso; #(half) spi_sclk = 0;
  end
endtask
task frame(input integer n); cur <= idx; cs0(); for (integer p = 0; p < n; p++) xfer(img[3072*idx+p%3072], d); cs1(); endtask
task reset; rst = 1; adv(6); rst = 0; adv(12); if (done || {led_r,led_g,led_b} != 0) $fatal(1, "SPI FAIL reset"); endtask
initial begin
  $readmemh("img.mem", img); $readmemh("gold.mem", gold); $readmemh("info.mem", info);
  if ($isunknown(info[0]) || info[0] < 1 || info[0] > 128 || FIRST < 0 || N < 1 || FIRST + N > info[0])
    $fatal(1, "SPI INPUT FAIL first %0d, requested %0d, available %0d", FIRST, N, info[0]);
  idx = 0;
  while (idx < info[0] && info[1+5*idx+3][6:4] !== 3'd4) idx = idx + 1;
  if (idx == info[0]) $fatal(1, "SPI INPUT FAIL no four-view image");
  adv(10); reset();
  frame(17); frame(1500); frame(3071); frame(3073);
  adv(5); if (dropped != 4) $fatal(1, "SPI FAIL %0d of 4 dropped frames reported", dropped);
  cs0(); repeat (3) begin spi_mosi = 1; #20 spi_sclk = 1; #20 spi_sclk = 0; end cs1();
  // A partial byte after the full image must invalidate the entire transaction.
  cs0(); for (integer p = 0; p < 3072; p++) xfer(img[3072*idx+p], d);
  repeat (3) begin spi_mosi = 1; #20 spi_sclk = 1; #20 spi_sclk = 0; end cs1();
  adv(5); if (dropped != 6) $fatal(1, "SPI FAIL expected six drops including both partial frames");
  cs0(); for (integer p = 0; p < 2000; p++) xfer(img[3072*idx+p], d); reset(); cs1();   // reset while receiving
  adv(700000);
  if (observed != 0 || done) $fatal(1, "SPI FAIL malformed frame");
  aborting = 0;
  for (integer v = 1; v < 3; v++) begin
    frame(3072); t0 = ticks;
    while (!(dut.u_core.view_q == v && dut.u_core.run_q && dut.u_core.rop_q[3:0] == 9)) begin
      adv(1); if (done || ticks - t0 > 2000000) $fatal(1, "SPI FAIL reset target not reached");
    end
    reset();
  end
  idx = FIRST;
  while (idx < FIRST + N) begin
    half = idx[0] ? 30.0 : HALF;
    frame(3072); t0 = ticks; frame(12);         // second frame must be ignored while busy
    while (!done) begin adv(1); if (ticks - t0 > 2000000) $fatal(1, "SPI FAIL timeout"); end
    best = 0;
    for (integer c = 1; c < 4; c++) if (sum[c] > sum[best]) best = c;
    led = best == 3 ? 3'b111 : 3'b100 >> best;
    if ({led_r,led_g,led_b} !== led || observed != idx - FIRST + 1) $fatal(1, "SPI FAIL LED/result count");
    // Read five bytes, then seven bits of the sixth. Only a complete retry may consume it.
    cs0(); for (integer p = 0; p < 5; p++) xfer(0, rx[p]);
    repeat (7) begin #(half) spi_sclk = 1; #(half) spi_sclk = 0; end cs1();
    if (!done || rx[0] !== 8'h5A || rx[1] !== best[7:0] || {rx[2],rx[3],rx[4]} !== ref_cycles[31:8])
      $fatal(1, "SPI FAIL short read or result prefix");
    cs0(); for (integer p = 0; p < 6; p++) xfer(0, rx[p]); cs1();
    if (rx[0] !== 8'h5A || {24'd0, rx[1]} !== best || {rx[2],rx[3],rx[4],rx[5]} !== ref_cycles || done) $fatal(1, "SPI FAIL result frame");
    $display("image %0d passes %0d SCLK half %0.0f ns, byte0 to result %0d cycles = %0.4f ms", idx, passes, half, ref_cycles, ref_cycles * (CLKPS / 1.0e9));
    idx = idx + 1;
  end
  if (observed != N) $fatal(1, "SPI FAIL expected %0d results, got %0d", N, observed);
  $display("SPI_PASS images %0d..%0d clk_sys period %0d ps", FIRST, FIRST + N - 1, CLKPS); $finish;
end
endmodule
