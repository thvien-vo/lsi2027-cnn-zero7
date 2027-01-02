`timescale 1ns/1ps
// Functional simulation of the routed netlist (whole chip) through the board pins, SPI 25 MHz:
// the first image that stops after one view, then the first that takes four (MODE 3). Exact sums, label, cycle count.
// phase tells the Tcl script which image is running, so each one gets its own SAIF file.
module tb_netlist;
parameter N = 2;
reg clk_20m = 0, spi_sclk = 0, spi_mosi = 0, spi_cs_n = 1;
wire spi_miso, done, led_r, led_g, led_b;
top_zero7_w1a2 dut(.clk_20m(clk_20m), .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n),
  .spi_miso(spi_miso), .done(done), .led_r(led_r), .led_g(led_g), .led_b(led_b));
always #25 clk_20m = ~clk_20m;
wire [71:0] sc;       // the accumulators keep the sums until the next start
assign sc[0] = dut.u_logic.u_core.\acc_q_reg[0][0] .Q;
assign sc[1] = dut.u_logic.u_core.\acc_q_reg[0][1] .Q;
assign sc[2] = dut.u_logic.u_core.\acc_q_reg[0][2] .Q;
assign sc[3] = dut.u_logic.u_core.\acc_q_reg[0][3] .Q;
assign sc[4] = dut.u_logic.u_core.\acc_q_reg[0][4] .Q;
assign sc[5] = dut.u_logic.u_core.\acc_q_reg[0][5] .Q;
assign sc[6] = dut.u_logic.u_core.\acc_q_reg[0][6] .Q;
assign sc[7] = dut.u_logic.u_core.\acc_q_reg[0][7] .Q;
assign sc[8] = dut.u_logic.u_core.\acc_q_reg[0][8] .Q;
assign sc[9] = dut.u_logic.u_core.\acc_q_reg[0][9] .Q;
assign sc[10] = dut.u_logic.u_core.\acc_q_reg[0][10] .Q;
assign sc[11] = dut.u_logic.u_core.\acc_q_reg[0][11] .Q;
assign sc[12] = dut.u_logic.u_core.\acc_q_reg[0][12] .Q;
assign sc[13] = dut.u_logic.u_core.\acc_q_reg[0][13] .Q;
assign sc[14] = dut.u_logic.u_core.\acc_q_reg[0][14] .Q;
assign sc[15] = dut.u_logic.u_core.\acc_q_reg[0][15] .Q;
assign sc[16] = dut.u_logic.u_core.\acc_q_reg[0][16] .Q;
assign sc[17] = dut.u_logic.u_core.\acc_q_reg[0][17] .Q;
assign sc[18] = dut.u_logic.u_core.\acc_q_reg[1][0] .Q;
assign sc[19] = dut.u_logic.u_core.\acc_q_reg[1][1] .Q;
assign sc[20] = dut.u_logic.u_core.\acc_q_reg[1][2] .Q;
assign sc[21] = dut.u_logic.u_core.\acc_q_reg[1][3] .Q;
assign sc[22] = dut.u_logic.u_core.\acc_q_reg[1][4] .Q;
assign sc[23] = dut.u_logic.u_core.\acc_q_reg[1][5] .Q;
assign sc[24] = dut.u_logic.u_core.\acc_q_reg[1][6] .Q;
assign sc[25] = dut.u_logic.u_core.\acc_q_reg[1][7] .Q;
assign sc[26] = dut.u_logic.u_core.\acc_q_reg[1][8] .Q;
assign sc[27] = dut.u_logic.u_core.\acc_q_reg[1][9] .Q;
assign sc[28] = dut.u_logic.u_core.\acc_q_reg[1][10] .Q;
assign sc[29] = dut.u_logic.u_core.\acc_q_reg[1][11] .Q;
assign sc[30] = dut.u_logic.u_core.\acc_q_reg[1][12] .Q;
assign sc[31] = dut.u_logic.u_core.\acc_q_reg[1][13] .Q;
assign sc[32] = dut.u_logic.u_core.\acc_q_reg[1][14] .Q;
assign sc[33] = dut.u_logic.u_core.\acc_q_reg[1][15] .Q;
assign sc[34] = dut.u_logic.u_core.\acc_q_reg[1][16] .Q;
assign sc[35] = dut.u_logic.u_core.\acc_q_reg[1][17] .Q;
assign sc[36] = dut.u_logic.u_core.\acc_q_reg[2][0] .Q;
assign sc[37] = dut.u_logic.u_core.\acc_q_reg[2][1] .Q;
assign sc[38] = dut.u_logic.u_core.\acc_q_reg[2][2] .Q;
assign sc[39] = dut.u_logic.u_core.\acc_q_reg[2][3] .Q;
assign sc[40] = dut.u_logic.u_core.\acc_q_reg[2][4] .Q;
assign sc[41] = dut.u_logic.u_core.\acc_q_reg[2][5] .Q;
assign sc[42] = dut.u_logic.u_core.\acc_q_reg[2][6] .Q;
assign sc[43] = dut.u_logic.u_core.\acc_q_reg[2][7] .Q;
assign sc[44] = dut.u_logic.u_core.\acc_q_reg[2][8] .Q;
assign sc[45] = dut.u_logic.u_core.\acc_q_reg[2][9] .Q;
assign sc[46] = dut.u_logic.u_core.\acc_q_reg[2][10] .Q;
assign sc[47] = dut.u_logic.u_core.\acc_q_reg[2][11] .Q;
assign sc[48] = dut.u_logic.u_core.\acc_q_reg[2][12] .Q;
assign sc[49] = dut.u_logic.u_core.\acc_q_reg[2][13] .Q;
assign sc[50] = dut.u_logic.u_core.\acc_q_reg[2][14] .Q;
assign sc[51] = dut.u_logic.u_core.\acc_q_reg[2][15] .Q;
assign sc[52] = dut.u_logic.u_core.\acc_q_reg[2][16] .Q;
assign sc[53] = dut.u_logic.u_core.\acc_q_reg[2][17] .Q;
assign sc[54] = dut.u_logic.u_core.\acc_q_reg[3][0] .Q;
assign sc[55] = dut.u_logic.u_core.\acc_q_reg[3][1] .Q;
assign sc[56] = dut.u_logic.u_core.\acc_q_reg[3][2] .Q;
assign sc[57] = dut.u_logic.u_core.\acc_q_reg[3][3] .Q;
assign sc[58] = dut.u_logic.u_core.\acc_q_reg[3][4] .Q;
assign sc[59] = dut.u_logic.u_core.\acc_q_reg[3][5] .Q;
assign sc[60] = dut.u_logic.u_core.\acc_q_reg[3][6] .Q;
assign sc[61] = dut.u_logic.u_core.\acc_q_reg[3][7] .Q;
assign sc[62] = dut.u_logic.u_core.\acc_q_reg[3][8] .Q;
assign sc[63] = dut.u_logic.u_core.\acc_q_reg[3][9] .Q;
assign sc[64] = dut.u_logic.u_core.\acc_q_reg[3][10] .Q;
assign sc[65] = dut.u_logic.u_core.\acc_q_reg[3][11] .Q;
assign sc[66] = dut.u_logic.u_core.\acc_q_reg[3][12] .Q;
assign sc[67] = dut.u_logic.u_core.\acc_q_reg[3][13] .Q;
assign sc[68] = dut.u_logic.u_core.\acc_q_reg[3][14] .Q;
assign sc[69] = dut.u_logic.u_core.\acc_q_reg[3][15] .Q;
assign sc[70] = dut.u_logic.u_core.\acc_q_reg[3][16] .Q;
assign sc[71] = dut.u_logic.u_core.\acc_q_reg[3][17] .Q;
reg [7:0] img [0:3072*128-1]; reg [15:0] gold [0:16*128-1]; reg [7:0] info [0:5*128];
reg [7:0] rx [0:5]; reg [7:0] d;
integer ids [0:1]; integer i, p, c, v, best, k, t, passes, sum [0:3];
integer phase = 0;
task xfer(input [7:0] b, output [7:0] r);
  for (k = 7; k >= 0; k = k - 1) begin spi_mosi = b[k]; #20 spi_sclk = 1; r[k] = spi_miso; #20 spi_sclk = 0; end
endtask
initial begin
  $readmemh("img.mem", img); $readmemh("gold.mem", gold); $readmemh("info.mem", info);
  ids[0] = 0; while (info[1+5*ids[0]+3][6:4] != 1) ids[0] = ids[0] + 1;
  ids[1] = 0; while (info[1+5*ids[1]+3][6:4] != 4) ids[1] = ids[1] + 1;
  #3000;
  for (i = 0; i < N; i = i + 1) begin
    phase = i + 1;
    passes = info[1+5*ids[i]+3][6:4];
    spi_cs_n = 0; #100;
    for (p = 0; p < 3072; p = p + 1) xfer(img[3072*ids[i]+p], d);
    #100 spi_cs_n = 1;
    for (t = 0; t < 1000000 && done !== 1'b1; t = t + 1) #10;
    phase = -(i + 1);
    if (done !== 1'b1) begin $display("NETLIST_FAIL timeout"); $finish; end
    #200; best = 0;
    for (c = 0; c < 4; c = c + 1) begin
      sum[c] = 0;
      for (v = 0; v < passes; v = v + 1) sum[c] = sum[c] + $signed(gold[16*ids[i]+4*v+c]);
      $display("image %0d class %0d netlist %0d golden %0d", ids[i], c, $signed(sc[18*c+:18]), sum[c]);
      if ($signed(sc[18*c+:18]) !== sum[c]) begin $display("NETLIST_FAIL score"); $finish; end
      if (sum[c] > sum[best]) best = c;
    end
    #200 spi_cs_n = 0; #100; for (p = 0; p < 6; p = p + 1) xfer(0, rx[p]); #100 spi_cs_n = 1; #300;
    $display("passes %0d label %0d cycles %0d", passes, rx[1], {rx[2],rx[3],rx[4],rx[5]});
    if (rx[0] !== 8'h5A || rx[1] !== best) begin $display("NETLIST_FAIL label"); $finish; end
  end
  $display("NETLIST_PASS %0d images", N); $finish;
end
endmodule

// Ideal 100 MHz clock in place of the MMCM: the UNISIM model ticks at the 1 GHz VCO and is very slow.
module MMCM_STUB #(parameter BANDWIDTH = "", COMPENSATION = "", STARTUP_WAIT = "", SS_EN = "", SS_MODE = "",
  parameter CLKFBOUT_USE_FINE_PS = "", CLKOUT0_USE_FINE_PS = "", CLKOUT1_USE_FINE_PS = "", CLKOUT2_USE_FINE_PS = "",
  CLKOUT3_USE_FINE_PS = "", CLKOUT4_USE_FINE_PS = "", CLKOUT5_USE_FINE_PS = "", CLKOUT6_USE_FINE_PS = "", CLKOUT4_CASCADE = "",
  parameter real CLKFBOUT_MULT_F = 5, CLKFBOUT_PHASE = 0, CLKIN1_PERIOD = 0, CLKIN2_PERIOD = 0, CLKOUT0_DIVIDE_F = 1,
  CLKOUT0_DUTY_CYCLE = 0.5, CLKOUT0_PHASE = 0, CLKOUT1_DUTY_CYCLE = 0.5, CLKOUT1_PHASE = 0, CLKOUT2_DUTY_CYCLE = 0.5,
  CLKOUT2_PHASE = 0, CLKOUT3_DUTY_CYCLE = 0.5, CLKOUT3_PHASE = 0, CLKOUT4_DUTY_CYCLE = 0.5, CLKOUT4_PHASE = 0,
  CLKOUT5_DUTY_CYCLE = 0.5, CLKOUT5_PHASE = 0, CLKOUT6_DUTY_CYCLE = 0.5, CLKOUT6_PHASE = 0, REF_JITTER1 = 0, REF_JITTER2 = 0,
  parameter integer CLKOUT1_DIVIDE = 1, CLKOUT2_DIVIDE = 1, CLKOUT3_DIVIDE = 1, CLKOUT4_DIVIDE = 1, CLKOUT5_DIVIDE = 1,
  CLKOUT6_DIVIDE = 1, DIVCLK_DIVIDE = 1, parameter SS_MOD_PERIOD = 10000,
  parameter [0:0] IS_CLKINSEL_INVERTED = 0, IS_PSEN_INVERTED = 0, IS_PSINCDEC_INVERTED = 0, IS_PWRDWN_INVERTED = 0, IS_RST_INVERTED = 0)
 (output CLKFBOUT, CLKFBOUTB, CLKFBSTOPPED, CLKINSTOPPED, output reg CLKOUT0, output CLKOUT0B, CLKOUT1, CLKOUT1B, CLKOUT2,
  CLKOUT2B, CLKOUT3, CLKOUT3B, CLKOUT4, CLKOUT5, CLKOUT6, output [15:0] DO, output DRDY, output reg LOCKED, output PSDONE,
  input CLKFBIN, CLKIN1, CLKIN2, CLKINSEL, input [6:0] DADDR, input DCLK, DEN, input [15:0] DI, input DWE, PSCLK, PSEN,
  PSINCDEC, PWRDWN, RST);
 assign CLKFBOUT = CLKIN1;
 initial begin CLKOUT0 = 0; LOCKED = 0; #500 LOCKED = 1; end
 always #5 CLKOUT0 = ~CLKOUT0;
endmodule
