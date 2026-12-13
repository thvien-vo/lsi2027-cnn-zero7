// Vivado-clean BRAM memories for L02-P Hash-Wire 2-Model Sequential Ensemble (PAR=1).
// Total BRAMs inside lgnp_core = 42.5 Tiles (+ 1.0 img_buffer = 43.5 / 45.0 on XC7S25):
//   - u_m0_1 (672 x 32b TDP)       : 1.0 BRAM Tile
//   - u_ping (2048 x 32b TDP)      : 2.0 BRAM Tiles
//   - u_pong (2048 x 32b TDP)      : 2.0 BRAM Tiles
//   - u_trees (27,136 x 28b SP ROM): 14 + 7 + 2 + 0.5 = 23.5 BRAM Tiles
//   - u_head  (114,688 x 4b SP ROM): 8 + 4 + 2 = 14.0 BRAM Tiles

module lgnp_tdp #(
    parameter DW    = 32,
    parameter AW    = 11,
    parameter DEPTH = 2048
) (
    input  wire          clk_sys,
    input  wire          we_a,
    input  wire [AW-1:0] addr_a,
    input  wire [DW-1:0] din_a,
    output reg  [DW-1:0] dout_a,
    input  wire          we_b,
    input  wire [AW-1:0] addr_b,
    input  wire [DW-1:0] din_b,
    output reg  [DW-1:0] dout_b
);
    (* ram_style = "block" *) reg [DW-1:0] mem [0:DEPTH-1];
    always @(posedge clk_sys) begin
        if (we_a) mem[addr_a] <= din_a;
        dout_a <= mem[addr_a];
    end
    always @(posedge clk_sys) begin
        if (we_b) mem[addr_b] <= din_b;
        dout_b <= mem[addr_b];
    end
endmodule

module lgnp_sp_rom #(
    parameter DW    = 28,
    parameter AW    = 14,
    parameter DEPTH = 16384,
    parameter FILE  = "tree_b0.mem"
) (
    input  wire          clk_sys,
    input  wire [AW-1:0] addr,
    output reg  [DW-1:0] dout
);
    (* rom_style = "block" *) reg [DW-1:0] mem [0:DEPTH-1];
    initial $readmemh(FILE, mem);
    always @(posedge clk_sys) dout <= mem[addr];
endmodule

// Single-port 27,136 x 28b Tree Op ROM (Model 0 [0..13567] + Model 1 [13568..27135])
// Exact power-of-2 split: 16384 + 8192 + 2048 + 512 = 27,136 -> 23.5 BRAM Tiles.
module lgnp_ens2_tree_rom #(
    parameter B0_FILE = "tree_b0.mem",
    parameter B1_FILE = "tree_b1.mem",
    parameter B2_FILE = "tree_b2.mem",
    parameter B3_FILE = "tree_b3.mem"
) (
    input  wire        clk_sys,
    input  wire [14:0] addr,
    output wire [27:0] dout
);
    wire [27:0] q0, q1, q2, q3;
    lgnp_sp_rom #(.DW(28), .AW(14), .DEPTH(16384), .FILE(B0_FILE)) u_b0 (.clk_sys(clk_sys), .addr(addr[13:0]), .dout(q0));
    lgnp_sp_rom #(.DW(28), .AW(13), .DEPTH(8192),  .FILE(B1_FILE)) u_b1 (.clk_sys(clk_sys), .addr(addr[12:0]), .dout(q1));
    lgnp_sp_rom #(.DW(28), .AW(11), .DEPTH(2048),  .FILE(B2_FILE)) u_b2 (.clk_sys(clk_sys), .addr(addr[10:0]), .dout(q2));
    lgnp_sp_rom #(.DW(28), .AW(9),  .DEPTH(512),   .FILE(B3_FILE)) u_b3 (.clk_sys(clk_sys), .addr(addr[8:0]),  .dout(q3));

    reg [1:0] sel_q;
    always @(posedge clk_sys) begin
        if (!addr[14])              sel_q <= 2'd0;
        else if (!addr[13])         sel_q <= 2'd1;
        else if (addr[12:11] == 2'd0) sel_q <= 2'd2;
        else                        sel_q <= 2'd3;
    end
    assign dout = (sel_q == 2'd0) ? q0 :
                  (sel_q == 2'd1) ? q1 :
                  (sel_q == 2'd2) ? q2 : q3;
endmodule

// Single-port 114,688 x 4b Head Op ROM (Model 0 [0..57343] + Model 1 [57344..114687])
// Exact power-of-2 split: 65536 + 32768 + 16384 = 114,688 -> 14.0 BRAM Tiles.
module lgnp_ens2_head_rom #(
    parameter B0_FILE = "head_b0.mem",
    parameter B1_FILE = "head_b1.mem",
    parameter B2_FILE = "head_b2.mem"
) (
    input  wire        clk_sys,
    input  wire [16:0] addr,
    output wire [3:0]  dout
);
    wire [3:0] q0, q1, q2;
    lgnp_sp_rom #(.DW(4), .AW(16), .DEPTH(65536), .FILE(B0_FILE)) u_b0 (.clk_sys(clk_sys), .addr(addr[15:0]), .dout(q0));
    lgnp_sp_rom #(.DW(4), .AW(15), .DEPTH(32768), .FILE(B1_FILE)) u_b1 (.clk_sys(clk_sys), .addr(addr[14:0]), .dout(q1));
    lgnp_sp_rom #(.DW(4), .AW(14), .DEPTH(16384), .FILE(B2_FILE)) u_b2 (.clk_sys(clk_sys), .addr(addr[13:0]), .dout(q2));

    reg [1:0] sel_q;
    always @(posedge clk_sys) begin
        if (!addr[16])      sel_q <= 2'd0;
        else if (!addr[15]) sel_q <= 2'd1;
        else                sel_q <= 2'd2;
    end
    assign dout = (sel_q == 2'd0) ? q0 :
                  (sel_q == 2'd1) ? q1 : q2;
endmodule
