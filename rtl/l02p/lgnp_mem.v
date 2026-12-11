// Memories of the BRAM-programmed L02 core (inferred as block RAM by Vivado).

// True dual-port RAM: both ports write or read; registered read data.
module lgnp_tdp #(
    parameter DW    = 32,
    parameter AW    = 10,
    parameter DEPTH = 1024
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

// Feature-map bank: NC identical copies of a true dual-port RAM. Write port w goes to port w
// (A for 0, B for 1) of every copy; engine e reads copy e through both ports (ra_e on A, rb_e on B).
// A bank is either written or read in a given phase, never both.
module lgnp_bank #(
    parameter DW    = 32,
    parameter AW    = 10,
    parameter DEPTH = 1024,
    parameter NC    = 2
) (
    input  wire          clk_sys,
    input  wire          we0,
    input  wire [AW-1:0] wa0,
    input  wire [DW-1:0] wd0,
    input  wire          we1,
    input  wire [AW-1:0] wa1,
    input  wire [DW-1:0] wd1,
    input  wire [AW-1:0] ra0,
    input  wire [AW-1:0] rb0,
    input  wire [AW-1:0] ra1,
    input  wire [AW-1:0] rb1,
    output wire [DW-1:0] qa0,
    output wire [DW-1:0] qb0,
    output wire [DW-1:0] qa1,
    output wire [DW-1:0] qb1
);
    lgnp_tdp #(.DW(DW), .AW(AW), .DEPTH(DEPTH)) u_c0 (
        .clk_sys(clk_sys),
        .we_a(we0), .addr_a(we0 ? wa0 : ra0), .din_a(wd0), .dout_a(qa0),
        .we_b(we1), .addr_b(we1 ? wa1 : rb0), .din_b(wd1), .dout_b(qb0));
    generate
        if (NC > 1) begin : g_c1
            lgnp_tdp #(.DW(DW), .AW(AW), .DEPTH(DEPTH)) u_c1 (
                .clk_sys(clk_sys),
                .we_a(we0), .addr_a(we0 ? wa0 : ra1), .din_a(wd0), .dout_a(qa1),
                .we_b(we1), .addr_b(we1 ? wa1 : rb1), .din_b(wd1), .dout_b(qb1));
        end else begin : g_c1_none
            assign qa1 = {DW{1'b0}};
            assign qb1 = {DW{1'b0}};
        end
    endgenerate
endmodule

// ROM loaded with $readmemh, one read port, registered read data (block RAM: with PAR 2 the
// tree and head words are split into an even and an odd ROM, one per engine).
module lgnp_rom #(
    parameter DW    = 32,
    parameter AW    = 10,
    parameter DEPTH = 1024,
    parameter FILE  = "lgnp_tree0.mem"
) (
    input  wire          clk_sys,
    input  wire [AW-1:0] addr,
    output reg  [DW-1:0] dout
);
    (* rom_style = "block" *) reg [DW-1:0] mem [0:DEPTH-1];
    initial $readmemh(FILE, mem);
    always @(posedge clk_sys) dout <= mem[addr];
endmodule
