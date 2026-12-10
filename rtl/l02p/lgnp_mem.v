// Memories of the BRAM-programmed L02 core (inferred as block RAM by Vivado).

// Dual-port RAM: port A writes or reads, port B reads; registered read data.
module lgnp_ram #(
    parameter DW    = 32,
    parameter AW    = 10,
    parameter DEPTH = 1024
) (
    input  wire          clk_sys,
    input  wire          we_a,
    input  wire [AW-1:0] addr_a,
    input  wire [DW-1:0] din_a,
    output reg  [DW-1:0] dout_a,
    input  wire [AW-1:0] addr_b,
    output reg  [DW-1:0] dout_b
);
    reg [DW-1:0] mem [0:DEPTH-1];
    always @(posedge clk_sys) begin
        if (we_a) mem[addr_a] <= din_a;
        dout_a <= mem[addr_a];
    end
    always @(posedge clk_sys) dout_b <= mem[addr_b];
endmodule

// ROM loaded with $readmemh; registered read data.
module lgnp_rom #(
    parameter DW    = 32,
    parameter AW    = 10,
    parameter DEPTH = 1024,
    parameter FILE  = "lgnp_tree.mem"
) (
    input  wire          clk_sys,
    input  wire [AW-1:0] addr,
    output reg  [DW-1:0] dout
);
    reg [DW-1:0] mem [0:DEPTH-1];
    initial $readmemh(FILE, mem);
    always @(posedge clk_sys) dout <= mem[addr];
endmodule
