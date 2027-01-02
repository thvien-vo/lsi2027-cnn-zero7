// One BRAM36 of a banked ROM. The output is cleared when the bank is not selected, so the banks
// are combined with an OR instead of a wide multiplexer.
module rom_bank #(
    parameter W    = 72,
    parameter A    = 9,
    parameter FILE = "w00.mem"
) (
    input  wire         clk_sys,
    input  wire         sel,
    input  wire [A-1:0] addr,
    output reg  [W-1:0] dout_q
);
    (* rom_style = "block" *) reg [W-1:0] mem [0:(1<<A)-1];
    initial $readmemh(FILE, mem);
    always @(posedge clk_sys) begin
        if (!sel) dout_q <= {W{1'b0}};
        else      dout_q <= mem[addr];
    end
endmodule
