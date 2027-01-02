// One BRAM36 of a banked ROM with its output register. The output is cleared when the bank is not
// selected, so the banks are combined with an OR. Read latency is two cycles after addr.
module rom_bank_r4 #(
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
    reg [W-1:0] lat_q;
    initial $readmemh(FILE, mem);
    always @(posedge clk_sys) begin
        if (!sel) lat_q <= {W{1'b0}};
        else      lat_q <= mem[addr];
        dout_q <= lat_q;
    end
endmodule
