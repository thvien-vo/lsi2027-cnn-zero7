// One feature-map face: 3,072 words of 16 channels x 2 bits (three BRAM36).
// Read latency is two cycles after raddr.
module feat_ram (
    input  wire        clk_sys,
    input  wire        we,
    input  wire [11:0] waddr,
    input  wire [31:0] wdata,
    input  wire [11:0] raddr,
    output reg  [31:0] rdata_q
);
    wire [31:0] q [0:2];
    genvar b;
    generate
        for (b = 0; b < 3; b = b + 1) begin : g_bank
            (* ram_style = "block" *) reg [31:0] mem [0:1023];
            reg [31:0] dout_q;
            always @(posedge clk_sys) begin
                if (we && waddr[11:10] == b) mem[waddr[9:0]] <= wdata;
            end
            always @(posedge clk_sys) begin
                if (raddr[11:10] != b) dout_q <= 32'd0;
                else                   dout_q <= mem[raddr[9:0]];
            end
            assign q[b] = dout_q;
        end
    endgenerate
    always @(posedge clk_sys) rdata_q <= q[0] | q[1] | q[2];
endmodule
