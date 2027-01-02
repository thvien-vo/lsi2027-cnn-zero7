// One group of feature-map buffers: N BRAM36 of 1,024 words with 16 channels x 2 bits.
// Read latency is three cycles after raddr.
module feat_ram_r4 #(
    parameter N = 3
) (
    input  wire        clk_sys,
    input  wire        we,
    input  wire [11:0] waddr,
    input  wire [31:0] wdata,
    input  wire [11:0] raddr,
    output reg  [31:0] rdata_q
);
    wire [32*N-1:0] q;
    genvar b;
    generate
        for (b = 0; b < N; b = b + 1) begin : g_bank
            (* ram_style = "block" *) reg [31:0] mem [0:1023];
            reg [31:0] lat_q, dout_q;
            always @(posedge clk_sys) begin
                if (we && waddr[11:10] == b) mem[waddr[9:0]] <= wdata;
            end
            always @(posedge clk_sys) begin
                if (raddr[11:10] != b) lat_q <= 32'd0;
                else                   lat_q <= mem[raddr[9:0]];
                dout_q <= lat_q;
            end
            assign q[32*b +: 32] = dout_q;
        end
    endgenerate
    integer i;
    reg [31:0] any;
    always @* begin
        any = 32'd0;
        for (i = 0; i < N; i = i + 1) any = any | q[32*i +: 32];
    end
    always @(posedge clk_sys) rdata_q <= any;
endmodule
