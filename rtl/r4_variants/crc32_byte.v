// CRC-32 of IEEE 802.3 over a byte stream, the value of zlib.crc32: reflected polynomial
// 0xEDB88320, start value and final XOR 0xFFFFFFFF, least significant bit of a byte first.
// first marks the first byte of a message. crc is valid from the cycle after en until the next en.
module crc32_byte (
    input  wire        clk_sys,
    input  wire        rst,
    input  wire        en,
    input  wire        first,
    input  wire [7:0]  data,
    output wire [31:0] crc
);
    function [31:0] next_crc;
        input [31:0] c;
        input [7:0]  d;
        integer      n;
        begin
            next_crc = c ^ {24'd0, d};
            for (n = 0; n < 8; n = n + 1)
                next_crc = next_crc[0] ? ({1'b0, next_crc[31:1]} ^ 32'hEDB88320) : {1'b0, next_crc[31:1]};
        end
    endfunction

    reg [31:0] crc_q;
    always @(posedge clk_sys) begin
        if (rst)     crc_q <= 32'hFFFFFFFF;
        else if (en) crc_q <= next_crc(first ? 32'hFFFFFFFF : crc_q, data);
    end
    assign crc = ~crc_q;
endmodule
