// Channel gather: byte stream -> pixel stream (spec section 4).
// conv3x3 sends one output byte per transfer in HWC order (channel 0 first); the next layer
// takes one pixel of C channels per transfer, channel c at out_data[c*8 +: 8].
// One pixel register: a byte is accepted while the register is not full, or in the cycle in
// which the full pixel is taken (in_ready = !full || out_ready).
// out_valid stays high with out_data unchanged until the transfer (spec v6, section 4).
module chan_gather #(
    parameter C = 16
) (
    input  wire           clk_sys,
    input  wire           rst,
    input  wire           in_valid,
    output wire           in_ready,
    input  wire [7:0]     in_data,
    output wire           out_valid,
    input  wire           out_ready,
    output wire [C*8-1:0] out_data
);
    function integer clog2;
        input integer v;
        integer r;
        begin
            r = 0;
            while ((1 << r) < v) r = r + 1;
            clog2 = r;
        end
    endfunction

    localparam CW = (clog2(C) < 1) ? 1 : clog2(C);
    localparam integer C_LAST_I = C - 1;
    localparam [CW-1:0] C_LAST = C_LAST_I[CW-1:0];

    reg [C*8-1:0] sh_q;          // datapath, no reset
    reg [CW-1:0]  cnt_q;
    reg           full_q;

    assign in_ready  = !full_q || out_ready;
    assign out_valid = full_q;
    assign out_data  = sh_q;

    wire take = in_valid && in_ready;

    always @(posedge clk_sys) begin
        if (take) begin
            sh_q <= {in_data, sh_q[C*8-1:8]};   // after C bytes the first byte is at [7:0]
        end
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            cnt_q  <= {CW{1'b0}};
            full_q <= 1'b0;
        end else begin
            if (full_q && out_ready) full_q <= 1'b0;
            if (take) begin
                if (cnt_q == C_LAST) begin
                    cnt_q  <= {CW{1'b0}};
                    full_q <= 1'b1;
                end else begin
                    cnt_q <= cnt_q + 1'b1;
                end
            end
        end
    end
endmodule
