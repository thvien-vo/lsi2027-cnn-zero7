module hello_counter (
    input  wire       clk_sys,
    input  wire       rst,
    input  wire       en,
    output reg  [7:0] count_q
);
    reg [7:0] count_d;

    always @* begin
        if (en) count_d = count_q + 8'd1;
        else    count_d = count_q;
    end

    always @(posedge clk_sys) begin
        if (rst) count_q <= 8'd0;
        else     count_q <= count_d;
    end
endmodule
