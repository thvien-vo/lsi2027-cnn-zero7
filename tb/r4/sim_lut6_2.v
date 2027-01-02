// Simulation model of the Xilinx primitive.
module LUT6_2 #(parameter [63:0] INIT = 64'd0) (
    input wire I0, input wire I1, input wire I2, input wire I3, input wire I4, input wire I5,
    output wire O5, output wire O6
);
    wire [31:0] lo = INIT[31:0];
    assign O5 = lo[{I4, I3, I2, I1, I0}];
    assign O6 = INIT[{I5, I4, I3, I2, I1, I0}];
endmodule
