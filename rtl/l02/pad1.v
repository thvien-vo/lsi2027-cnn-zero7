// Insert one ZERO BIT-PLANE border around an HxW frame after encoding.
// Input/output are ready/valid. Coordinates advance only on output handshake.
// An idle padder waits for the first input-valid before emitting its top border.
module clgn_pad1 #(parameter W=32,H=32,DW=9)(
 input wire clk_sys,rst,input wire in_valid,output wire in_ready,
 input wire [DW-1:0] in_data,output wire out_valid,input wire out_ready,
 output wire [DW-1:0] out_data
);
 localparam CW=$clog2(W+2),RW=$clog2(H+2);
 reg [CW-1:0] col;reg [RW-1:0] row;reg active;
 wire border=(col==0)||(col==W+1)||(row==0)||(row==H+1);
 assign out_valid=!rst && (active||in_valid) && (border||in_valid);
 assign out_data=border ? {DW{1'b0}}:in_data;
 assign in_ready=!rst && (active||in_valid) && !border && out_ready;
 always @(posedge clk_sys) begin
  if(rst)begin col<=0;row<=0;active<=0;end
  else if(out_valid&&out_ready)begin
   active<=1;
   if(col==W+1)begin
    col<=0;
    if(row==H+1)begin row<=0;active<=0;end else row<=row+1'b1;
   end else col<=col+1'b1;
  end
 end
endmodule
