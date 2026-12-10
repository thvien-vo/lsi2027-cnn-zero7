// Elastic 2x2 OR pool. W,H even; one bit per channel, no threshold/activation.
module clgn_orpool2 #(parameter W=32,H=32,C=16)(
 input wire clk_sys,rst,input wire in_valid,output wire in_ready,
 input wire [C-1:0] in_data,output reg out_valid,input wire out_ready,
 output reg [C-1:0] out_data
);
 localparam CW=($clog2(W)<1)?1:$clog2(W),RW=($clog2(H)<1)?1:$clog2(H);
 reg [CW-1:0] col;reg [RW-1:0] row;reg [C-1:0] left;
 (* ram_style="distributed" *) reg [C-1:0] above[0:W/2-1];
 wire [C-1:0] hor=left|in_data;
 assign in_ready=!rst&&(!out_valid||out_ready);
 wire push=in_valid&&in_ready;
 always @(posedge clk_sys)begin
  if(rst)begin col<=0;row<=0;out_valid<=0;end
  else begin
   if(out_valid&&out_ready)out_valid<=0;
   if(push)begin
    if(!col[0])left<=in_data;
    else if(!row[0])above[col>>1]<=hor;
    else begin out_data<=hor|above[col>>1];out_valid<=1;end
    if(col==W-1)begin col<=0;row<=(row==H-1)?0:row+1'b1;end else col<=col+1'b1;
   end
  end
 end
endmodule
