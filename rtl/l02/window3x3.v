// Elastic 3x3 window, pixel-major packing: (ky*3+kx)*DW + channel.
// Two asynchronous distributed row memories. Unreset data is overwritten before
// the first valid window; reset clears all validity and coordinates.
module clgn_window3x3 #(parameter W=34,H=34,DW=9)(
 input wire clk_sys,rst,input wire in_valid,output wire in_ready,
 input wire [DW-1:0] in_data,output reg out_valid,input wire out_ready,
 output wire [9*DW-1:0] out_data
);
 localparam CW=$clog2(W),RW=$clog2(H);
 reg [CW-1:0] col;reg [RW-1:0] row;
 (* ram_style="distributed" *) reg [DW-1:0] mem_a[0:W-1],mem_b[0:W-1];
 wire [DW-1:0] r1=mem_a[col],r2=mem_b[col];
 reg [DW-1:0] a0,a1,a2,b0,b1,b2,c0,c1,c2;
 assign in_ready=!rst&&(!out_valid||out_ready);
 wire push=in_valid&&in_ready;
 assign out_data={c2,c1,c0,b2,b1,b0,a2,a1,a0};
 always @(posedge clk_sys)begin
  if(rst)begin col<=0;row<=0;out_valid<=0;end
  else begin
   if(out_valid&&out_ready)out_valid<=0;
   if(push)begin
    out_valid<=(row>=2)&&(col>=2);
    if(col==W-1)begin col<=0;row<=(row==H-1)?0:row+1'b1;end else col<=col+1'b1;
   end
  end
  if(push)begin
   mem_a[col]<=in_data;mem_b[col]<=mem_a[col];
   a0<=a1;a1<=a2;a2<=r2;
   b0<=b1;b1<=b2;b2<=r1;
   c0<=c1;c1<=c2;c2<=in_data;
  end
 end
endmodule
