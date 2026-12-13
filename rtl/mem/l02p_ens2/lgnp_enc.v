// Auto-generated dual YCoCg-R thermometer encoder (Model 0 + Model 1 learned thresholds).
module lgnp_enc2 (
    input  wire [23:0] in_data,
    output wire [20:0] enc0,
    output wire [20:0] enc1
);
    wire [9:0] co2_w = ({2'b0, in_data[7:0]} + 10'd256 - {2'b0, in_data[23:16]}) >> 1;
    wire [9:0] ct_w  = {2'b0, in_data[23:16]} + co2_w - 10'd128;
    wire [9:0] cg2_w = ({2'b0, in_data[15:8]} + 10'd256 - ct_w) >> 1;
    wire [9:0] cy_w  = ct_w + cg2_w - 10'd128;
    assign enc0[0] = (cy_w[7:0] >= 8'd46);
    assign enc0[1] = (cy_w[7:0] >= 8'd76);
    assign enc0[2] = (cy_w[7:0] >= 8'd100);
    assign enc0[3] = (cy_w[7:0] >= 8'd111);
    assign enc0[4] = (cy_w[7:0] >= 8'd136);
    assign enc0[5] = (cy_w[7:0] >= 8'd166);
    assign enc0[6] = (cy_w[7:0] >= 8'd220);
    assign enc0[7] = (co2_w[7:0] >= 8'd116);
    assign enc0[8] = (co2_w[7:0] >= 8'd121);
    assign enc0[9] = (co2_w[7:0] >= 8'd134);
    assign enc0[10] = (co2_w[7:0] >= 8'd134);
    assign enc0[11] = (co2_w[7:0] >= 8'd134);
    assign enc0[12] = (co2_w[7:0] >= 8'd134);
    assign enc0[13] = (co2_w[7:0] >= 8'd154);
    assign enc0[14] = (cg2_w[7:0] >= 8'd118);
    assign enc0[15] = (cg2_w[7:0] >= 8'd121);
    assign enc0[16] = (cg2_w[7:0] >= 8'd130);
    assign enc0[17] = (cg2_w[7:0] >= 8'd130);
    assign enc0[18] = (cg2_w[7:0] >= 8'd130);
    assign enc0[19] = (cg2_w[7:0] >= 8'd130);
    assign enc0[20] = (cg2_w[7:0] >= 8'd140);
    assign enc1[0] = (cy_w[7:0] >= 8'd38);
    assign enc1[1] = (cy_w[7:0] >= 8'd70);
    assign enc1[2] = (cy_w[7:0] >= 8'd81);
    assign enc1[3] = (cy_w[7:0] >= 8'd106);
    assign enc1[4] = (cy_w[7:0] >= 8'd139);
    assign enc1[5] = (cy_w[7:0] >= 8'd181);
    assign enc1[6] = (cy_w[7:0] >= 8'd248);
    assign enc1[7] = (co2_w[7:0] >= 8'd114);
    assign enc1[8] = (co2_w[7:0] >= 8'd114);
    assign enc1[9] = (co2_w[7:0] >= 8'd129);
    assign enc1[10] = (co2_w[7:0] >= 8'd129);
    assign enc1[11] = (co2_w[7:0] >= 8'd129);
    assign enc1[12] = (co2_w[7:0] >= 8'd140);
    assign enc1[13] = (co2_w[7:0] >= 8'd160);
    assign enc1[14] = (cg2_w[7:0] >= 8'd123);
    assign enc1[15] = (cg2_w[7:0] >= 8'd124);
    assign enc1[16] = (cg2_w[7:0] >= 8'd139);
    assign enc1[17] = (cg2_w[7:0] >= 8'd139);
    assign enc1[18] = (cg2_w[7:0] >= 8'd139);
    assign enc1[19] = (cg2_w[7:0] >= 8'd139);
    assign enc1[20] = (cg2_w[7:0] >= 8'd139);
endmodule
