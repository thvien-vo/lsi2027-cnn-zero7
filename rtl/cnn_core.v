// Whole network of spec v2 (width_mult = 2) on a pixel stream:
// conv1 3->16 (32x32) -> pool1 -> conv2 16->32 (15x15) -> pool2 -> conv3 32->64 (6x6) -> pool3
// -> fc 256->4 -> argmax. All layers run concurrently, linked by valid/ready.
// Input : 32x32 pixels in row order, channel c (R=0, G=1, B=2) at in_data[c*8 +: 8].
// Output: one label and the 4 int32 logits per image, bit-exact with golden.infer.
// Memory file names are bare names: Vivado finds them with read_mem, simulation passes paths.
module cnn_core #(
    parameter USE_DSP = 1,
    parameter C1_W = "conv1_wp3.mem", parameter C1_B = "conv1_b.mem",
    parameter C1_M = "conv1_m.mem",   parameter C1_N = "conv1_n.mem",
    parameter C2_W = "conv2_wp2.mem", parameter C2_B = "conv2_b.mem",
    parameter C2_M = "conv2_m.mem",   parameter C2_N = "conv2_n.mem",
    parameter C3_W = "conv3_wp2.mem", parameter C3_B = "conv3_b.mem",
    parameter C3_M = "conv3_m.mem",   parameter C3_N = "conv3_n.mem",
    parameter FC_W = "fc_w.mem",      parameter FC_B = "fc_b.mem"
) (
    input  wire         clk_sys,
    input  wire         rst,
    input  wire         in_valid,
    output wire         in_ready,
    input  wire [23:0]  in_data,
    output wire         out_valid,
    input  wire         out_ready,
    output wire [1:0]   out_label,
    output wire [127:0] out_logits
);
    wire         c1_v, c1_r, p1_v, p1_r, c2_v, c2_r, p2_v, p2_r, c3_v, c3_r, p3_v, p3_r;
    wire [127:0] c1_d, p1_d;
    wire [255:0] c2_d, p2_d;
    wire [511:0] c3_d, p3_d;

    conv_layer #(.W(32), .H(32), .C_IN(3), .C_OUT(16), .CP(3), .USE_DSP(USE_DSP),
                 .WFILE(C1_W), .BFILE(C1_B), .MFILE(C1_M), .NFILE(C1_N)) u_conv1 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .out_valid(c1_v), .out_ready(c1_r), .out_data(c1_d));

    maxpool2 #(.W(30), .H(30), .C(16)) u_pool1 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(c1_v), .in_ready(c1_r), .in_data(c1_d),
        .out_valid(p1_v), .out_ready(p1_r), .out_data(p1_d));

    conv_layer #(.W(15), .H(15), .C_IN(16), .C_OUT(32), .CP(2), .USE_DSP(USE_DSP),
                 .WFILE(C2_W), .BFILE(C2_B), .MFILE(C2_M), .NFILE(C2_N)) u_conv2 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(p1_v), .in_ready(p1_r), .in_data(p1_d),
        .out_valid(c2_v), .out_ready(c2_r), .out_data(c2_d));

    maxpool2 #(.W(13), .H(13), .C(32)) u_pool2 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(c2_v), .in_ready(c2_r), .in_data(c2_d),
        .out_valid(p2_v), .out_ready(p2_r), .out_data(p2_d));

    conv_layer #(.W(6), .H(6), .C_IN(32), .C_OUT(64), .CP(2), .USE_DSP(USE_DSP),
                 .WFILE(C3_W), .BFILE(C3_B), .MFILE(C3_M), .NFILE(C3_N)) u_conv3 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(p2_v), .in_ready(p2_r), .in_data(p2_d),
        .out_valid(c3_v), .out_ready(c3_r), .out_data(c3_d));

    maxpool2 #(.W(4), .H(4), .C(64)) u_pool3 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(c3_v), .in_ready(c3_r), .in_data(c3_d),
        .out_valid(p3_v), .out_ready(p3_r), .out_data(p3_d));

    fc_argmax #(.NPIX(4), .C(64), .NO(4), .WFILE(FC_W), .BFILE(FC_B)) u_fc (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(p3_v), .in_ready(p3_r), .in_data(p3_d),
        .out_valid(out_valid), .out_ready(out_ready),
        .out_label(out_label), .out_logits(out_logits));
endmodule
