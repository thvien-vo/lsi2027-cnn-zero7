// CNN core, streaming chain (A) of the M04 task (spec sections 2-4):
//   image pixel -> conv1 -> gather16 -> pool1 -> conv2 -> gather32 -> pool2
//               -> conv3 -> gather64 -> pool3 -> fc_argmax -> label + 4 int32 logits
// All links are valid/ready streams; the layers run overlapped in time.
//
// Junctions J0..J10 (index k of the jv_* / jr_* buses):
//   J0 image -> conv1        J1 conv1 -> gather16   J2 gather16 -> pool1   J3 pool1 -> conv2
//   J4 conv2 -> gather32     J5 gather32 -> pool2   J6 pool2 -> conv3      J7 conv3 -> gather64
//   J8 gather64 -> pool3     J9 pool3 -> fc         J10 fc -> output
// jv_up/jr_up: valid/ready on the upstream (producer) side, jv_dn/jr_dn: on the downstream
// (consumer) side. They are equal unless STALL_TEST = 1, which puts a stream_stall gate in
// J1..J9 driven by dbg_stall[k-1] (test only; with STALL_TEST = 0 dbg_stall is not used and
// must be tied to 0).
module cnn_core #(
    parameter MEM_DIR    = "",        // prefix of the .mem file names, e.g. "rtl/mem/"
    parameter STALL_TEST = 0
) (
    input  wire          clk_sys,
    input  wire          rst,
    input  wire          in_valid,
    output wire          in_ready,
    input  wire [23:0]   in_data,       // pixel: R at [7:0], G at [15:8], B at [23:16]
    output wire          out_valid,
    input  wire          out_ready,
    output wire [1:0]    out_label,
    output wire [127:0]  out_logits,    // logit o at [o*32 +: 32]
    input  wire [8:0]    dbg_stall      // J1..J9 stall request (STALL_TEST = 1 only)
);
    localparam P = 8;               // MAC lanes per conv layer; the ROM files are packed for P = 8
    wire [10:0] jv_up, jr_up, jv_dn, jr_dn;

    wire [7:0]   j1_data, j4_data, j7_data;
    wire [127:0] j2_data, j3_data;
    wire [255:0] j5_data, j6_data;
    wire [511:0] j8_data, j9_data;

    // J0 and J10 have no gate
    assign jv_up[0]  = in_valid;
    assign jv_dn[0]  = jv_up[0];
    assign jr_up[0]  = jr_dn[0];
    assign in_ready  = jr_up[0];
    assign jr_dn[10] = out_ready;
    assign jr_up[10] = jr_dn[10];
    assign jv_dn[10] = jv_up[10];
    assign out_valid = jv_dn[10];

    genvar k;
    generate
        if (STALL_TEST != 0) begin : g_stall
            for (k = 1; k <= 9; k = k + 1) begin : g_j
                stream_stall u_gate (
                    .clk_sys(clk_sys), .rst(rst), .stall(dbg_stall[k-1]),
                    .up_valid(jv_up[k]), .up_ready(jr_up[k]),
                    .dn_valid(jv_dn[k]), .dn_ready(jr_dn[k])
                );
            end
        end else begin : g_direct
            for (k = 1; k <= 9; k = k + 1) begin : g_j
                assign jv_dn[k] = jv_up[k];
                assign jr_up[k] = jr_dn[k];
            end
            /* verilator lint_off UNUSEDSIGNAL */
            wire unused_dbg_stall = |dbg_stall;     // test port, tied to 0 in top_zero7
            /* verilator lint_on UNUSEDSIGNAL */
        end
    endgenerate

    // ------------------------------------------------------------------ layer 1
    conv3x3 #(
        .W(32), .H(32), .C_IN(3), .C_OUT(16), .P(P),
        .W_FILE({MEM_DIR, "conv1_w_p8.mem"}), .B_FILE({MEM_DIR, "conv1_b.mem"}),
        .M_FILE({MEM_DIR, "conv1_m.mem"}), .N_FILE({MEM_DIR, "conv1_n.mem"})
    ) u_conv1 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[0]), .in_ready(jr_dn[0]), .in_data(in_data),
        .out_valid(jv_up[1]), .out_ready(jr_up[1]), .out_data(j1_data)
    );
    chan_gather #(.C(16)) u_gather1 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[1]), .in_ready(jr_dn[1]), .in_data(j1_data),
        .out_valid(jv_up[2]), .out_ready(jr_up[2]), .out_data(j2_data)
    );
    maxpool2x2 #(.W(30), .H(30), .C(16)) u_pool1 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[2]), .in_ready(jr_dn[2]), .in_data(j2_data),
        .out_valid(jv_up[3]), .out_ready(jr_up[3]), .out_data(j3_data)
    );

    // ------------------------------------------------------------------ layer 2
    conv3x3 #(
        .W(15), .H(15), .C_IN(16), .C_OUT(32), .P(P),
        .W_FILE({MEM_DIR, "conv2_w_p8.mem"}), .B_FILE({MEM_DIR, "conv2_b.mem"}),
        .M_FILE({MEM_DIR, "conv2_m.mem"}), .N_FILE({MEM_DIR, "conv2_n.mem"})
    ) u_conv2 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[3]), .in_ready(jr_dn[3]), .in_data(j3_data),
        .out_valid(jv_up[4]), .out_ready(jr_up[4]), .out_data(j4_data)
    );
    chan_gather #(.C(32)) u_gather2 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[4]), .in_ready(jr_dn[4]), .in_data(j4_data),
        .out_valid(jv_up[5]), .out_ready(jr_up[5]), .out_data(j5_data)
    );
    maxpool2x2 #(.W(13), .H(13), .C(32)) u_pool2 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[5]), .in_ready(jr_dn[5]), .in_data(j5_data),
        .out_valid(jv_up[6]), .out_ready(jr_up[6]), .out_data(j6_data)
    );

    // ------------------------------------------------------------------ layer 3
    conv3x3 #(
        .W(6), .H(6), .C_IN(32), .C_OUT(64), .P(P),
        .W_FILE({MEM_DIR, "conv3_w_p8.mem"}), .B_FILE({MEM_DIR, "conv3_b.mem"}),
        .M_FILE({MEM_DIR, "conv3_m.mem"}), .N_FILE({MEM_DIR, "conv3_n.mem"})
    ) u_conv3 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[6]), .in_ready(jr_dn[6]), .in_data(j6_data),
        .out_valid(jv_up[7]), .out_ready(jr_up[7]), .out_data(j7_data)
    );
    chan_gather #(.C(64)) u_gather3 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[7]), .in_ready(jr_dn[7]), .in_data(j7_data),
        .out_valid(jv_up[8]), .out_ready(jr_up[8]), .out_data(j8_data)
    );
    maxpool2x2 #(.W(4), .H(4), .C(64)) u_pool3 (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[8]), .in_ready(jr_dn[8]), .in_data(j8_data),
        .out_valid(jv_up[9]), .out_ready(jr_up[9]), .out_data(j9_data)
    );

    // ------------------------------------------------------------------ fc + argmax
    fc_argmax #(
        .NPIX(4), .C(64), .NO(4),
        .WFILE({MEM_DIR, "fc_w.mem"}), .BFILE({MEM_DIR, "fc_b.mem"})
    ) u_fc (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(jv_dn[9]), .in_ready(jr_dn[9]), .in_data(j9_data),
        .out_valid(jv_up[10]), .out_ready(jr_up[10]),
        .out_label(out_label), .out_logits(out_logits)
    );
endmodule
