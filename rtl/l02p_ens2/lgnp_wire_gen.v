// Pipelined (3-cycle) deterministic hardware wiring generators for L02-P Hash-Wire (--wire hash).
// Bit-exact with python/l02_wire.py: zero multipliers (XOR, shifts, small adders only).
// Stage 1: t3 + perm16 Round 0 | Stage 2: perm16 Round 1 | Stage 3: scale_c + parallel 8 leaves.

module lgnp_tree_wire (
    input  wire        clk_sys,
    input  wire [1:0]  blk,
    input  wire [12:0] tree_idx,
    input  wire [15:0] seed,
    output reg  [11:0] c0_out,
    output reg  [11:0] c1_out,
    output reg  [39:0] leaves_out   // 8 leaves x 5 bits: {dx[1:0], dy[1:0], sel}
);
    function [15:0] perm16_r0;
        input [15:0] s;
        input [15:0] i;
        reg   [15:0] x;
        begin
            x = (i ^ s) + 16'h9E37;
            x = x ^ (x >> 8);
            x = x ^ (x << 6);
            perm16_r0 = x;
        end
    endfunction

    function [15:0] perm16_r1;
        input [15:0] x_in;
        reg   [15:0] x;
        begin
            x = x_in + 16'h79B9;
            x = x ^ (x >> 4);
            x = x ^ (x << 10);
            perm16_r1 = x;
        end
    endfunction

    function [11:0] scale_c;
        input [1:0]  b;
        input [15:0] h;
        reg   [20:0] p21;
        begin
            p21 = ({1'b0, h, 4'b0}) + ({3'b0, h, 2'b0}) + ({5'b0, h});
            case (b)
                2'd0:    scale_c = {7'd0, p21[20:16]};   // c_in = 21
                2'd1:    scale_c = {4'd0, h[15:8]};      // c_in = 256
                2'd2:    scale_c = {2'd0, h[15:6]};      // c_in = 1024
                default: scale_c = h[15:4];              // c_in = 4096
            endcase
        end
    endfunction

    function [4:0] step_off;
        input [2:0] sidx;
        input [2:0] j;
        begin
            case ({sidx, j})
                6'o00: step_off = 5'd0;  6'o01: step_off = 5'd1;  6'o02: step_off = 5'd2;  6'o03: step_off = 5'd3;
                6'o04: step_off = 5'd4;  6'o05: step_off = 5'd5;  6'o06: step_off = 5'd6;  6'o07: step_off = 5'd7;
                6'o10: step_off = 5'd0;  6'o11: step_off = 5'd5;  6'o12: step_off = 5'd10; 6'o13: step_off = 5'd15;
                6'o14: step_off = 5'd2;  6'o15: step_off = 5'd7;  6'o16: step_off = 5'd12; 6'o17: step_off = 5'd17;
                6'o20: step_off = 5'd0;  6'o21: step_off = 5'd7;  6'o22: step_off = 5'd14; 6'o23: step_off = 5'd3;
                6'o24: step_off = 5'd10; 6'o25: step_off = 5'd17; 6'o26: step_off = 5'd6;  6'o27: step_off = 5'd13;
                6'o30: step_off = 5'd0;  6'o31: step_off = 5'd11; 6'o32: step_off = 5'd4;  6'o33: step_off = 5'd15;
                6'o34: step_off = 5'd8;  6'o35: step_off = 5'd1;  6'o36: step_off = 5'd12; 6'o37: step_off = 5'd5;
                6'o40: step_off = 5'd0;  6'o41: step_off = 5'd13; 6'o42: step_off = 5'd8;  6'o43: step_off = 5'd3;
                6'o44: step_off = 5'd16; 6'o45: step_off = 5'd11; 6'o46: step_off = 5'd6;  6'o47: step_off = 5'd1;
                default: case (j)
                    3'd0: step_off = 5'd0;  3'd1: step_off = 5'd17; 3'd2: step_off = 5'd16; 3'd3: step_off = 5'd15;
                    3'd4: step_off = 5'd14; 3'd5: step_off = 5'd13; 3'd6: step_off = 5'd12; default: step_off = 5'd11;
                endcase
            endcase
        end
    endfunction

    function [3:0] pos_to_dxdy;
        input [3:0] p;
        begin
            case (p)
                4'd0: pos_to_dxdy = {2'd0, 2'd0};
                4'd1: pos_to_dxdy = {2'd1, 2'd0};
                4'd2: pos_to_dxdy = {2'd2, 2'd0};
                4'd3: pos_to_dxdy = {2'd0, 2'd1};
                4'd4: pos_to_dxdy = {2'd1, 2'd1};
                4'd5: pos_to_dxdy = {2'd2, 2'd1};
                4'd6: pos_to_dxdy = {2'd0, 2'd2};
                4'd7: pos_to_dxdy = {2'd1, 2'd2};
                default: pos_to_dxdy = {2'd2, 2'd2};
            endcase
        end
    endfunction

    // Stage 1: 3*t + perm16 Round 0
    wire [15:0] t3 = ({2'b0, tree_idx, 1'b0}) + {3'b0, tree_idx};
    reg  [15:0] r0_h0_q, r0_h1_q, r0_h2_q;
    reg  [1:0]  blk1_q;

    // Stage 2: perm16 Round 1
    reg  [15:0] h0_q, h1_q, h2_q;
    reg  [1:0]  blk2_q;

    // Stage 3 combinational: c0, c1, leaves from registered h0_q, h1_q, h2_q
    wire [11:0] c0_w   = scale_c(blk2_q, h0_q);
    wire [11:0] c1_raw = scale_c(blk2_q, h1_q);
    reg  [11:0] c_max;
    always @(*) begin
        case (blk2_q)
            2'd0:    c_max = 12'd20;
            2'd1:    c_max = 12'd255;
            2'd2:    c_max = 12'd1023;
            default: c_max = 12'd4095;
        endcase
    end
    wire [11:0] c0_inc = (c0_w == c_max) ? 12'd0 : (c0_w + 12'd1);
    wire [11:0] c1_w   = (c1_raw == c0_w) ? c0_inc : c1_raw;

    wire [12:0] h2l_x18 = ({1'b0, h2_q[7:0], 4'b0}) + ({4'b0, h2_q[7:0], 1'b0});
    wire [10:0] h2h_x6  = ({1'b0, h2_q[15:8], 2'b0}) + ({2'b0, h2_q[15:8], 1'b0});
    wire [4:0]  r0      = h2l_x18[12:8];
    wire [2:0]  sidx    = h2h_x6[10:8];

    wire [39:0] leaves_w;
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : g_leaf
            wire [4:0] off_w = step_off(sidx, j[2:0]);
            wire [5:0] sum_w = {1'b0, r0} + {1'b0, off_w};
            wire [4:0] oj_w  = (sum_w >= 6'd18) ? (sum_w - 6'd18) : sum_w[4:0];
            wire       sel_w = (oj_w >= 5'd9);
            wire [3:0] pos_w = sel_w ? (oj_w - 5'd9) : oj_w[3:0];
            wire [3:0] dxdy  = pos_to_dxdy(pos_w);
            assign leaves_w[5*j +: 5] = {dxdy, sel_w};
        end
    endgenerate

    always @(posedge clk_sys) begin
        // Stage 1
        r0_h0_q <= perm16_r0(seed, t3);
        r0_h1_q <= perm16_r0(seed, t3 + 16'd1);
        r0_h2_q <= perm16_r0(seed, t3 + 16'd2);
        blk1_q  <= blk;
        // Stage 2
        h0_q    <= perm16_r1(r0_h0_q);
        h1_q    <= perm16_r1(r0_h1_q);
        h2_q    <= perm16_r1(r0_h2_q);
        blk2_q  <= blk1_q;
        // Stage 3
        c0_out     <= c0_w;
        c1_out     <= c1_w;
        leaves_out <= leaves_w;
    end
endmodule


module lgnp_head_wire (
    input  wire [1:0]  hl,          // 0: 32768->32768 (m=16), 1: 32768->16384 (m=15), 2: 16384->8192 (m=14)
    input  wire [14:0] gate_idx,
    input  wire [15:0] seed,
    output reg  [14:0] a_out,
    output reg  [14:0] b_out
);
    function [15:0] perm16;
        input [15:0] s;
        input [15:0] i;
        reg   [15:0] x;
        begin
            x = i ^ s;
            x = x + 16'h9E37;
            x = x ^ (x >> 8);
            x = x ^ (x << 6);
            x = x + 16'h79B9;
            x = x ^ (x >> 4);
            x = x ^ (x << 10);
            perm16 = x;
        end
    endfunction

    function [14:0] perm15;
        input [14:0] s;
        input [14:0] i;
        reg   [14:0] x;
        begin
            x = i ^ s;
            x = x + 15'h1E37;
            x = x ^ (x >> 8);
            x = x ^ (x << 6);
            x = x + 15'h79B9;
            x = x ^ (x >> 4);
            x = x ^ (x << 10);
            perm15 = x;
        end
    endfunction

    function [13:0] perm14;
        input [13:0] s;
        input [13:0] i;
        reg   [13:0] x;
        begin
            x = i ^ s;
            x = x + 14'h1E37;
            x = x ^ (x >> 8);
            x = x ^ (x << 6);
            x = x + 14'h39B9;
            x = x ^ (x >> 4);
            x = x ^ (x << 10);
            perm14 = x;
        end
    endfunction

    wire [15:0] p16a = perm16(seed, {1'b0, gate_idx});
    wire [15:0] p16b = perm16(seed, {1'b1, gate_idx});
    wire [14:0] p15a = perm15(seed[14:0], {1'b0, gate_idx[13:0]});
    wire [14:0] p15b = perm15(seed[14:0], {1'b1, gate_idx[13:0]});
    wire [13:0] p14a = perm14(seed[13:0], {1'b0, gate_idx[12:0]});
    wire [13:0] p14b = perm14(seed[13:0], {1'b1, gate_idx[12:0]});

    always @(*) begin
        case (hl)
            2'd0:    begin a_out = p16a[14:0]; b_out = p16b[14:0]; end
            2'd1:    begin a_out = p15a;       b_out = p15b;       end
            default: begin a_out = {1'b0, p14a}; b_out = {1'b0, p14b}; end
        endcase
    end
endmodule
