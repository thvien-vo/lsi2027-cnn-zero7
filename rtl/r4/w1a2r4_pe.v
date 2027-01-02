// One spatial PE of W1A2-R4: window cache (two pages), skip cache (two pages), 72 x (1 bit x 2 bit)
// products per cycle, accumulator, skip step and one comparator that takes the three thresholds one
// after the other. Stage numbers (s5, s6, ...) count cycles after the word is issued in w1a2r4_core.
// The activation is the number of k with 8 * acc + s * S >= T(k), s = skip value. S and T(k) are
// shared by all PEs (python/r4/gen.py). The stem has s = 0 and needs 17 accumulator bits; all its
// thresholds share the top four bits (STEM_HI), so the comparator stays 16 bits wide.
module w1a2r4_pe #(
    parameter [3:0] STEM_HI = 4'd6
) (
    input  wire         clk_sys,
    // window cache: 9 kernel positions x 8 channels x 2 bits per word
    input  wire [8:0]   we,
    input  wire [4:0]   waddr,
    input  wire [15:0]  wdata,
    input  wire [4:0]   raddr,       // s5
    input  wire [71:0]  weight,      // s6
    input  wire         add,         // s11: a word of this channel
    input  wire         first,       // s11
    input  wire         stem,        // s11: input of weight 2^9 first, then 2^8, .. 2^0
    input  wire         last,        // s12: the sum of the channel is complete
    // skip cache: 16 channels x 2 bits per word
    input  wire         skip_en,     // s11
    input  wire         sk_we,
    input  wire [3:0]   sk_waddr,
    input  wire [31:0]  sk_wdata,
    input  wire [3:0]   sk_raddr,    // s10
    input  wire [3:0]   sk_sel,      // s11
    input  wire [8:0]   step1,       // s12: S
    input  wire [10:0]  step3,       // s12: 3 * S
    input  wire         stem_cmp,    // s13 .. s15
    input  wire [15:0]  cut,         // s13 .. s15: T1, T2, T3
    input  wire         cmp1,        // s13
    input  wire         cmp23,       // s14, s15
    output reg  [31:0]  res_q        // s16: last 16 output channels, oldest at [1:0]
);
    wire [71:0] a0, a1;              // s6
    genvar k, c;
    generate
        for (k = 0; k < 9; k = k + 1) begin : g_k
            (* ram_style = "distributed" *) reg [15:0] cache [0:31];
            reg [15:0] rd_q;
            always @(posedge clk_sys) begin
                if (we[k]) cache[waddr] <= wdata;
                rd_q <= cache[raddr];
            end
            for (c = 0; c < 8; c = c + 1) begin : g_c
                assign a0[8*k+c] = rd_q[2*c];
                assign a1[8*k+c] = rd_q[2*c+1];
            end
        end
    endgenerate

    // A product of a weight bit w and an activation a (0..3) is w ? a : 3 - a = ~(a ^ {w, w}).
    // Two products are added in one 2-bit carry chain whose two LUTs also hold the XNORs.
    reg [2:0] pq [0:35];                         // s7: 0..6
    generate
        for (k = 0; k < 36; k = k + 1) begin : g_pair
            wire [1:0] di = {~(weight[2*k] ^ a1[2*k]), ~(weight[2*k] ^ a0[2*k])};
            wire [1:0] s  = {weight[2*k] ^ a1[2*k] ^ weight[2*k+1] ^ a1[2*k+1],
                             weight[2*k] ^ a0[2*k] ^ weight[2*k+1] ^ a0[2*k+1]};
            wire [3:0] o, co;
            CARRY4 u_c (.CI(1'b0), .CYINIT(1'b0), .DI({2'b0, di}), .S({2'b0, s}), .O(o), .CO(co));
            always @(posedge clk_sys) pq[k] <= {co[1], o[1:0]};
        end
    endgenerate

    // adder tree: 36 -> 12 -> 4 -> 2 -> 1 numbers
    wire [4:0] l1 [0:11];
    wire [6:0] l2 [0:3];                         // at most 54, bit 6 is 0
    wire [7:0] l3;
    reg  [4:0] l1_q [0:11];                      // s8: 0..18
    reg  [5:0] l2_q [0:3];                       // s9: 0..54
    reg  [7:0] l3_q;                             // s10: 0..162
    reg  [5:0] rest_q;                           // s10
    reg  [7:0] u_q;                              // s11
    reg [16:0] acc_q;                            // s12
    generate
        for (k = 0; k < 12; k = k + 1) begin : g_l1
            add3_r4 #(.W(3)) u_a (.a(pq[3*k]), .b(pq[3*k+1]), .c(pq[3*k+2]), .y(l1[k]));
            always @(posedge clk_sys) l1_q[k] <= l1[k];
        end
        for (k = 0; k < 4; k = k + 1) begin : g_l2
            add3_r4 #(.W(5)) u_a (.a(l1_q[3*k]), .b(l1_q[3*k+1]), .c(l1_q[3*k+2]), .y(l2[k]));
            always @(posedge clk_sys) l2_q[k] <= l2[k][5:0];
        end
    endgenerate
    add3_r4 #(.W(6)) u_l3 (.a(l2_q[0]), .b(l2_q[1]), .c(l2_q[2]), .y(l3));
    always @(posedge clk_sys) begin
        l3_q   <= l3;
        rest_q <= l2_q[3];
        u_q    <= l3_q + {2'd0, rest_q};
        if (add) acc_q <= (first ? 17'd0 : stem ? {acc_q[15:0], 1'b0} : acc_q) + {9'd0, u_q};
    end

    (* ram_style = "distributed" *) reg [31:0] skmem [0:15];
    reg [31:0] row_q;                            // s11
    reg [1:0]  skip_q;                           // s12
    wire [10:0] step = (skip_q == 2'd0) ? 11'd0 : (skip_q == 2'd1) ? {2'd0, step1} :
                       (skip_q == 2'd2) ? {1'b0, step1, 1'b0} : step3;
    reg [15:0] sum_q;                            // s13
    reg [3:0]  top_q;                            // s13: not 0 in the stem only
    wire       ge    = sum_q >= cut;
    wire       hi_gt = stem_cmp && (top_q > STEM_HI);
    wire       hi_eq = !stem_cmp || (top_q == STEM_HI);
    wire       hit   = hi_gt || (hi_eq && ge);
    always @(posedge clk_sys) begin
        if (sk_we) skmem[sk_waddr] <= sk_wdata;
        row_q  <= skmem[sk_raddr];
        skip_q <= skip_en ? row_q[{sk_sel, 1'b0} +: 2] : 2'd0;
        if (last) begin
            sum_q <= {acc_q[12:0], 3'd0} + {5'd0, step};
            top_q <= acc_q[16:13];
        end
        if (cmp1)       res_q <= {1'b0, hit, res_q[31:2]};
        else if (cmp23) res_q[31:30] <= res_q[31:30] + {1'b0, hit};
    end
endmodule
