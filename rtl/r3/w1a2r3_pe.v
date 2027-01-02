// One spatial PE: window cache (two pages), skip cache (two pages), 72 x (1 bit x 2 bit) products
// per cycle, accumulator and three thresholds chosen by the 2-bit skip value.
// Stage numbers (s5, s6, ...) count cycles after the word is issued in w1a2r3_core.
// W1A2-R3: the stem shifts by one bit per cycle and needs 17 accumulator bits. All stem thresholds
// share their top four bits (STEM_HI, checked by gen.py), so the comparators stay 13 bits wide.
module w1a2r3_pe #(
    parameter [3:0] STEM_HI = 4'd6
) (
    input  wire         clk_sys,
    // window cache: 9 kernel positions x 8 channels x 2 bits per word
    input  wire [8:0]   we,
    input  wire [4:0]   waddr,
    input  wire [15:0]  wdata,
    input  wire [4:0]   raddr,       // s4
    input  wire [71:0]  weight,      // s5
    input  wire         stem,        // input of weight 2^9 first, then 2^8, .. 2^0
    input  wire         first,       // s10
    input  wire         last,        // s11
    // skip cache: 16 channels x 2 bits per word
    input  wire         skip_en,
    input  wire         sk_we,
    input  wire [3:0]   sk_waddr,
    input  wire [31:0]  sk_wdata,
    input  wire [3:0]   sk_raddr,    // s8
    input  wire [3:0]   sk_sel,      // s9
    input  wire [155:0] thr,         // s10, four sets of {T3, T2, T1}
    output reg  [31:0]  res_q        // last 16 output channels, oldest at [1:0]
);
    wire [71:0] a0, a1;              // s5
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
    // Two products are added in one 2-bit carry chain whose two LUTs also hold the XNORs, so there
    // is no separate XNOR layer. Vivado does not find this form itself, hence the primitive.
    wire [2:0] pair [0:35];                      // 0..6
    generate
        for (k = 0; k < 36; k = k + 1) begin : g_pair
            wire [1:0] di = {~(weight[2*k] ^ a1[2*k]), ~(weight[2*k] ^ a0[2*k])};
            wire [1:0] s  = {weight[2*k] ^ a1[2*k] ^ weight[2*k+1] ^ a1[2*k+1],
                             weight[2*k] ^ a0[2*k] ^ weight[2*k+1] ^ a0[2*k+1]};
            wire [3:0] o, co;
            CARRY4 u_c (.CI(1'b0), .CYINIT(1'b0), .DI({2'b0, di}), .S({2'b0, s}), .O(o), .CO(co));
            assign pair[k] = {co[1], o[1:0]};
        end
    endgenerate
    reg [2:0]  pq [0:35];                        // s6
    reg [2:0]  c0_q [0:5], c1_q [0:5], c2_q [0:5]; // s7: ones in bit 0, 1, 2 of six pairs
    reg [5:0]  r_q [0:5];                        // s8: sum of six pairs, 0..36
    reg [6:0]  p0_q, p1_q;                       // s9
    reg [7:0]  u_q;                              // s10
    reg [16:0] acc_q;                            // s11
    function [2:0] pop6;
        input [5:0] v;
        pop6 = {2'b0, v[0]} + {2'b0, v[1]} + {2'b0, v[2]} + {2'b0, v[3]} + {2'b0, v[4]} + {2'b0, v[5]};
    endfunction
    integer j;
    always @(posedge clk_sys) begin
        for (j = 0; j < 36; j = j + 1) pq[j] <= pair[j];
        for (j = 0; j < 6; j = j + 1) begin
            c0_q[j] <= pop6({pq[6*j][0], pq[6*j+1][0], pq[6*j+2][0], pq[6*j+3][0], pq[6*j+4][0], pq[6*j+5][0]});
            c1_q[j] <= pop6({pq[6*j][1], pq[6*j+1][1], pq[6*j+2][1], pq[6*j+3][1], pq[6*j+4][1], pq[6*j+5][1]});
            c2_q[j] <= pop6({pq[6*j][2], pq[6*j+1][2], pq[6*j+2][2], pq[6*j+3][2], pq[6*j+4][2], pq[6*j+5][2]});
            r_q[j]  <= {3'b0, c0_q[j]} + {2'b0, c1_q[j], 1'b0} + {1'b0, c2_q[j], 2'b0};
        end
        p0_q <= {1'b0, r_q[0]} + {1'b0, r_q[1]} + {1'b0, r_q[2]};
        p1_q <= {1'b0, r_q[3]} + {1'b0, r_q[4]} + {1'b0, r_q[5]};
        u_q  <= {1'b0, p0_q} + {1'b0, p1_q};
        acc_q <= (first ? 17'd0 : stem ? {acc_q[15:0], 1'b0} : acc_q) + {9'd0, u_q};
    end

    (* ram_style = "distributed" *) reg [31:0] skmem [0:15];
    reg [31:0] row_q;                            // s9
    reg [1:0]  skip_q;                           // s10
    reg [38:0] cut_q;                            // s11
    wire ge1 = acc_q[12:0] >= cut_q[12:0];
    wire ge2 = acc_q[12:0] >= cut_q[25:13];
    wire ge3 = acc_q[12:0] >= cut_q[38:26];
    // the other layers stay below 8,192, so their top bits are 0
    wire hi_gt = stem && (acc_q[16:13] > STEM_HI);
    wire hi_eq = (acc_q[16:13] == (stem ? STEM_HI : 4'd0));
    always @(posedge clk_sys) begin
        if (sk_we) skmem[sk_waddr] <= sk_wdata;
        row_q  <= skmem[sk_raddr];
        skip_q <= skip_en ? row_q[{sk_sel, 1'b0} +: 2] : 2'd0;
        // bit 12 of a threshold is used by the stem only, which always takes set 0 (gen.py)
        cut_q  <= {thr[38], thr[39*skip_q+26 +: 12], thr[25], thr[39*skip_q+13 +: 12],
                   thr[12], thr[39*skip_q +: 12]};
        // T1 <= T2 <= T3 (checked by gen.py), so the count is a thermometer code
        if (last) res_q <= {hi_gt || (hi_eq && ge2), hi_gt || (hi_eq && ((ge1 && !ge2) || ge3)), res_q[31:2]};
    end
endmodule
