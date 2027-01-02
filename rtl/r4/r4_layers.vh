// Written by python/r4/gen.py.
localparam [8:0] LAST_OP = 9'd294;
localparam [3:0] STEM_HI = 4'd6;   // top bits shared by all stem thresholds
// stem, shortcut, stride 2, log2(input size), log2(output size), words per input / output pixel (code), skip input,
// source group, source rows - 1, source base, skip rows - 1, skip base
function [44:0] load_cfg;
    input [3:0] l;
    case (l)
        4'd0: load_cfg = {1'b1, 1'b0, 1'b0, 3'd5, 3'd5, 2'd1, 2'd0, 1'b0, 1'b0, 3'd3, 12'd0, 3'd3, 12'd0};  // stem
        4'd1: load_cfg = {1'b0, 1'b0, 1'b0, 3'd5, 3'd5, 2'd0, 2'd0, 1'b0, 1'b0, 3'd3, 12'd0, 3'd3, 12'd0};  // b0_c1
        4'd2: load_cfg = {1'b0, 1'b0, 1'b0, 3'd5, 3'd5, 2'd0, 2'd0, 1'b1, 1'b1, 3'd3, 12'd0, 3'd3, 12'd0};  // b0_c2
        4'd3: load_cfg = {1'b0, 1'b1, 1'b1, 3'd5, 3'd4, 2'd0, 2'd1, 1'b0, 1'b0, 3'd3, 12'd384, 3'd3, 12'd0};  // b1_sc
        4'd4: load_cfg = {1'b0, 1'b0, 1'b1, 3'd5, 3'd4, 2'd0, 2'd1, 1'b0, 1'b0, 3'd3, 12'd384, 3'd3, 12'd0};  // b1_c1
        4'd5: load_cfg = {1'b0, 1'b0, 1'b0, 3'd4, 3'd4, 2'd1, 2'd1, 1'b1, 1'b1, 3'd3, 12'd384, 3'd3, 12'd768};  // b1_c2
        4'd6: load_cfg = {1'b0, 1'b0, 1'b0, 3'd4, 3'd4, 2'd1, 2'd1, 1'b0, 1'b0, 3'd3, 12'd1088, 3'd3, 12'd0};  // b2_c1
        4'd7: load_cfg = {1'b0, 1'b0, 1'b0, 3'd4, 3'd4, 2'd1, 2'd1, 1'b1, 1'b1, 3'd3, 12'd704, 3'd3, 12'd1088};  // b2_c2
        4'd8: load_cfg = {1'b0, 1'b1, 1'b1, 3'd4, 3'd3, 2'd1, 2'd2, 1'b0, 1'b0, 3'd7, 12'd1408, 3'd3, 12'd0};  // b3_sc
        4'd9: load_cfg = {1'b0, 1'b0, 1'b1, 3'd4, 3'd3, 2'd1, 2'd2, 1'b0, 1'b0, 3'd7, 12'd1408, 3'd3, 12'd0};  // b3_c1
        4'd10: load_cfg = {1'b0, 1'b0, 1'b0, 3'd3, 3'd3, 2'd2, 2'd2, 1'b1, 1'b1, 3'd7, 12'd1024, 3'd1, 12'd2048};  // b3_c2
        4'd11: load_cfg = {1'b0, 1'b0, 1'b0, 3'd3, 3'd3, 2'd2, 2'd2, 1'b0, 1'b0, 3'd7, 12'd2144, 3'd3, 12'd0};  // b4_c1
        4'd12: load_cfg = {1'b0, 1'b0, 1'b0, 3'd3, 3'd3, 2'd2, 2'd2, 1'b1, 1'b1, 3'd7, 12'd1408, 3'd7, 12'd2144};  // b4_c2
        4'd13: load_cfg = {1'b0, 1'b1, 1'b1, 3'd3, 3'd2, 2'd2, 2'd3, 1'b0, 1'b0, 3'd7, 12'd2528, 3'd3, 12'd0};  // b5_sc
        4'd14: load_cfg = {1'b0, 1'b0, 1'b1, 3'd3, 3'd2, 2'd2, 2'd3, 1'b0, 1'b0, 3'd7, 12'd2528, 3'd3, 12'd0};  // b5_c1
        4'd15: load_cfg = {1'b0, 1'b0, 1'b0, 3'd2, 3'd2, 2'd3, 2'd3, 1'b1, 1'b1, 3'd3, 12'd1792, 3'd3, 12'd2912};  // b5_c2
    endcase
endfunction
// stem, skip input, last layer, words - 1, first value of the word counter, channels - 1, weight base, threshold base
function [44:0] run_cfg;
    input [3:0] l;
    case (l)
        4'd0: run_cfg = {1'b1, 1'b0, 1'b0, 5'd9, 5'd0, 7'd47, 14'd11984, 11'd0};  // stem
        4'd1: run_cfg = {1'b0, 1'b0, 1'b0, 5'd5, 5'd0, 7'd47, 14'd0, 11'd0};  // b0_c1
        4'd2: run_cfg = {1'b0, 1'b1, 1'b0, 5'd5, 5'd0, 7'd47, 14'd288, 11'd48};  // b0_c2
        4'd3: run_cfg = {1'b0, 1'b0, 1'b0, 5'd0, 5'd30, 7'd79, 14'd576, 11'd144};  // b1_sc
        4'd4: run_cfg = {1'b0, 1'b0, 1'b0, 5'd5, 5'd0, 7'd79, 14'd656, 11'd224};  // b1_c1
        4'd5: run_cfg = {1'b0, 1'b1, 1'b0, 5'd9, 5'd0, 7'd79, 14'd1136, 11'd304};  // b1_c2
        4'd6: run_cfg = {1'b0, 1'b0, 1'b0, 5'd9, 5'd0, 7'd79, 14'd1936, 11'd464};  // b2_c1
        4'd7: run_cfg = {1'b0, 1'b1, 1'b0, 5'd9, 5'd0, 7'd79, 14'd2736, 11'd544};  // b2_c2
        4'd8: run_cfg = {1'b0, 1'b0, 1'b0, 5'd1, 5'd31, 7'd95, 14'd3536, 11'd704};  // b3_sc
        4'd9: run_cfg = {1'b0, 1'b0, 1'b0, 5'd9, 5'd0, 7'd95, 14'd3728, 11'd800};  // b3_c1
        4'd10: run_cfg = {1'b0, 1'b1, 1'b0, 5'd11, 5'd0, 7'd95, 14'd4688, 11'd896};  // b3_c2
        4'd11: run_cfg = {1'b0, 1'b0, 1'b0, 5'd11, 5'd0, 7'd95, 14'd5840, 11'd1088};  // b4_c1
        4'd12: run_cfg = {1'b0, 1'b1, 1'b0, 5'd11, 5'd0, 7'd95, 14'd6992, 11'd1184};  // b4_c2
        4'd13: run_cfg = {1'b0, 1'b0, 1'b0, 5'd1, 5'd31, 7'd127, 14'd8144, 11'd1376};  // b5_sc
        4'd14: run_cfg = {1'b0, 1'b0, 1'b0, 5'd11, 5'd0, 7'd127, 14'd8400, 11'd1504};  // b5_c1
        4'd15: run_cfg = {1'b0, 1'b1, 1'b1, 5'd15, 5'd0, 7'd127, 14'd9936, 11'd1632};  // b5_c2
    endcase
endfunction
// stored, group, log2(output size), words per pixel (code), rows - 1, base
function [21:0] store_cfg;
    input [3:0] l;
    case (l)
        4'd0: store_cfg = {1'b1, 1'b0, 3'd5, 2'd0, 3'd3, 12'd0};  // stem
        4'd1: store_cfg = {1'b1, 1'b1, 3'd5, 2'd0, 3'd3, 12'd0};  // b0_c1
        4'd2: store_cfg = {1'b1, 1'b0, 3'd5, 2'd0, 3'd3, 12'd384};  // b0_c2
        4'd3: store_cfg = {1'b1, 1'b0, 3'd4, 2'd1, 3'd3, 12'd768};  // b1_sc
        4'd4: store_cfg = {1'b1, 1'b1, 3'd4, 2'd1, 3'd3, 12'd384};  // b1_c1
        4'd5: store_cfg = {1'b1, 1'b0, 3'd4, 2'd1, 3'd3, 12'd1088};  // b1_c2
        4'd6: store_cfg = {1'b1, 1'b1, 3'd4, 2'd1, 3'd3, 12'd704};  // b2_c1
        4'd7: store_cfg = {1'b1, 1'b0, 3'd4, 2'd1, 3'd7, 12'd1408};  // b2_c2
        4'd8: store_cfg = {1'b1, 1'b0, 3'd3, 2'd2, 3'd1, 12'd2048};  // b3_sc
        4'd9: store_cfg = {1'b1, 1'b1, 3'd3, 2'd2, 3'd7, 12'd1024};  // b3_c1
        4'd10: store_cfg = {1'b1, 1'b0, 3'd3, 2'd2, 3'd7, 12'd2144};  // b3_c2
        4'd11: store_cfg = {1'b1, 1'b1, 3'd3, 2'd2, 3'd7, 12'd1408};  // b4_c1
        4'd12: store_cfg = {1'b1, 1'b0, 3'd3, 2'd2, 3'd7, 12'd2528};  // b4_c2
        4'd13: store_cfg = {1'b1, 1'b0, 3'd2, 2'd3, 3'd3, 12'd2912};  // b5_sc
        4'd14: store_cfg = {1'b1, 1'b1, 3'd2, 2'd3, 3'd3, 12'd1792};  // b5_c1
        4'd15: store_cfg = {1'b0, 1'b0, 3'd2, 2'd3, 3'd3, 12'd0};  // b5_c2
    endcase
endfunction
