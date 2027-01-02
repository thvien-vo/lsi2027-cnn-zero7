// Core test of W1A2-R4, derived from tb_core_r3 with the same vectors: the summed scores after every view, label, number of passes of N images in
// one MODE, every stored feature word of image 0, and the handshake. GAP is the number of clk_sys
// cycles per image byte (1 = as fast as possible, 32 = 25 MHz SPI at 100 MHz, 0 = random 1..8).
// Also: dropped frames (abort) at several points, reset in every view, a commit that comes long
// after the last byte, no result before commit. The stop rule is recomputed here from the scores.
module tb_core_r4 #(parameter MODE = 3, parameter N = 50, parameter GAP = 1, parameter CHECK_INFO = 1,
                    parameter [18:0] M1 = 5000, parameter [18:0] M2 = 10000);
bit clk_sys = 0, rst = 1, wr_en = 0, commit = 0, abort = 0, out_ready = 0;
reg [11:0] wr_addr = 0; reg [7:0] wr_data = 0;
wire out_valid; wire [1:0] label; wire [75:0] scores;
w1a2r4_core #(.MODE(MODE), .M1(M1), .M2(M2)) dut (.label_q(label), .*);
always #5 clk_sys = ~clk_sys;
reg [7:0]  img [0:3072*128-1];
reg [19:0] gold [0:16*128-1];
reg [7:0]  info [0:5*128];
reg [31:0] trace [0:71679];
integer tick = 0, words = 0, t0, tb, base, li, cur = 0, views = 0, best, want;
integer sum [0:3], longest = 0;
integer hist [1:4] = '{0, 0, 0, 0};
integer cyc [1:4] = '{0, 0, 0, 0}, tot [1:4] = '{0, 0, 0, 0};
bit tracing = 0, checking = 0, committed = 0;
integer lw [0:15] = '{3072,3072,3072,1280,1280,1280,1280,1280,384,384,384,384,384,128,128,128};
always @(posedge clk_sys) begin
  tick = tick + 1;
  if (out_valid && !committed) $fatal(1, "VIEW FAIL result before commit");
  if (dut.grp_q[16]) li = dut.op_d_q[16][3:0];        // layer of the group that is stored next
  if (tracing && dut.st_v_q) begin
    // word of pixel (tile, lane) in the full feature map; wrong buffer addresses show up in the next layer
    base = 17920 * dut.view_q + (16 * dut.st_tile_q + dut.st_lane_q) * (li < 3 ? 3 : li < 8 ? 5 : li < 13 ? 6 : 8) + dut.st_grp_q;
    for (integer l = 0; l < li; l++) base += lw[l];
    if (dut.hold_q[dut.st_lane_q] !== trace[base])
      $fatal(1, "TRACE FAIL view %0d layer %0d tile %0d lane %0d group %0d got %h want %h", dut.view_q, li,
             dut.st_tile_q, dut.st_lane_q, dut.st_grp_q, dut.hold_q[dut.st_lane_q], trace[base]);
    words = words + 1;
  end
  // first S_RANK cycle: the sum of the views up to now
  if (checking && dut.state_q == 5 && dut.cnt_q == 0) begin
    if (dut.view_q != views) $fatal(1, "VIEW FAIL image %0d view %0d want %0d", cur, dut.view_q, views);
    for (integer c = 0; c < 4; c++) begin
      sum[c] += $signed(gold[16*cur+4*views+c]);
      if ($signed(scores[19*c+:19]) !== sum[c])
        $fatal(1, "SCORE FAIL image %0d view %0d class %0d got %0d want %0d", cur, views, c, $signed(scores[19*c+:19]), sum[c]);
    end
    views++;
  end
end
function automatic integer margin();   // smallest lead of the best class over the others
  integer b = 0, m = 1 << 30;
  for (integer c = 1; c < 4; c++) if (sum[c] > sum[b]) b = c;
  for (integer c = 0; c < 4; c++) if (c != b && sum[b] - sum[c] < m) m = sum[b] - sum[c];
  return m;
endfunction
task step(input integer n); repeat (n) @(negedge clk_sys); endtask
task bytes(input integer idx, input integer n);
  committed = 0;
  for (integer p = 0; p < n; p++) begin
    wr_en = 1; wr_addr = p; wr_data = img[3072*idx+p]; if (p == 0) tb = tick; step(1);
    wr_en = 0;
    if (GAP == 0) step($urandom_range(0, 7)); else if (GAP > 1) step(GAP - 1);
  end
  t0 = tick;
endtask
task ok;   commit = 1; committed = 1; step(1); commit = 0; endtask
task drop; abort = 1; step(1); abort = 0; endtask
initial begin
  $readmemh("img.mem", img); $readmemh("gold.mem", gold); $readmemh("info.mem", info); $readmemh("trace_0.mem", trace, 0, 35839); $readmemh("trace_1.mem", trace, 35840, 71679);
  if (MODE < 0 || MODE > 4 || N < 1 || GAP < 0 || $isunknown(info[0]) ||
      info[0] < 4 || info[0] > 128 || N > info[0])
    $fatal(1, "INPUT FAIL mode %0d, requested %0d, available %0d", MODE, N, info[0]);
  step(6); rst = 0; step(20);
  // dropped frames: early, in the middle of a band, after the last byte, and after the core is done
  bytes(3, 40);   step(3);  drop(); step(20);
  bytes(2, 1700); step(50); drop(); step(2);
  bytes(1, 3072); step(9);  drop(); step(200);
  bytes(1, 3072); step(700000); drop(); step(20);
  // resets in every view this mode can reach, on the first image that runs the most views
  for (integer i = 0; i < info[0]; i++) if (info[1+5*i+MODE][6:4] > info[1+5*longest+MODE][6:4]) longest = i;
  for (integer v = 0; v < (CHECK_INFO ? info[1+5*longest+MODE][6:4] : 1); v++) begin
    bytes(longest, 3072); step(5); ok();
    while (!(dut.view_q == v && dut.run_q && dut.rop_q[3:0] == 6 && dut.oc_q == 40)) begin
      step(1); if (tick - t0 > 2000000) $fatal(1, "timeout waiting for reset target");
      if (out_valid) $fatal(1, "VIEW FAIL image %0d stopped before view %0d", longest, v);
    end
    rst = 1; step(3); rst = 0; step(20);
    if (out_valid) $fatal(1, "valid after reset");
  end
  for (integer idx = 0; idx < N; idx++) begin
    tracing = idx == 0; words = 0; views = 0; cur = idx; sum = '{0, 0, 0, 0}; checking = 1;
    bytes(idx, 3072);
    step(idx == 4 ? 400000 : 10); ok();                     // image 4: commit after the core is done
    while (!out_valid) begin step(1); if (tick - t0 > 2000000) $fatal(1, "timeout"); end
    checking = 0;
    best = 0;
    for (integer c = 1; c < 4; c++) if (sum[c] > sum[best]) best = c;
    if (label != best) $fatal(1, "LABEL FAIL image %0d got %0d want %0d", idx, label, best);
    if (CHECK_INFO && (label != info[1+5*idx+MODE][1:0] || views != info[1+5*idx+MODE][6:4]))
      $fatal(1, "PASSES FAIL image %0d got %0d/%0d want %0d/%0d", idx, label, views, info[1+5*idx+MODE][1:0], info[1+5*idx+MODE][6:4]);
    // replay the rule
    sum = '{0, 0, 0, 0}; want = 0;
    for (integer v = 0; v < 4; v++) begin
      for (integer c = 0; c < 4; c++) sum[c] += $signed(gold[16*idx+4*v+c]);
      want = v + 1;
      if (v == 0 && (MODE == 0 || ((MODE == 1 || MODE == 3) && margin() >= M1))) break;
      if (v == 1 && (MODE == 1 || MODE == 2 || (MODE == 3 && margin() >= M2))) break;
    end
    if (views != want) $fatal(1, "RULE FAIL image %0d got %0d want %0d", idx, views, want);
    if (idx == 0 && words != 17920 * views) $fatal(1, "trace word count %0d", words);
    tracing = 0;
    hist[views]++;
    if (idx != 4) begin
      if (GAP != 0 && cyc[views] != 0 && cyc[views] != tick - t0) $fatal(1, "cycle count depends on data");
      cyc[views] = tick - t0; tot[views] = tick - tb;
    end
    repeat ($urandom_range(1, 30)) begin
      step(1);
      if (!out_valid || label !== best[1:0]) $fatal(1, "result not held");
      for (integer c = 0; c < 4; c++)
        if ($signed(scores[19*c+:19]) !== sum[c]) $fatal(1, "result not held for class %0d", c);
    end
    out_ready = 1; step(1); out_ready = 0; step(2);
    if (out_valid) $fatal(1, "valid after handshake");
  end
  if (hist[1] + hist[2] + hist[4] != N) $fatal(1, "COUNT FAIL expected %0d images", N);
  $display("CORE_PASS mode %0d gap %0d images %0d, passes 1/2/4: %0d/%0d/%0d, last byte to result cycles %0d/%0d/%0d, first byte to result %0d/%0d/%0d",
           MODE, GAP, hist[1] + hist[2] + hist[4], hist[1], hist[2], hist[4], cyc[1], cyc[2], cyc[4], tot[1], tot[2], tot[4]);
  $finish;
end
endmodule
