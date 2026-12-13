`timescale 1ns/1ps
// Bit-exact core testbench for 2-Model Sequential Ensemble k=256 (PAR=1, Ping-Pong RAM).
// Verifies 8 validation images: exact 4x13-bit summed GroupSum counts, labels, input bubbles,
// output backpressure stall, and mid-frame synchronous reset recovery.
module tb_ens2_core;
    initial begin
        #50000000;
        $fatal(1, "Core global timeout");
    end
    localparam N_IMG = 8;
    localparam CNTW  = 13;

    reg clk_sys = 1'b0;
    always #5 clk_sys = ~clk_sys;

    reg                 rst = 1'b1;
    reg                 in_valid = 1'b0;
    wire                in_ready;
    reg  [23:0]         in_data = 24'd0;
    wire                out_valid;
    reg                 out_ready = 1'b1;
    wire [1:0]          out_label;
    wire [4*CNTW-1:0]   out_count;
    reg [4*CNTW-1:0]   stalled_count;
    reg [1:0]          stalled_label;

    lgnp_core u_dut (
        .clk_sys(clk_sys), .rst(rst),
        .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),
        .out_valid(out_valid), .out_ready(out_ready),
        .out_label(out_label), .out_count(out_count)
    );

    reg [23:0] pixels [0:N_IMG*1024-1];
    reg [67:0] expected [0:N_IMG-1];

    integer fd, i, p, cyc, errs, stall_cyc;
    integer exp_lbl, exp_c0, exp_c1, exp_c2, exp_c3;
    integer got_c0, got_c1, got_c2, got_c3;
    string expected_path;

    task send_image;
        input integer idx;
        input integer add_bubbles;
        integer k;
        begin
            for (k = 0; k < 1024; k = k + 1) begin
                if (add_bubbles && ((k % 17) == 5)) begin
                    in_valid = 1'b0;
                    @(posedge clk_sys); #1;
                end
                in_data  = pixels[idx*1024 + k];
                in_valid = 1'b1;
                while (!in_ready) begin
                    @(posedge clk_sys); #1;
                end
                @(posedge clk_sys); #1;
            end
            in_valid = 1'b0;
        end
    endtask

    initial begin
`ifdef ENS2_PIXELS_HEX
        $readmemh(`ENS2_PIXELS_HEX, pixels);
`else
        $readmemh("tb/fixtures/clgn_k256_ens2/pixels.hex", pixels);
`endif
        if (!$value$plusargs("expected=%s", expected_path)) begin
`ifdef ENS2_EXPECTED_HEX
            expected_path = `ENS2_EXPECTED_HEX;
`else
            expected_path = "tb/fixtures/clgn_k256_ens2/expected.hex";
`endif
        end
        fd = $fopen(expected_path, "r");
        if (fd == 0) begin
            $display("ERROR: cannot open expected.hex");
            $fatal(1, "Missing expected counts");
        end
        for (i = 0; i < N_IMG; i = i + 1) begin
            if ($fscanf(fd, "%x %x %x %x %x\n", exp_lbl, exp_c0, exp_c1, exp_c2, exp_c3) != 5) begin
                $display("ERROR: short read on expected.hex line %0d", i);
                $fatal(1, "Short expected counts");
            end
            expected[i] = {exp_lbl[3:0], exp_c3[15:0], exp_c2[15:0], exp_c1[15:0], exp_c0[15:0]};
        end
        $fclose(fd);

        errs = 0;
        rst = 1'b1;
        repeat (6) @(posedge clk_sys); #1;
        rst = 1'b0;
        @(posedge clk_sys); #1;

        // Mid-frame reset check: send 50 pixels then assert reset
        for (p = 0; p < 50; p = p + 1) begin
            in_data  = pixels[p];
            in_valid = 1'b1;
            while (!in_ready) begin @(posedge clk_sys); #1; end
            @(posedge clk_sys); #1;
        end
        in_valid = 1'b0;
        rst = 1'b1;
        repeat (4) @(posedge clk_sys); #1;
        rst = 1'b0;
        @(posedge clk_sys); #1;

        for (i = 0; i < N_IMG; i = i + 1) begin
            out_ready = (i == 1) ? 1'b0 : 1'b1;  // backpressure stall on img 1
            cyc = 0;
            fork
                send_image(i, (i == 2) ? 1 : 0); // input bubbles on img 2
                begin
                    while (!out_valid) begin
                        @(posedge clk_sys); #1;
                        cyc = cyc + 1;
                        if (cyc > 600000) begin
                            $display("TIMEOUT on img %0d", i);
                            $fatal(1, "Core timeout");
                        end
                    end
                end
            join

            if (i == 1) begin
                // Hold out_ready=0 for 10 cycles and verify out_valid & outputs stay stable
                stalled_count = out_count;
                stalled_label = out_label;
                for (stall_cyc = 0; stall_cyc < 10; stall_cyc = stall_cyc + 1) begin
                    @(posedge clk_sys); #1;
                    if (out_valid !== 1'b1 || out_count !== stalled_count || out_label !== stalled_label)
                        $fatal(1, "Output changed during stall");
                end
                out_ready = 1'b1;
            end

            got_c0 = out_count[CNTW-1:0];
            got_c1 = out_count[2*CNTW-1:CNTW];
            got_c2 = out_count[3*CNTW-1:2*CNTW];
            got_c3 = out_count[4*CNTW-1:3*CNTW];

            exp_lbl = expected[i][67:64];
            exp_c3  = expected[i][63:48];
            exp_c2  = expected[i][47:32];
            exp_c1  = expected[i][31:16];
            exp_c0  = expected[i][15:0];

            if (out_label !== exp_lbl[1:0] || got_c0 !== exp_c0 || got_c1 !== exp_c1 || got_c2 !== exp_c2 || got_c3 !== exp_c3) begin
                $display("FAIL img %0d: got lbl=%0d [%0d,%0d,%0d,%0d] exp lbl=%0d [%0d,%0d,%0d,%0d]",
                    i, out_label, got_c0, got_c1, got_c2, got_c3, exp_lbl, exp_c0, exp_c1, exp_c2, exp_c3);
                $fatal(1, "Count/label mismatch");
            end else begin
                $display("PASS img %0d: lbl=%0d counts=[%0d,%0d,%0d,%0d] cycles=%0d",
                    i, out_label, got_c0, got_c1, got_c2, got_c3, cyc);
            end
            $fflush();
            @(posedge clk_sys); #1; // consume out_valid handshake
        end

        if (errs == 0)
            $display("ENS2_CORE_SIM_PASS (8/8 bit-exact)");
        else
            $fatal(1, "ENS2_CORE_SIM_FAIL (errs=%0d)", errs);
        $finish;
    end
endmodule
