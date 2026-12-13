`timescale 1ns/1ps
// Full-system SPI testbench for top_logic_l02 with 2-Model Sequential Ensemble k=256 core.
module tb_ens2_top_spi;
    initial begin
        #20000000;
        $fatal(1, "SPI global timeout");
    end
    localparam N_IMG = 2;

    reg clk_sys = 1'b0;
    always #5 clk_sys = ~clk_sys;

    reg  rst = 1'b1;
    reg  spi_sclk = 1'b0;
    reg  spi_mosi = 1'b0;
    reg  spi_cs_n = 1'b1;
    wire spi_miso;
    wire done;
    wire led_r, led_g, led_b;

    top_logic_l02 u_dut (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .done(done), .led_r(led_r), .led_g(led_g), .led_b(led_b)
    );

    // The shared fixture holds eight images. Only the first two are sent.
    reg [7:0] spi_bytes [0:8*3072-1];
    reg [3:0] exp_lbl [0:N_IMG-1];
    integer fd, i, b, cyc, errs;
    integer t_lbl, t0, t1, t2, t3;
    reg [7:0] rx [0:5];
    reg [31:0] meas_cycles;
    string expected_path;
    reg [31:0] ref_cycles [0:N_IMG-1];
    reg [2:0] wanted_leds;
    integer tick = 0, byte0_tick = -1, results_seen = 0;
    // Observe the protocol events, independently of the DUT cycle counter.
    always @(posedge clk_sys) begin
        tick = tick + 1;
        if (!rst) begin
            if (u_dut.wr_en && u_dut.wr_addr == 0)
                byte0_tick = tick;
            if (u_dut.core_valid) begin
                if (byte0_tick < 0 || results_seen >= N_IMG)
                    $fatal(1, "Unexpected result or missing first-byte event");
                ref_cycles[results_seen] = tick - byte0_tick;
                results_seen = results_seen + 1;
            end
        end
    end

    task spi_xfer_byte;
        input  [7:0] tx_b;
        output [7:0] rx_b;
        input  integer half_clks;
        integer bit_i;
        begin
            rx_b = 8'd0;
            for (bit_i = 7; bit_i >= 0; bit_i = bit_i - 1) begin
                spi_mosi = tx_b[bit_i];
                repeat (half_clks) @(posedge clk_sys);
                spi_sclk = 1'b1;
                #1;
                rx_b[bit_i] = spi_miso;
                repeat (half_clks) @(posedge clk_sys);
                spi_sclk = 1'b0;
            end
        end
    endtask

    initial begin
`ifdef ENS2_SPI_HEX
        $readmemh(`ENS2_SPI_HEX, spi_bytes);
`else
        $readmemh("tb/fixtures/clgn_k256_ens2/spi_bytes.hex", spi_bytes);
`endif
        if (!$value$plusargs("expected=%s", expected_path)) begin
`ifdef ENS2_EXPECTED_HEX
            expected_path = `ENS2_EXPECTED_HEX;
`else
            expected_path = "tb/fixtures/clgn_k256_ens2/expected.hex";
`endif
        end
        fd = $fopen(expected_path, "r");
        if (fd == 0) $fatal(1, "Missing SPI expected file");
        for (i = 0; i < N_IMG; i = i + 1) begin
            if ($fscanf(fd, "%x %x %x %x %x\n", t_lbl, t0, t1, t2, t3) != 5)
                $fatal(1, "Short SPI expected file");
            exp_lbl[i] = t_lbl[3:0];
        end
        $fclose(fd);

        errs = 0;
        rst = 1'b1;
        repeat (10) @(posedge clk_sys);
        rst = 1'b0;
        repeat (10) @(posedge clk_sys);

        for (i = 0; i < N_IMG; i = i + 1) begin
            // Transaction 1: send 3072 RGB bytes at SCLK = clk_sys/4
            spi_cs_n = 1'b0;
            repeat (4) @(posedge clk_sys);
            for (b = 0; b < 3072; b = b + 1) begin
                spi_xfer_byte(spi_bytes[i*3072 + b], rx[0], 2);
            end
            repeat (4) @(posedge clk_sys);
            spi_cs_n = 1'b1;

            // Wait for done
            cyc = 0;
            while (!done) begin
                @(posedge clk_sys);
                cyc = cyc + 1;
                if (cyc > 700000) begin
                    $display("TIMEOUT waiting for done on img %0d", i);
                    $fatal(1, "SPI timeout");
                end
            end

            // Transaction 2: read 6-byte result at SCLK = clk_sys/8
            repeat (4) @(posedge clk_sys);
            spi_cs_n = 1'b0;
            repeat (8) @(posedge clk_sys);
            for (b = 0; b < 6; b = b + 1) begin
                spi_xfer_byte(8'h00, rx[b], 4);
            end
            repeat (8) @(posedge clk_sys);
            spi_cs_n = 1'b1;
            repeat (10) @(posedge clk_sys);

            meas_cycles = {rx[2], rx[3], rx[4], rx[5]};
            case (exp_lbl[i])
                0: wanted_leds = 3'b100;
                1: wanted_leds = 3'b010;
                2: wanted_leds = 3'b001;
                3: wanted_leds = 3'b111;
                default: $fatal(1, "Invalid expected label");
            endcase
            if (results_seen != i+1 || meas_cycles !== ref_cycles[i])
                $fatal(1, "SPI cycle counter mismatch got=%0d expected=%0d", meas_cycles, ref_cycles[i]);
            if ({led_r,led_g,led_b} !== wanted_leds)
                $fatal(1, "LED mismatch");
            if (rx[0] !== 8'h5A || rx[1] !== {6'd0, exp_lbl[i][1:0]} || done !== 1'b0) begin
                $display("FAIL SPI img %0d: hdr=0x%02x lbl=%0d (exp %0d) done=%b cyc=%0d",
                    i, rx[0], rx[1], exp_lbl[i], done, meas_cycles);
                errs = errs + 1;
            end else begin
                $display("PASS SPI img %0d: hdr=0x%02x lbl=%0d LEDs=(%b,%b,%b) total_cycles=%0d (wait_done=%0d)",
                    i, rx[0], rx[1], led_r, led_g, led_b, meas_cycles, cyc);
            end
            $fflush();
        end

        if (errs == 0)
            $display("ENS2_TOP_SPI_SIM_PASS (2/2 exact)");
        else
            $fatal(1, "ENS2_TOP_SPI_SIM_FAIL (errs=%0d)", errs);
        $finish;
    end
endmodule
