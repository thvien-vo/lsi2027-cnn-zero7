// Clock and reset (spec section 5): clk_20m (pin B13) -> MMCME2_BASE -> clk_sys = 100 MHz.
// VCO = 20 MHz * 50 / 1 = 1,000 MHz (Spartan-7 -1: 600..1,200 MHz); CLKOUT0 = 1,000 / 10.
// clk_sys and the feedback clock go through BUFGs. rst comes from rst_sync (held >= 16 cycles
// after the MMCM locks). Not simulated with Icarus (UNISIM primitive); checked with Vivado
// (report_clocks, timing) in M04 step 6 and M05.
module clk_rst (
    input  wire clk_20m,
    output wire clk_sys,
    output wire rst
);
    wire clkfb_out, clkfb_buf, clk0, locked;

    /* verilator lint_off PINCONNECTEMPTY */
    MMCME2_BASE #(
        .BANDWIDTH("OPTIMIZED"),
        .CLKIN1_PERIOD(50.0),
        .DIVCLK_DIVIDE(1),
        .CLKFBOUT_MULT_F(50.0),
        .CLKFBOUT_PHASE(0.0),
        .CLKOUT0_DIVIDE_F(10.0),
        .CLKOUT0_DUTY_CYCLE(0.5),
        .CLKOUT0_PHASE(0.0),
        .REF_JITTER1(0.010),
        .STARTUP_WAIT("FALSE")
    ) u_mmcm (
        .CLKIN1(clk_20m),
        .CLKFBIN(clkfb_buf),
        .RST(1'b0),
        .PWRDWN(1'b0),
        .CLKFBOUT(clkfb_out),
        .CLKFBOUTB(),
        .CLKOUT0(clk0),
        .CLKOUT0B(),
        .CLKOUT1(),
        .CLKOUT1B(),
        .CLKOUT2(),
        .CLKOUT2B(),
        .CLKOUT3(),
        .CLKOUT3B(),
        .CLKOUT4(),
        .CLKOUT5(),
        .CLKOUT6(),
        .LOCKED(locked)
    );
    /* verilator lint_on PINCONNECTEMPTY */

    BUFG u_bufg_fb  (.I(clkfb_out), .O(clkfb_buf));
    BUFG u_bufg_sys (.I(clk0),      .O(clk_sys));

    rst_sync #(.HOLD(16)) u_rst (
        .clk_sys(clk_sys),
        .locked(locked),
        .rst(rst)
    );
endmodule
