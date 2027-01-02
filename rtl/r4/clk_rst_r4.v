// Clock and reset: clk_20m (pin B13) -> MMCME2_BASE -> clk_sys = 20 MHz * MULT / DIV.
// The VCO (20 MHz * MULT) must stay in 600..1,200 MHz (Spartan-7 -1).
//   150 MHz (default): 20 * 52.5 / 7.   120 MHz (define R4_CLK120): 20 * 54 / 9.
//   140 MHz (R4_CLK140): 20 * 56 / 8.   160 MHz (R4_CLK160): 20 * 56 / 7.
// clk_sys and the feedback clock go through BUFGs. rst comes from rst_sync (held >= 16 cycles
// after the MMCM locks).
`ifdef R4_CLK120
`define R4_MULT 54.0
`define R4_DIV  9.0
`elsif R4_CLK140
`define R4_MULT 56.0
`define R4_DIV  8.0
`elsif R4_CLK160
`define R4_MULT 56.0
`define R4_DIV  7.0
`else
`define R4_MULT 52.5
`define R4_DIV  7.0
`endif
module clk_rst_r4 (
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
        .CLKFBOUT_MULT_F(`R4_MULT),
        .CLKFBOUT_PHASE(0.0),
        .CLKOUT0_DIVIDE_F(`R4_DIV),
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
