// Port-only stubs of the Xilinx UNISIM primitives used in rtl/, for verilator lint only.
// Not a model (outputs are constants) and never used for simulation or synthesis; Vivado uses
// its own primitives.
/* verilator lint_off DECLFILENAME */
/* verilator lint_off UNUSEDSIGNAL */
/* verilator lint_off UNUSEDPARAM */
module MMCME2_BASE #(
    parameter BANDWIDTH          = "OPTIMIZED",
    parameter real CLKIN1_PERIOD = 0.0,
    parameter DIVCLK_DIVIDE      = 1,
    parameter real CLKFBOUT_MULT_F    = 5.0,
    parameter real CLKFBOUT_PHASE     = 0.0,
    parameter real CLKOUT0_DIVIDE_F   = 1.0,
    parameter real CLKOUT0_DUTY_CYCLE = 0.5,
    parameter real CLKOUT0_PHASE      = 0.0,
    parameter real REF_JITTER1        = 0.0,
    parameter STARTUP_WAIT       = "FALSE"
) (
    input  wire CLKIN1,
    input  wire CLKFBIN,
    input  wire RST,
    input  wire PWRDWN,
    output wire CLKFBOUT,
    output wire CLKFBOUTB,
    output wire CLKOUT0,
    output wire CLKOUT0B,
    output wire CLKOUT1,
    output wire CLKOUT1B,
    output wire CLKOUT2,
    output wire CLKOUT2B,
    output wire CLKOUT3,
    output wire CLKOUT3B,
    output wire CLKOUT4,
    output wire CLKOUT5,
    output wire CLKOUT6,
    output wire LOCKED
);
    assign CLKFBOUT  = 1'b0;
    assign CLKFBOUTB = 1'b0;
    assign CLKOUT0   = 1'b0;
    assign CLKOUT0B  = 1'b0;
    assign CLKOUT1   = 1'b0;
    assign CLKOUT1B  = 1'b0;
    assign CLKOUT2   = 1'b0;
    assign CLKOUT2B  = 1'b0;
    assign CLKOUT3   = 1'b0;
    assign CLKOUT3B  = 1'b0;
    assign CLKOUT4   = 1'b0;
    assign CLKOUT5   = 1'b0;
    assign CLKOUT6   = 1'b0;
    assign LOCKED    = 1'b0;
endmodule

module BUFG (
    input  wire I,
    output wire O
);
    assign O = I;
endmodule
/* verilator lint_on UNUSEDPARAM */
/* verilator lint_on UNUSEDSIGNAL */
/* verilator lint_on DECLFILENAME */
