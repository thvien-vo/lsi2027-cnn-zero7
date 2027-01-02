// Board smoke test for ZERO7: clock, one input from the Raspberry Pi, two on-board LEDs, ILA.
//   clk       B13  20 MHz oscillator
//   rp_gpio27 A4   driven by the Pi
//   led1      R3   1 Hz blink (D5)
//   led2      R2   synchronized copy of rp_gpio27 (D6)
// There is no reset input: registers start from their INIT values at configuration.
// ila_0 is a Vivado IP (4 probes of 1 bit), created separately in the IP Catalog.
module smoke_top (
    input  wire clk,
    input  wire rp_gpio27,
    output wire led1,
    output wire led2
);
    // 1 Hz blink: toggle every half period = 10,000,000 cycles of 20 MHz
    localparam [23:0] HALF_PERIOD_LAST = 24'd9999999;

    reg [23:0] cnt_q  = 24'd0;
    reg        led1_q = 1'b0;

    always @(posedge clk) begin
        if (cnt_q == HALF_PERIOD_LAST) begin
            cnt_q  <= 24'd0;
            led1_q <= ~led1_q;
        end else begin
            cnt_q <= cnt_q + 24'd1;
        end
    end

    wire gpio27_sync;

    sync2ff #(
        .W(1)
    ) u_sync (
        .clk_sys(clk),
        .rst    (1'b0),
        .d_async(rp_gpio27),
        .q      (gpio27_sync)
    );

    assign led1 = led1_q;
    assign led2 = gpio27_sync;

    ila_0 u_ila (
        .clk   (clk),
        .probe0(rp_gpio27),
        .probe1(gpio27_sync),
        .probe2(led1),
        .probe3(led2)
    );
endmodule
