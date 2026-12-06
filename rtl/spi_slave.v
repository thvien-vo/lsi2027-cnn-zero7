// SPI slave, mode 0 (CPOL = 0, CPHA = 0), MSB first, 8-bit bytes, oversampled by clk_sys
// (spec section 6).
//
// SCLK, MOSI and CS_N pass through the same 2-FF synchronizer, so their relative timing is
// kept. A rising SCLK edge is detected one cycle after it leaves the synchronizer; MOSI is
// taken from the synchronizer output in that same cycle, i.e. MOSI and SCLK are sampled at
// the same clk_sys edge. The master changes MOSI on the falling edge, half an SCLK period
// away, so the sampled bit is stable when SCLK <= clk_sys/4 (half period >= 2 clk_sys
// cycles, more than the +/-1 cycle uncertainty of the synchronizers).
//
// MISO: bit k+1 is shifted out right after the rising edge that samples bit k is detected,
// 2 to 3 clk_sys cycles after that edge; the master samples it on the next rising edge.
// At SCLK = clk_sys/4 this leaves about one clk_sys cycle of margin (spec v5 timing note).
// The first bit (MSB of tx_first) is on MISO while CS_N is high and when it falls; the next
// byte (tx_next) is loaded on the rising edge that completes a byte.
//
// A byte left incomplete when CS_N rises is dropped; cs_rise then comes with partial = 1.
module spi_slave (
    input  wire       clk_sys,
    input  wire       rst,
    // pins (asynchronous)
    input  wire       spi_sclk,
    input  wire       spi_mosi,
    input  wire       spi_cs_n,
    output wire       spi_miso,
    // byte interface (clk_sys domain)
    output reg        rx_valid,       // one-cycle pulse: rx_data holds a received byte
    output reg  [7:0] rx_data,
    output reg        cs_fall,        // one-cycle pulse: frame start
    output reg        cs_rise,        // one-cycle pulse: frame end
    output reg        partial,        // with cs_rise: the frame ended inside a byte
    input  wire [7:0] tx_first,       // first byte of a frame (loaded while CS_N is high)
    input  wire [7:0] tx_next         // next byte, loaded when a byte completes
);
    wire [2:0] pins_s;
    sync2ff #(.W(3), .RST_VAL(3'b100)) u_sync (
        .clk_sys(clk_sys), .rst(rst),
        .d_async({spi_cs_n, spi_sclk, spi_mosi}),
        .q(pins_s)
    );
    wire cs_n_s = pins_s[2];
    wire sclk_s = pins_s[1];
    wire mosi_s = pins_s[0];

    reg       cs_n_d_q;
    reg       sclk_d_q;
    reg [2:0] bit_cnt_q;
    reg [6:0] rx_sh_q;
    reg [7:0] tx_sh_q;

    // an SCLK edge is counted only when CS_N was already low in the previous sample, so the
    // first rising edge must come at least one clk_sys cycle after CS_N falls
    wire sclk_rise = sclk_s && !sclk_d_q;

    always @(posedge clk_sys) begin
        if (rst) begin
            cs_n_d_q  <= 1'b1;
            sclk_d_q  <= 1'b0;
            bit_cnt_q <= 3'd0;
            rx_sh_q   <= 7'd0;
            tx_sh_q   <= 8'd0;
            rx_valid  <= 1'b0;
            rx_data   <= 8'd0;
            cs_fall   <= 1'b0;
            cs_rise   <= 1'b0;
            partial   <= 1'b0;
        end else begin
            cs_n_d_q <= cs_n_s;
            sclk_d_q <= sclk_s;
            rx_valid <= 1'b0;
            cs_fall  <= !cs_n_s && cs_n_d_q;
            cs_rise  <= cs_n_s && !cs_n_d_q;
            partial  <= cs_n_s && !cs_n_d_q && (bit_cnt_q != 3'd0);
            if (cs_n_s || cs_n_d_q) begin
                // CS_N high, or the cycle in which its fall is seen: idle, first bit ready
                bit_cnt_q <= 3'd0;
                tx_sh_q   <= tx_first;
            end else if (sclk_rise) begin
                bit_cnt_q <= bit_cnt_q + 3'd1;
                if (bit_cnt_q == 3'd7) begin
                    rx_valid <= 1'b1;
                    rx_data  <= {rx_sh_q, mosi_s};
                    tx_sh_q  <= tx_next;
                end else begin
                    rx_sh_q <= {rx_sh_q[5:0], mosi_s};
                    tx_sh_q <= {tx_sh_q[6:0], 1'b0};
                end
            end
        end
    end

    assign spi_miso = tx_sh_q[7];
endmodule
