// SPI frame protocol of spec section 6 (v5) on top of spi_slave.
//
// States: S_WAIT (waiting for an image), S_BUSY (image accepted, inference running),
// S_DONE (result available, done = 1).
// The role of a frame is fixed when CS_N falls, from the state in the cycle in which
// spi_slave loaded the first MISO byte (state_prev_q), so the role and the first byte agree:
//   S_WAIT -> image frame : every byte is written to the image buffer (address 0..3071);
//                           img_ok pulses when CS_N rises after exactly 3,072 complete bytes;
//                           any other length (short, long, or an incomplete last byte) is
//                           dropped and the state stays S_WAIT.
//   S_BUSY -> ignored     : nothing is written, MISO stays 0.
//   S_DONE -> result frame: MISO sends [0x5A, label, cycles[31:24], [23:16], [15:8], [7:0]],
//                           then 0x00; MOSI is ignored. If CS_N rises after 6 or more complete
//                           bytes the state returns to S_WAIT (done = 0), otherwise it stays
//                           S_DONE and the next result frame starts again from 0x5A.
// MISO is 0 outside result frames (first byte of non-result frames is 0x00, and the MSB of
// 0x5A is 0, so MISO is also 0 while CS_N is high).
// The image buffer itself is outside this block (in top_zero7); a dropped frame may leave
// partial data in it, which is harmless because a result needs img_ok.
// W1A2-R3: same pins and frames as spi_frame. The core already works while the image arrives, so
// img_bad tells it that the frame was dropped.
module spi_frame_r3 #(
    parameter NBYTES = 3072
) (
    input  wire        clk_sys,
    input  wire        rst,
    // SPI pins (asynchronous)
    input  wire        spi_sclk,
    input  wire        spi_mosi,
    input  wire        spi_cs_n,
    output wire        spi_miso,
    // image buffer write port
    output reg         wr_en,
    output reg  [11:0] wr_addr,
    output reg  [7:0]  wr_data,
    output reg         img_ok,          // one-cycle pulse: a complete image is in the buffer
    output reg         img_bad,         // one-cycle pulse: an image frame was dropped
    // result from the core
    input  wire        res_valid,       // one-cycle pulse, taken only in S_BUSY
    input  wire [1:0]  res_label,
    input  wire [31:0] res_cycles,
    output wire        done             // GPIO25
);
    localparam [1:0] S_WAIT = 2'd0, S_BUSY = 2'd1, S_DONE = 2'd2;
    localparam [1:0] R_IGN  = 2'd0, R_IMG  = 2'd1, R_RES  = 2'd2;
    localparam [11:0] CNT_MAX = 12'hFFF;          // saturation; any value > NBYTES is "too long"
    localparam integer NB_I = NBYTES;
    localparam [11:0] NB = NB_I[11:0];
    localparam [11:0] NRES = 12'd6;

    wire       rx_valid;
    wire [7:0] rx_data;
    wire       cs_fall;
    wire       cs_rise;
    wire       partial;
    reg  [7:0] tx_next;

    reg [1:0]  state_q;
    reg [1:0]  state_prev_q;
    reg [1:0]  role_q;
    reg [11:0] cnt_q;            // complete bytes in the current frame (saturating)
    reg [1:0]  label_q;
    reg [31:0] cycles_q;

    wire [7:0] tx_first = (state_q == S_DONE) ? 8'h5A : 8'h00;

    spi_slave u_slave (
        .clk_sys(clk_sys), .rst(rst),
        .spi_sclk(spi_sclk), .spi_mosi(spi_mosi), .spi_cs_n(spi_cs_n), .spi_miso(spi_miso),
        .rx_valid(rx_valid), .rx_data(rx_data),
        .cs_fall(cs_fall), .cs_rise(cs_rise), .partial(partial),
        .tx_first(tx_first), .tx_next(tx_next)
    );

    // byte sent after the current one: index cnt_q + 1 of the result frame
    wire [11:0] next_idx = cnt_q + 12'd1;
    always @* begin
        tx_next = 8'h00;
        if (role_q == R_RES) begin
            case (next_idx)
                12'd1:   tx_next = {6'd0, label_q};
                12'd2:   tx_next = cycles_q[31:24];
                12'd3:   tx_next = cycles_q[23:16];
                12'd4:   tx_next = cycles_q[15:8];
                12'd5:   tx_next = cycles_q[7:0];
                default: tx_next = 8'h00;
            endcase
        end
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            state_q      <= S_WAIT;
            state_prev_q <= S_WAIT;
            role_q       <= R_IGN;
            cnt_q        <= 12'd0;
            label_q      <= 2'd0;
            cycles_q     <= 32'd0;
            wr_en        <= 1'b0;
            wr_addr      <= 12'd0;
            wr_data      <= 8'd0;
            img_ok       <= 1'b0;
            img_bad      <= 1'b0;
        end else begin
            state_prev_q <= state_q;
            wr_en        <= 1'b0;
            img_ok       <= 1'b0;
            img_bad      <= 1'b0;

            if (cs_fall) begin
                cnt_q <= 12'd0;
                case (state_prev_q)
                    S_WAIT:  role_q <= R_IMG;
                    S_DONE:  role_q <= R_RES;
                    default: role_q <= R_IGN;
                endcase
            end else if (rx_valid) begin
                if (cnt_q != CNT_MAX) cnt_q <= cnt_q + 12'd1;
                if (role_q == R_IMG && cnt_q < NB) begin
                    wr_en   <= 1'b1;
                    wr_addr <= cnt_q;
                    wr_data <= rx_data;
                end
            end

            if (cs_rise) begin
                role_q <= R_IGN;
                if (role_q == R_IMG && state_q == S_WAIT) begin
                    img_ok  <= (cnt_q == NB) && !partial;
                    img_bad <= (cnt_q != NB) || partial;
                    if (cnt_q == NB && !partial) state_q <= S_BUSY;
                end else if (role_q == R_RES && state_q == S_DONE && cnt_q >= NRES) begin
                    state_q <= S_WAIT;
                end
            end
            // independent of cs_rise (the cs_rise transitions need S_WAIT or S_DONE), so a
            // result arriving at the end of an ignored frame is not lost
            if (res_valid && state_q == S_BUSY) begin
                label_q  <= res_label;
                cycles_q <= res_cycles;
                state_q  <= S_DONE;
            end
        end
    end

    assign done = (state_q == S_DONE);
endmodule
