// Image buffer, 1,024 pixels x 24 bits (one BRAM36).
// Write side: the image bytes from spi_frame in order (wr_addr 0..3071, HWC: R, G, B per pixel).
//   Bytes 3k and 3k+1 are kept in a register; byte 3k+2 writes the pixel word
//   {B, G, R} = {byte 3k+2, byte 3k+1, byte 3k} at address k (R at [7:0], as cnn_core expects).
//   A write with wr_addr = 0 restarts the byte/pixel counters, so no division by 3 is needed.
// Read side: a start pulse (img_ok) streams the 1,024 pixels on a valid/ready bus, one pixel per
//   cycle when out_ready stays high. Registered BRAM read + 2-entry output buffer; a read is
//   issued only if the buffer can take its data, so out_data stays stable while out_valid is
//   high and no transfer happens (spec v6, section 4).
// The two sides are never active at the same time (spi_frame ignores frames while computing).
module img_buffer (
    input  wire        clk_sys,
    input  wire        rst,
    // write side
    input  wire        wr_en,
    input  wire [11:0] wr_addr,
    input  wire [7:0]  wr_data,
    // read side
    input  wire        start,
    output wire        out_valid,
    input  wire        out_ready,
    output wire [23:0] out_data
);
    localparam [9:0] LAST_PIX = 10'd1023;

    reg [23:0] mem [0:1023];

    // ------------------------------------------------------------------ write
    reg [1:0]  lane_q;
    reg [9:0]  wpix_q;
    reg [15:0] part_q;                  // bytes 3k (at [7:0]) and 3k+1 (at [15:8])
    wire       first_byte = (wr_addr == 12'd0);
    wire [1:0] lane = first_byte ? 2'd0 : lane_q;
    wire [9:0] wpix = first_byte ? 10'd0 : wpix_q;

    always @(posedge clk_sys) begin
        if (wr_en && lane == 2'd2) mem[wpix] <= {wr_data, part_q};
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            lane_q <= 2'd0;
            wpix_q <= 10'd0;
        end else if (wr_en) begin
            case (lane)
                2'd0:    begin part_q[7:0]  <= wr_data; lane_q <= 2'd1; wpix_q <= wpix; end
                2'd1:    begin part_q[15:8] <= wr_data; lane_q <= 2'd2; end
                default: begin lane_q <= 2'd0; wpix_q <= wpix + 10'd1; end
            endcase
        end
    end

    // ------------------------------------------------------------------ read
    reg        active_q;                // reads still to issue
    reg [9:0]  raddr_q;
    reg        inflight_q;              // a read was issued last cycle: rdata_q is valid now
    reg [23:0] rdata_q;
    reg [23:0] b0_q, b1_q;              // output buffer, b0 = head
    reg [1:0]  cnt_q;

    wire pop  = (cnt_q != 2'd0) && out_ready;
    wire push = inflight_q;
    wire [1:0] cnt_next = cnt_q + {1'b0, push} - {1'b0, pop};
    wire issue = active_q && (cnt_next <= 2'd1);

    always @(posedge clk_sys) begin
        if (issue) rdata_q <= mem[raddr_q];
    end

    always @(posedge clk_sys) begin
        if (pop && push) begin
            if (cnt_q == 2'd1) b0_q <= rdata_q;
            else begin b0_q <= b1_q; b1_q <= rdata_q; end
        end else if (push) begin
            if (cnt_q == 2'd0) b0_q <= rdata_q;
            else b1_q <= rdata_q;
        end else if (pop) begin
            b0_q <= b1_q;
        end
    end

    always @(posedge clk_sys) begin
        if (rst) begin
            active_q   <= 1'b0;
            raddr_q    <= 10'd0;
            inflight_q <= 1'b0;
            cnt_q      <= 2'd0;
        end else begin
            inflight_q <= issue;
            cnt_q      <= cnt_next;
            if (start && !active_q) begin
                active_q <= 1'b1;
                raddr_q  <= 10'd0;
            end else if (issue) begin
                raddr_q <= raddr_q + 10'd1;
                if (raddr_q == LAST_PIX) active_q <= 1'b0;
            end
        end
    end

    assign out_valid = (cnt_q != 2'd0);
    assign out_data  = b0_q;
endmodule
