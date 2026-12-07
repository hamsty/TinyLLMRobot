// ============================================================================
// rms_norm.v (v3) - 32-Bit Burst-Streaming RMSNorm (192-dim, 200 MB/s SDRAM!)
// Consumes 96 x 32-bit words (2 weights/cycle) via burst_rsp_ready handshake
// with 100 MHz SDRAM controller, running 2x faster than v2.
// ============================================================================
module rms_norm #(
    parameter LUT_FILE = "luts/rsqrt_lut.mem"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               abort,

    input  wire               start,
    input  wire               w_is_q8_8,       // 1 when prec_mode==fixed_q8_8, 0 for Q4.12
    input  wire        [24:0] w_base_word,
    output reg                done,

    // Input activation buffer (192 x int16 Q8.8, 1-cycle read latency)
    output wire        [7:0]  x_rd_addr,
    input  wire signed [15:0] x_rd_data,

    // Output normalized buffer (192 x int16 Q8.8)
    output reg                y_wr_en,
    output reg         [7:0]  y_wr_addr,
    output reg  signed [15:0] y_wr_data,

    // 32-Bit Streaming Burst SDRAM Master Read Interface
    output reg                sdram_req_valid,
    output reg         [24:0] sdram_req_addr,
    output reg         [23:0] sdram_req_blen32,
    input  wire               sdram_req_ready,
    input  wire        [31:0] sdram_rsp_rdata32,
    input  wire               sdram_rsp_valid,
    input  wire               sdram_rsp_last,
    output wire               sdram_rsp_ready
);
    localparam integer DIM = 192;

    (* ramstyle = "M9K" *) reg [15:0] rsqrt_rom [0:255];
    initial begin
        $readmemh(LUT_FILE, rsqrt_rom);
    end

    localparam [3:0] ST_IDLE     = 4'd0;
    localparam [3:0] ST_SQ_ADDR  = 4'd1;
    localparam [3:0] ST_SQ_ACC   = 4'd2;
    localparam [3:0] ST_MEAN     = 4'd3;
    localparam [3:0] ST_CLZ_LUT  = 4'd4;
    localparam [3:0] ST_LUT_READ = 4'd5;
    localparam [3:0] ST_REQ_W    = 4'd6;
    localparam [3:0] ST_STREAM_W = 4'd7;
    localparam [3:0] ST_FLUSH1   = 4'd8;
    localparam [3:0] ST_FLUSH2   = 4'd9;
    localparam [3:0] ST_FLUSH3   = 4'd10;
    localparam [3:0] ST_DONE     = 4'd11;

    reg [3:0]         state;
    reg               lat_q8_8;
    reg [7:0]         idx;
    reg               w_half;       // 0=low 16-bit of rdata32, 1=high 16-bit
    reg [24:0]        w_ptr;
    reg [47:0]        sum_sq;
    reg [31:0]        mean_sq;
    reg [7:0]         lut_addr;
    reg [15:0]        inv_m_q14;
    reg signed [5:0]  total_rshift;

    // 3-stage streaming pipeline: p1 -> p1b -> p2 -> y_wr
    reg               p1_valid;
    reg [7:0]         p1_idx;
    reg signed [15:0] p1_x;
    reg signed [15:0] p1_w;

    reg               p1b_valid;
    reg [7:0]         p1b_idx;
    reg signed [47:0] p1b_prod1;
    reg signed [15:0] p1b_w;

    reg               p2_valid;
    reg [7:0]         p2_idx;
    reg signed [15:0] p2_norm_x;
    reg signed [15:0] p2_w;

    // Pop 32-bit word from SDRAM FIFO on the 2nd (high) 16-bit weight
    wire w_fire = (state == ST_STREAM_W) && sdram_rsp_valid;
    assign sdram_rsp_ready = w_fire && w_half;
    assign x_rd_addr = w_fire ? (idx + 8'd1) : idx;

    wire signed [15:0] cur_w = w_half ? $signed(sdram_rsp_rdata32[31:16])
                                      : $signed(sdram_rsp_rdata32[15:0]);

    function [4:0] find_msb32;
        input [31:0] v;
        integer b;
        begin
            find_msb32 = 5'd0;
            for (b = 0; b < 32; b = b + 1) begin
                if (v[b]) find_msb32 = b[4:0];
            end
        end
    endfunction

    function signed [15:0] sat16_48;
        input signed [47:0] v;
        begin
            if (v > 48'sd32767)
                sat16_48 = 16'sd32767;
            else if (v < -48'sd32768)
                sat16_48 = 16'sh8000;
            else
                sat16_48 = v[15:0];
        end
    endfunction

    wire signed [31:0] x_sq_s    = x_rd_data * x_rd_data;
    wire [63:0]        mean_prod = sum_sq * 64'd87381;
    wire [4:0]         msb_k     = find_msb32(mean_sq);
    wire [4:0]         k_even    = {msb_k[4:1], 1'b0};
    wire               k_odd     = msb_k[0];
    wire [31:0]        frac_tmp  = (msb_k >= 5'd7) ? (mean_sq >> (msb_k - 5'd7))
                                                   : (mean_sq << (5'd7 - msb_k));
    wire [6:0]         frac7     = frac_tmp[6:0];

    always @(posedge clk) begin
        inv_m_q14 <= rsqrt_rom[lut_addr];
    end

    wire signed [47:0] prod1 = $signed(p1_x) * $signed({1'b0, inv_m_q14});
    reg  signed [47:0] shifted_norm;
    reg  [5:0]         rsh;
    reg  [5:0]         lsh;

    always @(*) begin
        rsh          = 6'd0;
        lsh          = 6'd0;
        shifted_norm = p1b_prod1;
        if (total_rshift > 6'sd0) begin
            rsh          = total_rshift[5:0];
            shifted_norm = (p1b_prod1 + (48'sd1 <<< (rsh - 6'd1))) >>> rsh;
        end else if (total_rshift < 6'sd0) begin
            lsh          = -total_rshift;
            shifted_norm = p1b_prod1 <<< lsh;
        end else begin
            shifted_norm = p1b_prod1;
        end
    end

    wire signed [31:0] prod2     = p2_norm_x * p2_w;
    wire signed [47:0] prod2_ext = {{16{prod2[31]}}, prod2};
    wire signed [47:0] y_q4_rnd  = (prod2_ext + 48'sd2048) >>> 12;
    wire signed [47:0] y_q8_rnd  = (prod2_ext + 48'sd128)  >>> 8;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= ST_IDLE;
            done             <= 1'b0;
            lat_q8_8         <= 1'b0;
            idx              <= 8'd0;
            w_half           <= 1'b0;
            w_ptr            <= 25'd0;
            sum_sq           <= 48'd0;
            mean_sq          <= 32'd1;
            lut_addr         <= 8'd0;
            total_rshift     <= 6'sd0;
            p1_valid         <= 1'b0;
            p1_idx           <= 8'd0;
            p1_x             <= 16'sd0;
            p1_w             <= 16'sd0;
            p1b_valid        <= 1'b0;
            p1b_idx          <= 8'd0;
            p1b_prod1        <= 48'sd0;
            p1b_w            <= 16'sd0;
            p2_valid         <= 1'b0;
            p2_idx           <= 8'd0;
            p2_norm_x        <= 16'sd0;
            p2_w             <= 16'sd0;
            y_wr_en          <= 1'b0;
            y_wr_addr        <= 8'd0;
            y_wr_data        <= 16'sd0;
            sdram_req_valid  <= 1'b0;
            sdram_req_addr   <= 25'd0;
            sdram_req_blen32 <= 24'd96;
        end else if (abort) begin
            state           <= ST_IDLE;
            done            <= 1'b0;
            p1_valid        <= 1'b0;
            p1b_valid       <= 1'b0;
            p2_valid        <= 1'b0;
            y_wr_en         <= 1'b0;
            sdram_req_valid <= 1'b0;
        end else begin
            done            <= 1'b0;
            sdram_req_valid <= 1'b0;

            p1_valid  <= w_fire;
            p1_idx    <= idx;
            p1_x      <= x_rd_data;
            p1_w      <= cur_w;

            p1b_valid <= p1_valid;
            p1b_idx   <= p1_idx;
            p1b_prod1 <= prod1;
            p1b_w     <= p1_w;

            p2_valid  <= p1b_valid;
            p2_idx    <= p1b_idx;
            p2_norm_x <= sat16_48(shifted_norm);
            p2_w      <= p1b_w;

            y_wr_en   <= p2_valid;
            y_wr_addr <= p2_idx;
            y_wr_data <= lat_q8_8 ? sat16_48(y_q8_rnd) : sat16_48(y_q4_rnd);

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        lat_q8_8 <= w_is_q8_8;
                        idx      <= 8'd0;
                        w_half   <= 1'b0;
                        w_ptr    <= w_base_word;
                        sum_sq   <= 48'd0;
                        state    <= ST_SQ_ADDR;
                    end
                end

                ST_SQ_ADDR: state <= ST_SQ_ACC;

                ST_SQ_ACC: begin
                    sum_sq <= sum_sq + {16'd0, x_sq_s[31:0]};
                    if (idx == DIM - 1) begin
                        state <= ST_MEAN;
                    end else begin
                        idx   <= idx + 8'd1;
                        state <= ST_SQ_ADDR;
                    end
                end

                ST_MEAN: begin
                    mean_sq <= (mean_prod[55:24] == 32'd0) ? 32'd1 : (mean_prod[55:24] + 32'd1);
                    state   <= ST_CLZ_LUT;
                end

                ST_CLZ_LUT: begin
                    lut_addr     <= {k_odd, frac7};
                    total_rshift <= 6'sd6 + $signed({2'b00, k_even[4:1]});
                    state        <= ST_LUT_READ;
                end

                ST_LUT_READ: begin
                    idx    <= 8'd0;
                    w_half <= 1'b0;
                    state  <= ST_REQ_W;
                end

                ST_REQ_W: begin
                    if (sdram_req_ready) begin
                        sdram_req_valid  <= 1'b1;
                        sdram_req_addr   <= w_ptr;
                        sdram_req_blen32 <= 24'd96; // 96 x 32-bit = 192 weights
                        state            <= ST_STREAM_W;
                    end
                end

                ST_STREAM_W: begin
                    if (sdram_rsp_valid) begin
                        idx    <= idx + 8'd1;
                        w_half <= ~w_half;
                        if (w_half && sdram_rsp_last) begin
                            state <= ST_FLUSH1;
                        end
                    end
                end

                ST_FLUSH1: state <= ST_FLUSH2;
                ST_FLUSH2: state <= ST_FLUSH3;
                ST_FLUSH3: state <= ST_DONE;

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
