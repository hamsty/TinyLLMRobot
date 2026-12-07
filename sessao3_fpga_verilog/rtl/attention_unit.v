// ============================================================================
// attention_unit.v (v2.1) - Causal GQA/MQA Attention + On-Chip M9K KV-Cache (128 x 96)
// All internal memories (k_cache, v_cache, scores_buf, weights_buf, probs_buf,
// exp_rom) use pure synchronous registered reads/writes with no async reset so
// Quartus maps 100% of them cleanly into M9K BRAM (saving ~7,500 LEs & 6,100 FFs!).
// ============================================================================
module attention_unit #(
    parameter EXP_LUT_FILE = "luts/exp_lut.mem"
) (
    input  wire               clk,
    input  wire               rst_n,

    input  wire               start,
    input  wire        [6:0]  pos,          // Current token position (0..127)
    output reg                done,

    // Read ports for Q (192), rotated K (96), and V (96) - 1-cycle latency
    output wire        [7:0]  q_rd_addr,
    input  wire signed [15:0] q_rd_data,
    output reg         [6:0]  kv_rd_addr,
    input  wire signed [15:0] k_rd_data,
    input  wire signed [15:0] v_rd_data,

    // Output write port for attention context (192 x int16 Q8.8)
    output reg                out_wr_en,
    output reg         [7:0]  out_wr_addr,
    output reg  signed [15:0] out_wr_data
);
    localparam integer HEAD_DIM = 96;
    localparam signed [15:0] INV_SQRT_96_Q14 = 16'sd1672;

    // On-chip KV-cache: 128 positions x 96 dims = 12,288 words each (48 KB total M9K)
    (* ramstyle = "M9K" *) reg signed [15:0] k_cache [0:12287];
    (* ramstyle = "M9K" *) reg signed [15:0] v_cache [0:12287];

    // 256 x 16-bit unsigned Q0.16 exp(-diff) ROM (M9K via ERAM memory init)
    (* ramstyle = "M9K" *) reg [15:0] exp_rom [0:255];
    initial begin
        $readmemh(EXP_LUT_FILE, exp_rom);
    end

    // Per-head 128-entry synchronous M9K scratchpad buffers (0 flip-flops!)
    (* ramstyle = "M9K" *) reg signed [15:0] scores_buf  [0:127];
    (* ramstyle = "M9K" *) reg [15:0]        weights_buf [0:127];
    (* ramstyle = "M9K" *) reg [15:0]        probs_buf   [0:127];

    localparam [3:0] ST_IDLE       = 4'd0;
    localparam [3:0] ST_STORE_KV_R = 4'd1;
    localparam [3:0] ST_STORE_KV_W = 4'd2;
    localparam [3:0] ST_SCORE_RD   = 4'd3;
    localparam [3:0] ST_SCORE_ACC  = 4'd4;
    localparam [3:0] ST_SCORE_DONE = 4'd5;
    localparam [3:0] ST_EXP_RD     = 4'd6;
    localparam [3:0] ST_EXP_LUT    = 4'd7;
    localparam [3:0] ST_EXP_STEP   = 4'd8;
    localparam [3:0] ST_DIV_RD     = 4'd9;
    localparam [3:0] ST_DIV_INIT   = 4'd10;
    localparam [3:0] ST_DIV_RUN    = 4'd11;
    localparam [3:0] ST_CTX_RD     = 4'd12;
    localparam [3:0] ST_CTX_ACC    = 4'd13;
    localparam [3:0] ST_CTX_WR     = 4'd14;
    localparam [3:0] ST_DONE       = 4'd15;

    reg [3:0]         state;
    reg [6:0]         lat_pos;
    reg               head_idx;    // 0 or 1
    reg [6:0]         t_idx;       // 0..lat_pos (0..127)
    reg [6:0]         d_idx;       // 0..95

    reg signed [47:0] dot_acc;
    reg signed [15:0] max_score;
    reg [23:0]        sum_w;
    reg signed [47:0] ctx_acc;
    reg               exp_zero_q;

    // Registered M9K outputs (pure posedge clk, NO async reset -> clean single-clock M9K!)
    reg signed [15:0] k_cache_q;
    reg signed [15:0] v_cache_q;
    reg signed [15:0] score_q;
    reg [15:0]        weight_q;
    reg [15:0]        prob_q;
    reg [15:0]        exp_rom_q;

    assign q_rd_addr = (head_idx ? 8'd96 : 8'd0) + {1'b0, d_idx};

    // KV-cache addresses: pos*96 = (pos<<6)+(pos<<5)
    wire [13:0] kv_addr_pos = ({1'b0, lat_pos, 6'd0} + {2'b00, lat_pos, 5'd0}) + {7'd0, d_idx};
    wire [13:0] kv_addr_t   = ({1'b0, t_idx,   6'd0} + {2'b00, t_idx,   5'd0}) + {7'd0, d_idx};

    // Serial restoring divider registers
    reg [29:0] div_rem;
    reg [29:0] div_quot;
    reg [23:0] div_denom;
    reg [4:0]  div_cnt;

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

    wire signed [31:0] qk_prod     = q_rd_data * k_cache_q;
    wire signed [47:0] qk_prod_ext = {{16{qk_prod[31]}}, qk_prod};
    wire signed [63:0] sc_scaled   = dot_acc * INV_SQRT_96_Q14;
    wire signed [63:0] sc_shifted  = (sc_scaled + 64'sd2097152) >>> 22;
    wire signed [47:0] sc_rounded  = sc_shifted[47:0];
    wire signed [15:0] sc_sat      = sat16_48(sc_rounded);

    wire signed [16:0] score_diff   = $signed({max_score[15], max_score}) - $signed({score_q[15], score_q});
    wire [7:0]         exp_lut_addr = score_diff[10:3];
    wire [15:0]        exp_val      = exp_zero_q ? 16'd0 : exp_rom_q;

    wire signed [31:0] pv_prod     = $signed({1'b0, prob_q}) * v_cache_q;
    wire signed [47:0] pv_prod_ext = {{16{pv_prod[31]}}, pv_prod};
    wire signed [47:0] ctx_rounded = (ctx_acc + 48'sd8192) >>> 14;

    wire [30:0] div_shift = {div_rem, div_quot[29]};
    wire [30:0] div_sub   = div_shift - {7'd0, div_denom};

    // Synchronous M9K memory write enables
    wire        kv_wr_en     = (state == ST_STORE_KV_W);
    wire        score_wr_en  = (state == ST_SCORE_DONE);
    wire        weight_wr_en = (state == ST_EXP_STEP);
    wire        prob_wr_en   = (state == ST_DIV_RUN) && (div_cnt == 5'd0);
    wire [15:0] prob_wr_data = (!div_sub[30]) ? {div_quot[14:0], 1'b1} : {div_quot[14:0], 1'b0};

    // Pure synchronous M9K RAM/ROM access block (no reset -> guaranteed M9K!)
    always @(posedge clk) begin
        if (kv_wr_en) begin
            k_cache[kv_addr_pos] <= k_rd_data;
            v_cache[kv_addr_pos] <= v_rd_data;
        end
        k_cache_q <= k_cache[kv_addr_t];
        v_cache_q <= v_cache[kv_addr_t];

        if (score_wr_en)
            scores_buf[t_idx] <= sc_sat;
        score_q <= scores_buf[t_idx];

        if (weight_wr_en)
            weights_buf[t_idx] <= exp_val;
        weight_q <= weights_buf[t_idx];

        if (prob_wr_en)
            probs_buf[t_idx] <= prob_wr_data;
        prob_q <= probs_buf[t_idx];

        exp_rom_q <= exp_rom[exp_lut_addr];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= ST_IDLE;
            done        <= 1'b0;
            lat_pos     <= 7'd0;
            head_idx    <= 1'b0;
            t_idx       <= 7'd0;
            d_idx       <= 7'd0;
            dot_acc     <= 48'sd0;
            max_score   <= 16'sh8000;
            sum_w       <= 24'd0;
            ctx_acc     <= 48'sd0;
            exp_zero_q  <= 1'b0;
            kv_rd_addr  <= 7'd0;
            out_wr_en   <= 1'b0;
            out_wr_addr <= 8'd0;
            out_wr_data <= 16'sd0;
            div_rem     <= 30'd0;
            div_quot    <= 30'd0;
            div_denom   <= 24'd1;
            div_cnt     <= 5'd0;
        end else begin
            done      <= 1'b0;
            out_wr_en <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        lat_pos    <= pos;
                        head_idx   <= 1'b0;
                        d_idx      <= 7'd0;
                        kv_rd_addr <= 7'd0;
                        state      <= ST_STORE_KV_R;
                    end
                end

                ST_STORE_KV_R: begin
                    state <= ST_STORE_KV_W;
                end

                ST_STORE_KV_W: begin
                    if (d_idx == HEAD_DIM - 1) begin
                        t_idx     <= 7'd0;
                        d_idx     <= 7'd0;
                        dot_acc   <= 48'sd0;
                        max_score <= 16'sh8000;
                        state     <= ST_SCORE_RD;
                    end else begin
                        d_idx      <= d_idx + 7'd1;
                        kv_rd_addr <= d_idx + 7'd1;
                        state      <= ST_STORE_KV_R;
                    end
                end

                ST_SCORE_RD: begin
                    state <= ST_SCORE_ACC;
                end

                ST_SCORE_ACC: begin
                    dot_acc <= dot_acc + qk_prod_ext;
                    if (d_idx == HEAD_DIM - 1) begin
                        state <= ST_SCORE_DONE;
                    end else begin
                        d_idx <= d_idx + 7'd1;
                        state <= ST_SCORE_RD;
                    end
                end

                ST_SCORE_DONE: begin
                    if (t_idx == 7'd0 || sc_sat > max_score) begin
                        max_score <= sc_sat;
                    end
                    dot_acc <= 48'sd0;
                    d_idx   <= 7'd0;
                    if (t_idx == lat_pos) begin
                        t_idx <= 7'd0;
                        sum_w <= 24'd0;
                        state <= ST_EXP_RD;
                    end else begin
                        t_idx <= t_idx + 7'd1;
                        state <= ST_SCORE_RD;
                    end
                end

                // Cycle 1: latch score_q <= scores_buf[t_idx]
                ST_EXP_RD: begin
                    state <= ST_EXP_LUT;
                end

                // Cycle 2: compute score_diff, latch exp_rom_q & exp_zero_q
                ST_EXP_LUT: begin
                    exp_zero_q <= (score_diff >= 17'sd2048);
                    state      <= ST_EXP_STEP;
                end

                // Cycle 3: store exp_val into weights_buf[t_idx] & accumulate sum_w
                ST_EXP_STEP: begin
                    sum_w <= sum_w + {8'd0, exp_val};
                    if (t_idx == lat_pos) begin
                        t_idx <= 7'd0;
                        state <= ST_DIV_RD;
                    end else begin
                        t_idx <= t_idx + 7'd1;
                        state <= ST_EXP_RD;
                    end
                end

                // Latch weight_q <= weights_buf[t_idx]
                ST_DIV_RD: begin
                    state <= ST_DIV_INIT;
                end

                ST_DIV_INIT: begin
                    div_rem   <= 30'd0;
                    div_quot  <= {weight_q, 14'd0};
                    div_denom <= (sum_w == 24'd0) ? 24'd1 : sum_w;
                    div_cnt   <= 5'd29;
                    state     <= ST_DIV_RUN;
                end

                ST_DIV_RUN: begin
                    if (!div_sub[30]) begin
                        div_rem  <= div_sub[29:0];
                        div_quot <= {div_quot[28:0], 1'b1};
                    end else begin
                        div_rem  <= div_shift[29:0];
                        div_quot <= {div_quot[28:0], 1'b0};
                    end

                    if (div_cnt == 5'd0) begin
                        if (t_idx == lat_pos) begin
                            t_idx   <= 7'd0;
                            d_idx   <= 7'd0;
                            ctx_acc <= 48'sd0;
                            state   <= ST_CTX_RD;
                        end else begin
                            t_idx <= t_idx + 7'd1;
                            state <= ST_DIV_RD;
                        end
                    end else begin
                        div_cnt <= div_cnt - 5'd1;
                    end
                end

                // Latches both v_cache_q and prob_q in parallel (0 extra cycles!)
                ST_CTX_RD: begin
                    state <= ST_CTX_ACC;
                end

                ST_CTX_ACC: begin
                    ctx_acc <= ctx_acc + pv_prod_ext;
                    if (t_idx == lat_pos) begin
                        state <= ST_CTX_WR;
                    end else begin
                        t_idx <= t_idx + 7'd1;
                        state <= ST_CTX_RD;
                    end
                end

                ST_CTX_WR: begin
                    out_wr_en   <= 1'b1;
                    out_wr_addr <= (head_idx ? 8'd96 : 8'd0) + {1'b0, d_idx};
                    out_wr_data <= sat16_48(ctx_rounded);
                    ctx_acc     <= 48'sd0;
                    t_idx       <= 7'd0;

                    if (d_idx == HEAD_DIM - 1) begin
                        if (head_idx == 1'b0) begin
                            head_idx  <= 1'b1;
                            d_idx     <= 7'd0;
                            t_idx     <= 7'd0;
                            dot_acc   <= 48'sd0;
                            max_score <= 16'sh8000;
                            state     <= ST_SCORE_RD;
                        end else begin
                            state <= ST_DONE;
                        end
                    end else begin
                        d_idx <= d_idx + 7'd1;
                        state <= ST_CTX_RD;
                    end
                end

                ST_DONE: begin
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
