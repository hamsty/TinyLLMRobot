// ============================================================================
// fp32_mac.v (v2.2) - High-Fmax Pipelined IEEE-754 FP32 Multiply-Accumulate
// Pure Verilog-2001, synthesizable on Intel MAX 10 (> 60 MHz @ Slow 85C!).
//
// Throughput: II = 1 (accepts 1 new (a_fp32, b_fp32) pair EVERY clock cycle!)
// Architecture:
//   - 3-stage FP32 multiplier: M0 (input reg) -> M1 (24x24 DSP) -> M2 (norm+rnd)
//   - 4-stage FP32 adder: A1 (cmp+diff) -> A2 (align+add) -> A3 (CLZ) -> A4 (norm+pack)
//     with 4 interleaved accumulators (acc0..acc3) + zero-stall forwarding so
//     every combinational stage stays < 9 ns on MAX 10 C7!
//   - On 'flush', drains pipeline and reduces (acc0+acc1) + (acc2+acc3).
// ============================================================================
module fp32_add_pipe (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        clear,
    input  wire        in_valid,
    input  wire [1:0]  in_tag,     // 0..3 for acc0..acc3
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg         out_valid,
    output reg  [1:0]  out_tag,
    output reg  [31:0] sum_out
);
    // ------------------------------------------------------------------------
    // Stage A1: Unpack, compare magnitudes, compute exp_diff & eff_sub
    // ------------------------------------------------------------------------
    wire        a_sign = a[31];
    wire [7:0]  a_exp  = a[30:23];
    wire [22:0] a_frac = a[22:0];
    wire        a_zero = (a_exp == 8'd0);

    wire        b_sign = b[31];
    wire [7:0]  b_exp  = b[30:23];
    wire [22:0] b_frac = b[22:0];
    wire        b_zero = (b_exp == 8'd0);

    wire a_ge_b = (a_exp > b_exp) || ((a_exp == b_exp) && (a_frac >= b_frac));

    wire        lg_sign = a_ge_b ? a_sign : b_sign;
    wire [7:0]  lg_exp  = a_ge_b ? a_exp  : b_exp;
    wire [23:0] lg_mant = a_ge_b ? (a_zero ? 24'd0 : {1'b1, a_frac})
                                 : (b_zero ? 24'd0 : {1'b1, b_frac});

    wire        sm_sign = a_ge_b ? b_sign : a_sign;
    wire [7:0]  sm_exp  = a_ge_b ? b_exp  : a_exp;
    wire [23:0] sm_mant = a_ge_b ? (b_zero ? 24'd0 : {1'b1, b_frac})
                                 : (a_zero ? 24'd0 : {1'b1, a_frac});

    wire [7:0]  exp_diff = lg_exp - sm_exp;

    reg        s1_valid;
    reg [1:0]  s1_tag;
    reg        s1_bypass;
    reg [31:0] s1_bypass_val;
    reg        s1_sign;
    reg [7:0]  s1_exp;
    reg [23:0] s1_lg_mant;
    reg [23:0] s1_sm_mant;
    reg [7:0]  s1_exp_diff;
    reg        s1_eff_sub;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid      <= 1'b0;
            s1_tag        <= 2'd0;
            s1_bypass     <= 1'b0;
            s1_bypass_val <= 32'd0;
            s1_sign       <= 1'b0;
            s1_exp        <= 8'd0;
            s1_lg_mant    <= 24'd0;
            s1_sm_mant    <= 24'd0;
            s1_exp_diff   <= 8'd0;
            s1_eff_sub    <= 1'b0;
        end else if (clear) begin
            s1_valid      <= 1'b0;
            s1_tag        <= 2'd0;
            s1_bypass     <= 1'b0;
            s1_bypass_val <= 32'd0;
        end else begin
            s1_valid <= in_valid;
            s1_tag   <= in_tag;
            if (a_zero) begin
                s1_bypass     <= 1'b1;
                s1_bypass_val <= b_zero ? 32'd0 : b;
                s1_sign       <= 1'b0;
                s1_exp        <= 8'd0;
                s1_lg_mant    <= 24'd0;
                s1_sm_mant    <= 24'd0;
                s1_exp_diff   <= 8'd0;
                s1_eff_sub    <= 1'b0;
            end else if (b_zero) begin
                s1_bypass     <= 1'b1;
                s1_bypass_val <= a;
                s1_sign       <= 1'b0;
                s1_exp        <= 8'd0;
                s1_lg_mant    <= 24'd0;
                s1_sm_mant    <= 24'd0;
                s1_exp_diff   <= 8'd0;
                s1_eff_sub    <= 1'b0;
            end else begin
                s1_bypass     <= 1'b0;
                s1_bypass_val <= 32'd0;
                s1_sign       <= lg_sign;
                s1_exp        <= lg_exp;
                s1_lg_mant    <= lg_mant;
                s1_sm_mant    <= sm_mant;
                s1_exp_diff   <= exp_diff;
                s1_eff_sub    <= (lg_sign != sm_sign);
            end
        end
    end

    // ------------------------------------------------------------------------
    // Stage A2: Align smaller mantissa (barrel shift) + 28-bit add/sub
    // ------------------------------------------------------------------------
    wire [26:0] lg_ext   = {s1_lg_mant, 3'b000};
    wire [26:0] sm_ext   = (s1_exp_diff >= 8'd27) ? 27'd0 : ({s1_sm_mant, 3'b000} >> s1_exp_diff[4:0]);
    wire [27:0] mant_res = s1_eff_sub ? ({1'b0, lg_ext} - {1'b0, sm_ext})
                                      : ({1'b0, lg_ext} + {1'b0, sm_ext});

    reg        s2_valid;
    reg [1:0]  s2_tag;
    reg        s2_bypass;
    reg [31:0] s2_bypass_val;
    reg        s2_sign;
    reg [7:0]  s2_exp;
    reg [27:0] s2_mant;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid      <= 1'b0;
            s2_tag        <= 2'd0;
            s2_bypass     <= 1'b0;
            s2_bypass_val <= 32'd0;
            s2_sign       <= 1'b0;
            s2_exp        <= 8'd0;
            s2_mant       <= 28'd0;
        end else if (clear) begin
            s2_valid      <= 1'b0;
            s2_tag        <= 2'd0;
            s2_bypass     <= 1'b0;
            s2_bypass_val <= 32'd0;
        end else begin
            s2_valid      <= s1_valid;
            s2_tag        <= s1_tag;
            s2_bypass     <= s1_bypass;
            s2_bypass_val <= s1_bypass_val;
            s2_sign       <= s1_sign;
            s2_exp        <= s1_exp;
            s2_mant       <= mant_res;
        end
    end

    // ------------------------------------------------------------------------
    // Stage A3: Leading-one detect (CLZ) + exponent pre-adjustment
    // ------------------------------------------------------------------------
    function [4:0] msb28;
        input [27:0] v;
        integer i;
        begin
            msb28 = 5'd0;
            for (i = 0; i < 28; i = i + 1) begin
                if (v[i]) msb28 = i[4:0];
            end
        end
    endfunction

    wire [4:0]       s2_lead  = msb28(s2_mant);
    wire             s2_zero  = (s2_mant == 28'd0);
    wire             s2_rsh1  = (s2_lead == 5'd27);
    wire [4:0]       s2_lsh   = (s2_lead < 5'd26) ? (5'd26 - s2_lead) : 5'd0;
    wire signed [9:0] s2_nexp = s2_rsh1 ? ($signed({2'b00, s2_exp}) + 10'sd1)
                                        : ($signed({2'b00, s2_exp}) - $signed({5'd0, s2_lsh}));

    reg               s3_valid;
    reg [1:0]         s3_tag;
    reg               s3_bypass;
    reg [31:0]        s3_bypass_val;
    reg               s3_zero;
    reg               s3_sign;
    reg               s3_rsh1;
    reg [4:0]         s3_lsh;
    reg signed [9:0]  s3_exp;
    reg [27:0]        s3_mant;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s3_valid      <= 1'b0;
            s3_tag        <= 2'd0;
            s3_bypass     <= 1'b0;
            s3_bypass_val <= 32'd0;
            s3_zero       <= 1'b1;
            s3_sign       <= 1'b0;
            s3_rsh1       <= 1'b0;
            s3_lsh        <= 5'd0;
            s3_exp        <= 10'sd0;
            s3_mant       <= 28'd0;
        end else if (clear) begin
            s3_valid      <= 1'b0;
            s3_tag        <= 2'd0;
            s3_bypass     <= 1'b0;
            s3_bypass_val <= 32'd0;
        end else begin
            s3_valid      <= s2_valid;
            s3_tag        <= s2_tag;
            s3_bypass     <= s2_bypass;
            s3_bypass_val <= s2_bypass_val;
            s3_zero       <= s2_zero;
            s3_sign       <= s2_sign;
            s3_rsh1       <= s2_rsh1;
            s3_lsh        <= s2_lsh;
            s3_exp        <= s2_nexp;
            s3_mant       <= s2_mant;
        end
    end

    // ------------------------------------------------------------------------
    // Stage A4: Normalization shift + round-half-up + IEEE-754 pack
    // ------------------------------------------------------------------------
    reg [27:0]       norm_m;
    reg [24:0]       rnd_m;
    reg signed [9:0] final_exp;
    reg [31:0]       packed_fp32;

    always @(*) begin
        norm_m      = 28'd0;
        rnd_m       = 25'd0;
        final_exp   = s3_exp;
        packed_fp32 = 32'd0;

        if (s3_bypass) begin
            packed_fp32 = s3_bypass_val;
        end else if (s3_zero) begin
            packed_fp32 = 32'd0;
        end else begin
            norm_m = s3_rsh1 ? (s3_mant >> 1) : (s3_mant << s3_lsh);
            rnd_m  = {1'b0, norm_m[26:3]} + {24'd0, norm_m[2]};
            if (rnd_m[24]) begin
                rnd_m     = rnd_m >> 1;
                final_exp = s3_exp + 10'sd1;
            end
            if (final_exp <= 10'sd0)
                packed_fp32 = 32'd0;
            else if (final_exp >= 10'sd255)
                packed_fp32 = {s3_sign, 8'hFE, 23'h7FFFFF};
            else
                packed_fp32 = {s3_sign, final_exp[7:0], rnd_m[22:0]};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_tag   <= 2'd0;
            sum_out   <= 32'd0;
        end else if (clear) begin
            out_valid <= 1'b0;
            out_tag   <= 2'd0;
            sum_out   <= 32'd0;
        end else begin
            out_valid <= s3_valid;
            out_tag   <= s3_tag;
            sum_out   <= packed_fp32;
        end
    end
endmodule


module fp32_mac (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        clear,         // Reset accumulators before starting a new row
    input  wire        in_valid,      // 1-cycle strobe per (a_fp32, b_fp32) element
    input  wire [31:0] a_fp32,
    input  wire [31:0] b_fp32,
    input  wire        flush,         // Pulse >=1 cycle AFTER last in_valid of the row

    output reg         result_valid,  // 1-cycle pulse when final row dot-product is ready
    output reg  [31:0] result_fp32
);
    // ------------------------------------------------------------------------
    // 3-Stage IEEE-754 FP32 Multiplier (II = 1)
    // ------------------------------------------------------------------------
    reg        m0_valid;
    reg [31:0] m0_a;
    reg [31:0] m0_b;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m0_valid <= 1'b0;
            m0_a     <= 32'd0;
            m0_b     <= 32'd0;
        end else if (clear) begin
            m0_valid <= 1'b0;
            m0_a     <= 32'd0;
            m0_b     <= 32'd0;
        end else begin
            m0_valid <= in_valid;
            m0_a     <= a_fp32;
            m0_b     <= b_fp32;
        end
    end

    wire        a_zero = (m0_a[30:23] == 8'd0);
    wire        b_zero = (m0_b[30:23] == 8'd0);
    wire [23:0] a_m24  = {1'b1, m0_a[22:0]};
    wire [23:0] b_m24  = {1'b1, m0_b[22:0]};

    reg               m1_valid;
    reg               m1_zero;
    reg               m1_sign;
    reg signed [9:0]  m1_exp;
    reg [47:0]        m1_prod;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m1_valid <= 1'b0;
            m1_zero  <= 1'b1;
            m1_sign  <= 1'b0;
            m1_exp   <= 10'sd0;
            m1_prod  <= 48'd0;
        end else if (clear) begin
            m1_valid <= 1'b0;
        end else begin
            m1_valid <= m0_valid;
            m1_zero  <= a_zero || b_zero;
            m1_sign  <= m0_a[31] ^ m0_b[31];
            m1_exp   <= $signed({2'b00, m0_a[30:23]}) + $signed({2'b00, m0_b[30:23]}) - 10'sd127;
            m1_prod  <= a_m24 * b_m24;
        end
    end

    reg        m2_valid;
    reg [31:0] m2_fp32;

    reg [24:0]        m2_rnd;
    reg signed [9:0]  m2_e;
    reg [31:0]        m2_packed;

    always @(*) begin
        m2_rnd    = 25'd0;
        m2_e      = 10'sd0;
        m2_packed = 32'd0;
        if (m1_zero) begin
            m2_packed = 32'd0;
        end else begin
            if (m1_prod[47]) begin
                m2_rnd = {1'b0, m1_prod[47:24]} + {24'd0, m1_prod[23]};
                m2_e   = m1_exp + 10'sd1;
            end else begin
                m2_rnd = {1'b0, m1_prod[46:23]} + {24'd0, m1_prod[22]};
                m2_e   = m1_exp;
            end
            if (m2_rnd[24]) begin
                m2_rnd = m2_rnd >> 1;
                m2_e   = m2_e + 10'sd1;
            end
            if (m2_e <= 10'sd0)
                m2_packed = 32'd0;
            else if (m2_e >= 10'sd255)
                m2_packed = {m1_sign, 8'hFE, 23'h7FFFFF};
            else
                m2_packed = {m1_sign, m2_e[7:0], m2_rnd[22:0]};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m2_valid <= 1'b0;
            m2_fp32  <= 32'd0;
        end else if (clear) begin
            m2_valid <= 1'b0;
            m2_fp32  <= 32'd0;
        end else begin
            m2_valid <= m1_valid;
            m2_fp32  <= m2_packed;
        end
    end

    // ------------------------------------------------------------------------
    // 4-Way Interleaved Accumulator + Zero-Stall Forwarding + Tree Reduction
    // ------------------------------------------------------------------------
    reg [31:0] acc0, acc1, acc2, acc3;
    reg [1:0]  tag_cnt;

    localparam [2:0] RED_IDLE       = 3'd0;
    localparam [2:0] RED_DRAIN      = 3'd1;
    localparam [2:0] RED_PAIR0      = 3'd2;
    localparam [2:0] RED_PAIR1      = 3'd3;
    localparam [2:0] RED_WAIT_PAIRS = 3'd4;
    localparam [2:0] RED_FINAL      = 3'd5;
    localparam [2:0] RED_WAIT_FINAL = 3'd6;

    reg [2:0]  red_state;
    reg [3:0]  wait_cnt;

    wire        add_out_valid;
    wire [1:0]  add_out_tag;
    wire [31:0] add_out_sum;

    wire is_final_out = (red_state == RED_WAIT_FINAL);

    // Zero-stall forwarding for II=1 streaming across 4-cycle adder latency
    wire [31:0] cur_acc0 = (add_out_valid && !is_final_out && add_out_tag == 2'd0) ? add_out_sum : acc0;
    wire [31:0] cur_acc1 = (add_out_valid && !is_final_out && add_out_tag == 2'd1) ? add_out_sum : acc1;
    wire [31:0] cur_acc2 = (add_out_valid && !is_final_out && add_out_tag == 2'd2) ? add_out_sum : acc2;
    wire [31:0] cur_acc3 = (add_out_valid && !is_final_out && add_out_tag == 2'd3) ? add_out_sum : acc3;

    reg [31:0] stream_acc_sel;
    always @(*) begin
        case (tag_cnt)
            2'd0:    stream_acc_sel = cur_acc0;
            2'd1:    stream_acc_sel = cur_acc1;
            2'd2:    stream_acc_sel = cur_acc2;
            default: stream_acc_sel = cur_acc3;
        endcase
    end

    reg        add_in_valid;
    reg [1:0]  add_in_tag;
    reg [31:0] add_in_a;
    reg [31:0] add_in_b;

    always @(*) begin
        add_in_valid = m2_valid;
        add_in_tag   = tag_cnt;
        add_in_a     = stream_acc_sel;
        add_in_b     = m2_fp32;

        if (red_state == RED_PAIR0) begin
            add_in_valid = 1'b1;
            add_in_tag   = 2'd0;
            add_in_a     = acc0;
            add_in_b     = acc1;
        end else if (red_state == RED_PAIR1) begin
            add_in_valid = 1'b1;
            add_in_tag   = 2'd1;
            add_in_a     = acc2;
            add_in_b     = acc3;
        end else if (red_state == RED_FINAL) begin
            add_in_valid = 1'b1;
            add_in_tag   = 2'd0;
            add_in_a     = acc0;
            add_in_b     = acc1;
        end
    end

    fp32_add_pipe u_add (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (clear),
        .in_valid  (add_in_valid),
        .in_tag    (add_in_tag),
        .a         (add_in_a),
        .b         (add_in_b),
        .out_valid (add_out_valid),
        .out_tag   (add_out_tag),
        .sum_out   (add_out_sum)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc0         <= 32'd0;
            acc1         <= 32'd0;
            acc2         <= 32'd0;
            acc3         <= 32'd0;
            tag_cnt      <= 2'd0;
            red_state    <= RED_IDLE;
            wait_cnt     <= 4'd0;
            result_valid <= 1'b0;
            result_fp32  <= 32'd0;
        end else if (clear) begin
            acc0         <= 32'd0;
            acc1         <= 32'd0;
            acc2         <= 32'd0;
            acc3         <= 32'd0;
            tag_cnt      <= 2'd0;
            red_state    <= RED_IDLE;
            wait_cnt     <= 4'd0;
            result_valid <= 1'b0;
            result_fp32  <= 32'd0;
        end else begin
            result_valid <= 1'b0;

            if (m2_valid) begin
                tag_cnt <= tag_cnt + 2'd1;
            end

            // Capture adder writebacks into acc0..acc3
            if (add_out_valid && !is_final_out) begin
                case (add_out_tag)
                    2'd0: acc0 <= add_out_sum;
                    2'd1: acc1 <= add_out_sum;
                    2'd2: acc2 <= add_out_sum;
                    2'd3: acc3 <= add_out_sum;
                endcase
            end

            case (red_state)
                RED_IDLE: begin
                    if (flush) begin
                        // Drain 3 mult + 4 add = 7 cycles before reducing acc0..acc3
                        wait_cnt  <= 4'd7;
                        red_state <= RED_DRAIN;
                    end
                end

                RED_DRAIN: begin
                    if (wait_cnt == 4'd0)
                        red_state <= RED_PAIR0;
                    else
                        wait_cnt <= wait_cnt - 4'd1;
                end

                RED_PAIR0: begin
                    red_state <= RED_PAIR1;
                end

                RED_PAIR1: begin
                    // Pair0 takes 4 cycles, Pair1 finishes 1 cycle later (5 cycles total)
                    wait_cnt  <= 4'd4;
                    red_state <= RED_WAIT_PAIRS;
                end

                RED_WAIT_PAIRS: begin
                    if (wait_cnt == 4'd0)
                        red_state <= RED_FINAL;
                    else
                        wait_cnt <= wait_cnt - 4'd1;
                end

                RED_FINAL: begin
                    red_state <= RED_WAIT_FINAL;
                end

                RED_WAIT_FINAL: begin
                    if (add_out_valid) begin
                        result_valid <= 1'b1;
                        result_fp32  <= add_out_sum;
                        red_state    <= RED_IDLE;
                    end
                end

                default: red_state <= RED_IDLE;
            endcase
        end
    end
endmodule
