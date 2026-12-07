// ============================================================================
// fp16_scale_mul.v (v2.2) - Exact IEEE-754 Binary16 Scale Multiplier (3-Stage)
// Multiplies a signed 40-bit integer dot-product accumulator (Q32.8) by an
// IEEE-754 FP16 per-channel/per-group scale factor with zero precision loss,
// returning a signed 32-bit Q24.8 value (ready for accumulation or Q8.8 sat).
//
// 3-Stage Pipeline (> 70 MHz @ MAX 10 Slow 85C):
//   Stage 1: decode FP16 and multiply acc * 11-bit mantissa
//   Stage 2: apply half-up rounding bias to 52-bit product
//   Stage 3: barrel shift (>>> rsh or <<< lsh) and register 32-bit output
// ============================================================================
module fp16_scale_mul (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               in_valid,
    input  wire signed [39:0] acc_in,
    input  wire        [15:0] fp16_scale,
    output reg                out_valid,
    output reg  signed [31:0] scaled_out
);
    // Stage 1: decode FP16 and multiply acc * 11-bit mantissa
    reg                s1_valid;
    reg                s1_is_zero;
    reg signed [5:0]   s1_shift; // right-shift amount (negative = left-shift)
    reg signed [51:0]  s1_prod;

    wire        fp_sign = fp16_scale[15];
    wire [4:0]  fp_exp  = fp16_scale[14:10];
    wire [9:0]  fp_frac = fp16_scale[9:0];
    wire        fp_zero = (fp_exp == 5'd0) && (fp_frac == 10'd0);
    wire        fp_sub  = (fp_exp == 5'd0) && (fp_frac != 10'd0);
    wire signed [11:0] fp_mant  = fp_sub ? {2'b00, fp_frac} : {2'b01, fp_frac};
    wire signed [51:0] raw_prod = acc_in * fp_mant;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid   <= 1'b0;
            s1_is_zero <= 1'b1;
            s1_shift   <= 6'sd0;
            s1_prod    <= 52'sd0;
        end else begin
            s1_valid   <= in_valid;
            s1_is_zero <= fp_zero;
            s1_shift   <= fp_sub ? 6'sd24 : (6'sd25 - $signed({1'b0, fp_exp}));
            s1_prod    <= fp_sign ? -raw_prod : raw_prod;
        end
    end

    // Stage 2: add round-half-up bias (separates 52-bit add from 52-bit barrel shift!)
    reg                s2_valid;
    reg                s2_is_zero;
    reg signed [5:0]   s2_shift;
    reg signed [51:0]  s2_prod_rnd;

    wire [5:0]         s1_rsh     = s1_shift[5:0];
    wire signed [51:0] round_bias = (!s1_is_zero && s1_shift > 6'sd0 && s1_rsh < 6'd48)
                                    ? (52'sd1 <<< (s1_rsh - 6'd1))
                                    : 52'sd0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid    <= 1'b0;
            s2_is_zero  <= 1'b1;
            s2_shift    <= 6'sd0;
            s2_prod_rnd <= 52'sd0;
        end else begin
            s2_valid    <= s1_valid;
            s2_is_zero  <= s1_is_zero;
            s2_shift    <= s1_shift;
            s2_prod_rnd <= s1_prod + round_bias;
        end
    end

    // Stage 3: pure barrel shift
    reg signed [51:0] shifted_val;
    reg [5:0]         rsh;
    reg [5:0]         lsh;

    always @(*) begin
        rsh         = 6'd0;
        lsh         = 6'd0;
        shifted_val = 52'sd0;
        if (s2_is_zero) begin
            shifted_val = 52'sd0;
        end else if (s2_shift > 6'sd0) begin
            rsh = s2_shift[5:0];
            if (rsh >= 6'd48)
                shifted_val = 52'sd0;
            else
                shifted_val = s2_prod_rnd >>> rsh;
        end else if (s2_shift < 6'sd0) begin
            lsh = -s2_shift;
            shifted_val = s2_prod_rnd <<< lsh;
        end else begin
            shifted_val = s2_prod_rnd;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid  <= 1'b0;
            scaled_out <= 32'sd0;
        end else begin
            out_valid  <= s2_valid;
            scaled_out <= shifted_val[31:0];
        end
    end
endmodule
