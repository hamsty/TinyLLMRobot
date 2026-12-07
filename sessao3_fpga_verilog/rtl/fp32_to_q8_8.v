// ============================================================================
// fp32_to_q8_8.v - IEEE-754 FP32 -> Signed int16 (Q8.8) with Rounding & Saturation
// ============================================================================
module fp32_to_q8_8 (
    input  wire        [31:0] f_in,
    output reg  signed [15:0] q_out
);
    wire        sign   = f_in[31];
    wire [7:0]  exp8   = f_in[30:23];
    wire [22:0] frac23 = f_in[22:0];
    wire [24:0] mant25 = {2'b01, frac23};

    wire [7:0] rsh8 = 8'd142 - exp8;

    reg [4:0]  rsh;
    reg [24:0] rounded;

    always @(*) begin
        rsh     = 5'd0;
        rounded = 25'd0;

        if (exp8 < 8'd118) begin
            // |x| < 2^-9 -> rounds to 0 in Q8.8
            q_out = 16'sd0;
        end else if (exp8 >= 8'd134) begin
            // |x| >= 128.0 -> saturate to Q8.8 limits
            q_out = sign ? 16'sh8000 : 16'sd32767;
        end else begin
            // Scale by 2^8 and right-shift 23-bit mantissa -> rsh = 142 - exp8 in [9..24]
            rsh     = rsh8[4:0];
            rounded = (mant25 + (25'd1 << (rsh - 5'd1))) >> rsh;
            if (sign) begin
                if (rounded >= 25'd32768)
                    q_out = 16'sh8000;
                else
                    q_out = -$signed(rounded[15:0]);
            end else begin
                if (rounded >= 25'd32767)
                    q_out = 16'sd32767;
                else
                    q_out = $signed(rounded[15:0]);
            end
        end
    end
endmodule
