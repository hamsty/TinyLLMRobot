// ============================================================================
// q8_8_to_fp32.v - Exact Lossless Signed int16 (Q8.8) -> IEEE-754 FP32 Converter
// Every 16-bit Q8.8 value fits losslessly inside FP32's 24-bit mantissa.
// ============================================================================
module q8_8_to_fp32 (
    input  wire signed [15:0] q_in,
    output reg         [31:0] f_out
);
    wire        sign  = q_in[15];
    wire [15:0] abs_q = sign ? (~q_in + 16'd1) : q_in;

    function [3:0] msb16;
        input [15:0] v;
        integer i;
        begin
            msb16 = 4'd0;
            for (i = 0; i < 16; i = i + 1) begin
                if (v[i]) msb16 = i[3:0];
            end
        end
    endfunction

    reg [3:0]  k;
    reg [7:0]  exp8;
    reg [23:0] shifted;

    always @(*) begin
        k       = 4'd0;
        exp8    = 8'd0;
        shifted = 24'd0;

        if (q_in == 16'sd0) begin
            f_out = 32'd0;
        end else begin
            k       = msb16(abs_q);
            exp8    = 8'd119 + {4'd0, k}; // 127 + k - 8
            shifted = {8'd0, abs_q} << (5'd23 - {1'b0, k});
            f_out   = {sign, exp8, shifted[22:0]};
        end
    end
endmodule
