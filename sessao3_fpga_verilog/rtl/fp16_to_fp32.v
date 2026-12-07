// ============================================================================
// fp16_to_fp32.v - Combinational IEEE-754 Binary16 -> Binary32 Converter
// Pure Verilog-2001, handles normal, subnormal, and zero values cleanly.
// ============================================================================
module fp16_to_fp32 (
    input  wire [15:0] h_in,
    output reg  [31:0] f_out
);
    wire       sign   = h_in[15];
    wire [4:0] exp5   = h_in[14:10];
    wire [9:0] frac10 = h_in[9:0];

    function [3:0] msb10;
        input [9:0] v;
        integer i;
        begin
            msb10 = 4'd0;
            for (i = 0; i < 10; i = i + 1) begin
                if (v[i]) msb10 = i[3:0];
            end
        end
    endfunction

    reg [3:0]  k;
    reg [3:0]  sh;
    reg [9:0]  norm_frac;
    reg [7:0]  exp8;

    always @(*) begin
        k         = 4'd0;
        sh        = 4'd0;
        norm_frac = 10'd0;
        exp8      = 8'd0;

        if (exp5 == 5'd0 && frac10 == 10'd0) begin
            f_out = {sign, 31'd0};
        end else if (exp5 == 5'd0) begin
            // Subnormal FP16 -> normalized FP32
            k         = msb10(frac10);
            sh        = 4'd10 - k;
            norm_frac = frac10 << sh;
            exp8      = 8'd103 + {4'd0, k}; // 127 - 14 - (10 - k)
            f_out     = {sign, exp8, norm_frac, 13'd0};
        end else if (exp5 == 5'd31) begin
            // Clamp Inf/NaN safely to 0
            f_out = 32'd0;
        end else begin
            exp8  = {3'd0, exp5} + 8'd112; // 127 - 15
            f_out = {sign, exp8, frac10, 13'd0};
        end
    end
endmodule
