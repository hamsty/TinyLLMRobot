// ============================================================================
// seven_seg_cmd.v (v3) - DE10-Lite 6x 7-Segment Display (Action + Precision + PANIC)
// Active-low segments: {dp, g, f, e, d, c, b, a}
//
// Normal Mode:
//   HEX5..HEX2 : Robot Action (rdy, Fwd, bwd, LEFt, rGht, run, StoP)
//   HEX1..HEX0 : Precision    (q4, q8, I8, I4, F1, F3)
//
// Hardware Panic Mode (KEY[1] pressed):
//   Blinks "PAnIC " across HEX5..HEX0 until KEY[0] reset!
// ============================================================================
module seven_seg_cmd (
    input  wire [2:0] action_code, // 0=IDLE, 1=FWD, 2=BWD, 3=LEFT, 4=RIGHT, 5=RUN, 6=STOP
    input  wire [2:0] prec_mode,   // 0=q4, 1=q8, 2=I8, 3=I4, 4=F1, 5=F3
    input  wire       panic,       // 1 = hardware panic latched (KEY[1])
    input  wire       blink_phase, // Slow blink (~1.5 Hz) during panic
    output reg  [7:0] hex5,
    output reg  [7:0] hex4,
    output reg  [7:0] hex3,
    output reg  [7:0] hex2,
    output reg  [7:0] hex1,
    output reg  [7:0] hex0
);
    localparam [7:0] C_BLANK = 8'b1111_1111;
    localparam [7:0] C_0     = 8'b1100_0000;
    localparam [7:0] C_1     = 8'b1111_1001;
    localparam [7:0] C_3     = 8'b1011_0000;
    localparam [7:0] C_4     = 8'b1001_1001;
    localparam [7:0] C_8     = 8'b1000_0000;
    localparam [7:0] C_A     = 8'b1000_1000;
    localparam [7:0] C_b     = 8'b1000_0011;
    localparam [7:0] C_C     = 8'b1100_0110;
    localparam [7:0] C_d     = 8'b1010_0001;
    localparam [7:0] C_E     = 8'b1000_0110;
    localparam [7:0] C_F     = 8'b1000_1110;
    localparam [7:0] C_G     = 8'b1100_0010;
    localparam [7:0] C_h     = 8'b1000_1011;
    localparam [7:0] C_I     = 8'b1111_1001;
    localparam [7:0] C_L     = 8'b1100_0111;
    localparam [7:0] C_n     = 8'b1010_1011;
    localparam [7:0] C_o     = 8'b1010_0011;
    localparam [7:0] C_P     = 8'b1000_1100;
    localparam [7:0] C_q     = 8'b1001_1000;
    localparam [7:0] C_r     = 8'b1010_1111;
    localparam [7:0] C_S     = 8'b1001_0010;
    localparam [7:0] C_t     = 8'b1000_0111;
    localparam [7:0] C_u     = 8'b1110_0011;
    localparam [7:0] C_w     = 8'b1100_0001;
    localparam [7:0] C_y     = 8'b1001_0001;

    always @(*) begin
        if (panic) begin
            if (blink_phase) begin
                hex5 = C_P; hex4 = C_A; hex3 = C_n; hex2 = C_I; hex1 = C_C; hex0 = C_BLANK;
            end else begin
                hex5 = C_BLANK; hex4 = C_BLANK; hex3 = C_BLANK; hex2 = C_BLANK; hex1 = C_BLANK; hex0 = C_BLANK;
            end
        end else begin
            case (action_code)
                3'd1: begin hex5 = C_F; hex4 = C_w; hex3 = C_d; hex2 = C_BLANK; end // Fwd
                3'd2: begin hex5 = C_b; hex4 = C_w; hex3 = C_d; hex2 = C_BLANK; end // bwd
                3'd3: begin hex5 = C_L; hex4 = C_E; hex3 = C_F; hex2 = C_t;     end // LEFt
                3'd4: begin hex5 = C_r; hex4 = C_G; hex3 = C_h; hex2 = C_t;     end // rGht
                3'd5: begin hex5 = C_r; hex4 = C_u; hex3 = C_n; hex2 = C_BLANK; end // run
                3'd6: begin hex5 = C_S; hex4 = C_t; hex3 = C_o; hex2 = C_P;     end // StoP
                default: begin hex5 = C_r; hex4 = C_d; hex3 = C_y; hex2 = C_BLANK; end // rdy
            endcase

            case (prec_mode)
                3'd0:    begin hex1 = C_q; hex0 = C_4; end // q4 (Q4.12)
                3'd1:    begin hex1 = C_q; hex0 = C_8; end // q8 (Q8.8)
                3'd2:    begin hex1 = C_I; hex0 = C_8; end // I8 (INT8)
                3'd3:    begin hex1 = C_I; hex0 = C_4; end // I4 (INT4)
                3'd4:    begin hex1 = C_F; hex0 = C_1; end // F1 (FP16)
                default: begin hex1 = C_F; hex0 = C_3; end // F3 (FP32)
            endcase
        end
    end
endmodule
