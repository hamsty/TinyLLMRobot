// ============================================================================
// gemv_engine.v (v3) - Ultra-Fast 6-Precision GEMV/GEMM Engine (Opt A + B + C)
//
// Optimizations Combined:
//   A) On-chip M9K Scale Prefetch (4096 x 32-bit = 8192 FP16 scales in M9K) +
//      Continuous Whole-Tile Matrix Burst (up to 1024 rows/tile, 0 row bubbles
//      for INT4, INT8, Q4.12, Q8.8 -> fixes INT4 ping-pong completely!).
//   B) 32-bit/cycle Streaming from 100 MHz SDRAM (200 MB/s -> 2x wide MACs):
//      8 INT4 MACs/cyc, 4 INT8 MACs/cyc, 2 Q4.12/Q8.8/FP16 MACs/cyc, 1 FP32 MAC/cyc.
//   C) Batched Prefill (B = 1..4 parallel token lanes, GEMV -> GEMM!):
//      Broadcasts each 32-bit SDRAM weight word to up to 4 parallel token lanes
//      simultaneously -> up to 32 INT4 MACs/cyc, 16 INT8, 8 Q4/Q8, 4 FP32!
// ============================================================================
module gemv_engine (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               abort,

    // Control interface
    input  wire               start,
    input  wire        [2:0]  prec_mode,       // 0=Q4.12, 1=Q8.8, 2=INT8, 3=INT4, 4=FP16, 5=FP32
    input  wire        [1:0]  batch_m1,        // 0=1 tok (decode), 1..3 = 2..4 toks (batched prefill!)
    input  wire        [15:0] out_dim,         // 22, 96, 192, 1024, or 32,000
    input  wire        [10:0] in_dim,          // 192 or 1024 (multiple of 32)
    input  wire        [24:0] w_base_word,     // 16-bit word address in SDRAM
    input  wire        [24:0] s_base_word,     // 16-bit word address in SDRAM (INT8/INT4)
    input  wire               store_y,         // 1=write y_buf (normal/pruned), 0=argmax-only (full 32k)
    output reg                done,
    output reg         [14:0] argmax_idx,      // Best row index (lane 0)
    output reg  signed [15:0] argmax_val,

    // 4-Lane x 4-Bank x 32-Bit Parallel Activation Read Port (8 int16/lane/cyc!)
    output wire        [6:0]  x_bank_addr,     // col_idx >> 3 (0..127)
    input  wire        [31:0] x0_w0, input wire [31:0] x0_w1, input wire [31:0] x0_w2, input wire [31:0] x0_w3,
    input  wire        [31:0] x1_w0, input wire [31:0] x1_w1, input wire [31:0] x1_w2, input wire [31:0] x1_w3,
    input  wire        [31:0] x2_w0, input wire [31:0] x2_w1, input wire [31:0] x2_w2, input wire [31:0] x2_w3,
    input  wire        [31:0] x3_w0, input wire [31:0] x3_w1, input wire [31:0] x3_w2, input wire [31:0] x3_w3,

    // 4-Lane Parallel Output Activation Write Port (Q8.8 signed 16-bit)
    output reg                y_wr_en,
    output reg         [9:0]  y_wr_addr,
    output reg  signed [15:0] y_wr_d0,
    output reg  signed [15:0] y_wr_d1,
    output reg  signed [15:0] y_wr_d2,
    output reg  signed [15:0] y_wr_d3,

    // 32-Bit Streaming Burst SDRAM Master Read Interface (200 MB/s!)
    output reg                sdram_req_valid,
    output reg         [24:0] sdram_req_addr,
    output reg         [23:0] sdram_req_blen32,
    input  wire               sdram_req_ready,
    input  wire        [31:0] sdram_rsp_rdata32,
    input  wire               sdram_rsp_valid,
    input  wire               sdram_rsp_last,
    output wire               sdram_rsp_ready
);
    localparam [2:0] MODE_Q4_12 = 3'd0;
    localparam [2:0] MODE_Q8_8  = 3'd1;
    localparam [2:0] MODE_INT8  = 3'd2;
    localparam [2:0] MODE_INT4  = 3'd3;
    localparam [2:0] MODE_FP16  = 3'd4;
    localparam [2:0] MODE_FP32  = 3'd5;

    // ------------------------------------------------------------------------
    // Optimization A: On-Chip Scale Table Prefetch M9K (4096 x 32-bit = 8192 scales)
    // Holds entire scale table of any core layer (max 6144 scales for INT4)
    // or 1024-row tiles of full_head (32,000 rows -> only 32 scale bursts!).
    // ------------------------------------------------------------------------
    (* ramstyle = "M9K" *) reg [31:0] scale_ram [0:4095];
    reg        sram_we;
    reg [11:0] sram_waddr;
    reg [11:0] s_load_idx;
    reg [31:0] sram_wdata;
    wire [11:0] sram_raddr = scale_idx[12:1];
    reg [31:0] sram_rdata;

    always @(posedge clk) begin
        if (sram_we)
            scale_ram[sram_waddr] <= sram_wdata;
        sram_rdata <= scale_ram[sram_raddr];
    end

    // ------------------------------------------------------------------------
    // FSM States
    // ------------------------------------------------------------------------
    localparam [3:0] ST_IDLE       = 4'd0;
    localparam [3:0] ST_TILE_PREP  = 4'd1;
    localparam [3:0] ST_REQ_S      = 4'd2;
    localparam [3:0] ST_LOAD_S     = 4'd3;
    localparam [3:0] ST_REQ_W      = 4'd4;
    localparam [3:0] ST_STREAM     = 4'd5;
    localparam [3:0] ST_FP_FLUSH   = 4'd6;
    localparam [3:0] ST_FP_WAIT    = 4'd7;
    localparam [3:0] ST_FP_PAIR    = 4'd8;
    localparam [3:0] ST_FP_PAIR_W  = 4'd9;
    localparam [3:0] ST_TILE_DRAIN = 4'd10;
    localparam [3:0] ST_DONE       = 4'd11;

    reg [3:0]  state;
    reg [2:0]  lat_mode;
    reg [1:0]  lat_batch_m1;
    reg [15:0] lat_out_dim;
    reg [10:0] lat_in_dim;
    reg        lat_store_y;

    reg [24:0] w_ptr;
    reg [24:0] s_ptr;
    reg [15:0] tile_row_base;
    reg [10:0] tile_rows;       // 1..1024 rows in current tile
    reg [10:0] row_in_tile;     // 0..tile_rows-1
    reg [10:0] col_idx;         // 0..in_dim-1
    reg [12:0] scale_idx;       // 0..6143 scale index within tile
    reg        fp16_sub;        // For FP16 B>1: 0=low fp16, 1=high fp16
    reg [3:0]  drain_cnt;
    reg        tile_w_done;     // Latched when final 32-bit word of tile arrives

    // Unpack 4 lanes x 8 signed 16-bit activations from 32-bit bank ports
    wire signed [15:0] x0 [0:7];
    wire signed [15:0] x1 [0:7];
    wire signed [15:0] x2 [0:7];
    wire signed [15:0] x3 [0:7];

    assign x0[0] = x0_w0[15:0]; assign x0[1] = x0_w0[31:16];
    assign x0[2] = x0_w1[15:0]; assign x0[3] = x0_w1[31:16];
    assign x0[4] = x0_w2[15:0]; assign x0[5] = x0_w2[31:16];
    assign x0[6] = x0_w3[15:0]; assign x0[7] = x0_w3[31:16];

    assign x1[0] = x1_w0[15:0]; assign x1[1] = x1_w0[31:16];
    assign x1[2] = x1_w1[15:0]; assign x1[3] = x1_w1[31:16];
    assign x1[4] = x1_w2[15:0]; assign x1[5] = x1_w2[31:16];
    assign x1[6] = x1_w3[15:0]; assign x1[7] = x1_w3[31:16];

    assign x2[0] = x2_w0[15:0]; assign x2[1] = x2_w0[31:16];
    assign x2[2] = x2_w1[15:0]; assign x2[3] = x2_w1[31:16];
    assign x2[4] = x2_w2[15:0]; assign x2[5] = x2_w2[31:16];
    assign x2[6] = x2_w3[15:0]; assign x2[7] = x2_w3[31:16];

    assign x3[0] = x3_w0[15:0]; assign x3[1] = x3_w0[31:16];
    assign x3[2] = x3_w1[15:0]; assign x3[3] = x3_w1[31:16];
    assign x3[4] = x3_w2[15:0]; assign x3[5] = x3_w2[31:16];
    assign x3[6] = x3_w3[15:0]; assign x3[7] = x3_w3[31:16];

    // ------------------------------------------------------------------------
    // Step Size & SDRAM FIFO Ready Control
    // ------------------------------------------------------------------------
    wire is_fp16_batch = (lat_mode == MODE_FP16) && (lat_batch_m1 != 2'd0);
    wire stream_fire   = (state == ST_STREAM) && sdram_rsp_valid;
    wire pop_word32    = (state == ST_LOAD_S && sdram_rsp_valid) ||
                         (stream_fire && (!is_fp16_batch || fp16_sub));

    assign sdram_rsp_ready = pop_word32;

    reg [10:0] col_step;
    always @(*) begin
        case (lat_mode)
            MODE_INT4: col_step = 11'd8;
            MODE_INT8: col_step = 11'd4;
            MODE_FP32: col_step = 11'd1;
            MODE_FP16: col_step = is_fp16_batch ? 11'd1 : 11'd2;
            default:   col_step = 11'd2; // Q4.12, Q8.8
        endcase
    end

    wire [10:0] col_next_raw = col_idx + col_step;
    wire        hit_row_end  = (col_next_raw >= lat_in_dim);
    wire        hit_grp_end  = (lat_mode == MODE_INT4) && (col_next_raw[4:0] == 5'd0);

    // Zero-stall look-ahead 8-element bank address (col >> 3)
    wire [10:0] col_lookahead = stream_fire ? (hit_row_end ? 11'd0 : col_next_raw) :
                                (state == ST_STREAM) ? col_idx : 11'd0;
    assign x_bank_addr = col_lookahead[9:3];

    // ------------------------------------------------------------------------
    // Element Selectors per Lane (from the 8 elements in x_bank_addr)
    // ------------------------------------------------------------------------
    // Pair select for 2-elem/cyc (Q4.12, Q8.8, FP16 B=1): col_idx[2:1]
    reg signed [15:0] xp0_a, xp0_b, xp1_a, xp1_b, xp2_a, xp2_b, xp3_a, xp3_b;
    always @(*) begin
        case (col_idx[2:1])
            2'd0: begin
                xp0_a = x0[0]; xp0_b = x0[1]; xp1_a = x1[0]; xp1_b = x1[1];
                xp2_a = x2[0]; xp2_b = x2[1]; xp3_a = x3[0]; xp3_b = x3[1];
            end
            2'd1: begin
                xp0_a = x0[2]; xp0_b = x0[3]; xp1_a = x1[2]; xp1_b = x1[3];
                xp2_a = x2[2]; xp2_b = x2[3]; xp3_a = x3[2]; xp3_b = x3[3];
            end
            2'd2: begin
                xp0_a = x0[4]; xp0_b = x0[5]; xp1_a = x1[4]; xp1_b = x1[5];
                xp2_a = x2[4]; xp2_b = x2[5]; xp3_a = x3[4]; xp3_b = x3[5];
            end
            default: begin
                xp0_a = x0[6]; xp0_b = x0[7]; xp1_a = x1[6]; xp1_b = x1[7];
                xp2_a = x2[6]; xp2_b = x2[7]; xp3_a = x3[6]; xp3_b = x3[7];
            end
        endcase
    end

    // Single select for 1-elem/cyc (FP32, FP16 B>1): col_idx[0] selects a/b
    wire signed [15:0] xs0 = col_idx[0] ? xp0_b : xp0_a;
    wire signed [15:0] xs1 = col_idx[0] ? xp1_b : xp1_a;
    wire signed [15:0] xs2 = col_idx[0] ? xp2_b : xp2_a;
    wire signed [15:0] xs3 = col_idx[0] ? xp3_b : xp3_a;

    // Quad select for 4-elem/cyc (INT8): col_idx[2] selects [0..3] or [4..7]
    wire signed [15:0] xq0_0 = col_idx[2] ? x0[4] : x0[0];
    wire signed [15:0] xq0_1 = col_idx[2] ? x0[5] : x0[1];
    wire signed [15:0] xq0_2 = col_idx[2] ? x0[6] : x0[2];
    wire signed [15:0] xq0_3 = col_idx[2] ? x0[7] : x0[3];

    wire signed [15:0] xq1_0 = col_idx[2] ? x1[4] : x1[0];
    wire signed [15:0] xq1_1 = col_idx[2] ? x1[5] : x1[1];
    wire signed [15:0] xq1_2 = col_idx[2] ? x1[6] : x1[2];
    wire signed [15:0] xq1_3 = col_idx[2] ? x1[7] : x1[3];

    wire signed [15:0] xq2_0 = col_idx[2] ? x2[4] : x2[0];
    wire signed [15:0] xq2_1 = col_idx[2] ? x2[5] : x2[1];
    wire signed [15:0] xq2_2 = col_idx[2] ? x2[6] : x2[2];
    wire signed [15:0] xq2_3 = col_idx[2] ? x2[7] : x2[3];

    wire signed [15:0] xq3_0 = col_idx[2] ? x3[4] : x3[0];
    wire signed [15:0] xq3_1 = col_idx[2] ? x3[5] : x3[1];
    wire signed [15:0] xq3_2 = col_idx[2] ? x3[6] : x3[2];
    wire signed [15:0] xq3_3 = col_idx[2] ? x3[7] : x3[3];

    // ------------------------------------------------------------------------
    // Broadcasted 32-Bit Weights (2x16-bit, 4x8-bit, 8x4-bit)
    // ------------------------------------------------------------------------
    wire signed [15:0] w16_0 = $signed(sdram_rsp_rdata32[15:0]);
    wire signed [15:0] w16_1 = $signed(sdram_rsp_rdata32[31:16]);

    wire signed [7:0]  w8_0  = $signed(sdram_rsp_rdata32[7:0]);
    wire signed [7:0]  w8_1  = $signed(sdram_rsp_rdata32[15:8]);
    wire signed [7:0]  w8_2  = $signed(sdram_rsp_rdata32[23:16]);
    wire signed [7:0]  w8_3  = $signed(sdram_rsp_rdata32[31:24]);

    wire signed [4:0]  w4_0  = $signed({1'b0, sdram_rsp_rdata32[3:0]})   - 5'sd8;
    wire signed [4:0]  w4_1  = $signed({1'b0, sdram_rsp_rdata32[7:4]})   - 5'sd8;
    wire signed [4:0]  w4_2  = $signed({1'b0, sdram_rsp_rdata32[11:8]})  - 5'sd8;
    wire signed [4:0]  w4_3  = $signed({1'b0, sdram_rsp_rdata32[15:12]}) - 5'sd8;
    wire signed [4:0]  w4_4  = $signed({1'b0, sdram_rsp_rdata32[19:16]}) - 5'sd8;
    wire signed [4:0]  w4_5  = $signed({1'b0, sdram_rsp_rdata32[23:20]}) - 5'sd8;
    wire signed [4:0]  w4_6  = $signed({1'b0, sdram_rsp_rdata32[27:24]}) - 5'sd8;
    wire signed [4:0]  w4_7  = $signed({1'b0, sdram_rsp_rdata32[31:28]}) - 5'sd8;

    // ------------------------------------------------------------------------
    // Stage P1: Parallel Multipliers for 4 Token Lanes (2x Q4/Q8, 4x INT8, 8x INT4)
    // ------------------------------------------------------------------------
    // Fixed-point 2-way products (4 lanes x 2 = 8 16x16 DSPs)
    wire signed [32:0] pf0 = (xp0_a * w16_0) + (xp0_b * w16_1);
    wire signed [32:0] pf1 = (xp1_a * w16_0) + (xp1_b * w16_1);
    wire signed [32:0] pf2 = (xp2_a * w16_0) + (xp2_b * w16_1);
    wire signed [32:0] pf3 = (xp3_a * w16_0) + (xp3_b * w16_1);

    // INT8 4-way products (4 lanes x 4 = 16 16x8 DSPs)
    wire signed [25:0] pi8_0 = (xq0_0 * w8_0) + (xq0_1 * w8_1) + (xq0_2 * w8_2) + (xq0_3 * w8_3);
    wire signed [25:0] pi8_1 = (xq1_0 * w8_0) + (xq1_1 * w8_1) + (xq1_2 * w8_2) + (xq1_3 * w8_3);
    wire signed [25:0] pi8_2 = (xq2_0 * w8_0) + (xq2_1 * w8_1) + (xq2_2 * w8_2) + (xq2_3 * w8_3);
    wire signed [25:0] pi8_3 = (xq3_0 * w8_0) + (xq3_1 * w8_1) + (xq3_2 * w8_2) + (xq3_3 * w8_3);

    // INT4 8-way products split into two 4-way halves (keeps timing super fast!)
    wire signed [23:0] pi4_0a = (x0[0]*w4_0) + (x0[1]*w4_1) + (x0[2]*w4_2) + (x0[3]*w4_3);
    wire signed [23:0] pi4_0b = (x0[4]*w4_4) + (x0[5]*w4_5) + (x0[6]*w4_6) + (x0[7]*w4_7);
    wire signed [23:0] pi4_1a = (x1[0]*w4_0) + (x1[1]*w4_1) + (x1[2]*w4_2) + (x1[3]*w4_3);
    wire signed [23:0] pi4_1b = (x1[4]*w4_4) + (x1[5]*w4_5) + (x1[6]*w4_6) + (x1[7]*w4_7);
    wire signed [23:0] pi4_2a = (x2[0]*w4_0) + (x2[1]*w4_1) + (x2[2]*w4_2) + (x2[3]*w4_3);
    wire signed [23:0] pi4_2b = (x2[4]*w4_4) + (x2[5]*w4_5) + (x2[6]*w4_6) + (x2[7]*w4_7);
    wire signed [23:0] pi4_3a = (x3[0]*w4_0) + (x3[1]*w4_1) + (x3[2]*w4_2) + (x3[3]*w4_3);
    wire signed [23:0] pi4_3b = (x3[4]*w4_4) + (x3[5]*w4_5) + (x3[6]*w4_6) + (x3[7]*w4_7);

    // Stage P1 pipeline registers (separates multiply tree from accumulator!)
    reg               p1_fixed_v;
    reg               p1_int_v;
    reg               p1_row_end;
    reg               p1_grp_end;
    reg               p1_scale_hi;
    reg [15:0]        p1_row_abs;
    reg signed [32:0] p1_pf0, p1_pf1, p1_pf2, p1_pf3;
    reg signed [26:0] p1_pi0, p1_pi1, p1_pi2, p1_pi3;

    // Stage P2: Running Accumulators (0-bubble row reset on row_end!)
    reg signed [47:0] acc_f0, acc_f1, acc_f2, acc_f3;
    reg signed [39:0] acc_i0, acc_i1, acc_i2, acc_i3;

    wire signed [47:0] next_f0 = acc_f0 + {{15{p1_pf0[32]}}, p1_pf0};
    wire signed [47:0] next_f1 = acc_f1 + {{15{p1_pf1[32]}}, p1_pf1};
    wire signed [47:0] next_f2 = acc_f2 + {{15{p1_pf2[32]}}, p1_pf2};
    wire signed [47:0] next_f3 = acc_f3 + {{15{p1_pf3[32]}}, p1_pf3};

    wire signed [39:0] next_i0 = acc_i0 + {{13{p1_pi0[26]}}, p1_pi0};
    wire signed [39:0] next_i1 = acc_i1 + {{13{p1_pi1[26]}}, p1_pi1};
    wire signed [39:0] next_i2 = acc_i2 + {{13{p1_pi2[26]}}, p1_pi2};
    wire signed [39:0] next_i3 = acc_i3 + {{13{p1_pi3[26]}}, p1_pi3};

    // Fixed-point commit registers (Stage P3: round+sat in parallel with next row!)
    reg               f_com_v;
    reg [15:0]        f_com_row;
    reg signed [47:0] f_com0, f_com1, f_com2, f_com3;

    // ------------------------------------------------------------------------
    // 4 Parallel Pipelined FP16 Scale Multipliers (II = 1, 3-stage, zero stalls!)
    // ------------------------------------------------------------------------
    reg                sm_in_v;
    reg                sm_in_row_end;
    reg [15:0]         sm_in_row;
    reg [15:0]         sm_in_scale;
    reg signed [39:0]  sm_in0, sm_in1, sm_in2, sm_in3;

    wire               sm_out_v0, sm_out_v1, sm_out_v2, sm_out_v3;
    wire signed [31:0] sm_out0, sm_out1, sm_out2, sm_out3;

    fp16_scale_mul u_sm0 (.clk(clk), .rst_n(rst_n), .in_valid(sm_in_v), .acc_in(sm_in0), .fp16_scale(sm_in_scale), .out_valid(sm_out_v0), .scaled_out(sm_out0));
    fp16_scale_mul u_sm1 (.clk(clk), .rst_n(rst_n), .in_valid(sm_in_v), .acc_in(sm_in1), .fp16_scale(sm_in_scale), .out_valid(sm_out_v1), .scaled_out(sm_out1));
    fp16_scale_mul u_sm2 (.clk(clk), .rst_n(rst_n), .in_valid(sm_in_v), .acc_in(sm_in2), .fp16_scale(sm_in_scale), .out_valid(sm_out_v2), .scaled_out(sm_out2));
    fp16_scale_mul u_sm3 (.clk(clk), .rst_n(rst_n), .in_valid(sm_in_v), .acc_in(sm_in3), .fp16_scale(sm_in_scale), .out_valid(sm_out_v3), .scaled_out(sm_out3));

    // 3-stage metadata delay matching fp16_scale_mul latency
    reg        sm_re_d1, sm_re_d2, sm_re_d3;
    reg [15:0] sm_row_d1, sm_row_d2, sm_row_d3;

    // INT4 multi-group row accumulator (sums scaled group outputs)
    reg signed [39:0] i4_row0, i4_row1, i4_row2, i4_row3;
    wire signed [39:0] i4_sum0 = i4_row0 + {{8{sm_out0[31]}}, sm_out0};
    wire signed [39:0] i4_sum1 = i4_row1 + {{8{sm_out1[31]}}, sm_out1};
    wire signed [39:0] i4_sum2 = i4_row2 + {{8{sm_out2[31]}}, sm_out2};
    wire signed [39:0] i4_sum3 = i4_row3 + {{8{sm_out3[31]}}, sm_out3};

    // ------------------------------------------------------------------------
    // 4 Parallel IEEE-754 FP32 MACs (Shared between B=4 Prefill & 2x FP16 Decode!)
    //   - FP32 (B=1..4): u_fpmac[0..3] process lanes 0..3 @ 1 weight/cyc (200 MB/s!)
    //   - FP16 (B=1):    u_fpmac[0] processes even w0, u_fpmac[1] odd w1 (200 MB/s!)
    //   - FP16 (B=2..4): u_fpmac[0..3] process lanes 0..3 @ 1 weight/cyc (400 MB/s eff!)
    // ------------------------------------------------------------------------
    wire [31:0] fp_w0_from16, fp_w1_from16;
    fp16_to_fp32 u_f16_0 (.h_in(sdram_rsp_rdata32[15:0]),  .f_out(fp_w0_from16));
    fp16_to_fp32 u_f16_1 (.h_in(sdram_rsp_rdata32[31:16]), .f_out(fp_w1_from16));

    wire [31:0] xfp_a0, xfp_a1, xfp_a2, xfp_a3;
    wire signed [15:0] q_in_fp0 = (lat_mode == MODE_FP16 && !is_fp16_batch) ? xp0_a : xs0;
    wire signed [15:0] q_in_fp1 = (lat_mode == MODE_FP16 && !is_fp16_batch) ? xp0_b : xs1;

    q8_8_to_fp32 u_qfp0 (.q_in(q_in_fp0), .f_out(xfp_a0));
    q8_8_to_fp32 u_qfp1 (.q_in(q_in_fp1), .f_out(xfp_a1));
    q8_8_to_fp32 u_qfp2 (.q_in(xs2),      .f_out(xfp_a2));
    q8_8_to_fp32 u_qfp3 (.q_in(xs3),      .f_out(xfp_a3));

    wire [31:0] fp_b0 = (lat_mode == MODE_FP32) ? sdram_rsp_rdata32 :
                        (is_fp16_batch && fp16_sub) ? fp_w1_from16 : fp_w0_from16;
    wire [31:0] fp_b1 = (lat_mode == MODE_FP32) ? sdram_rsp_rdata32 :
                        (!is_fp16_batch)        ? fp_w1_from16 :
                        (fp16_sub)              ? fp_w1_from16 : fp_w0_from16;
    wire [31:0] fp_b2 = fp_b0;
    wire [31:0] fp_b3 = fp_b0;

    wire fp_stream_en = stream_fire && (lat_mode == MODE_FP16 || lat_mode == MODE_FP32);
    reg  fp_clear, fp_flush;
    wire fp_rv0, fp_rv1, fp_rv2, fp_rv3;
    wire [31:0] fp_res0, fp_res1, fp_res2, fp_res3;

    fp32_mac u_fpmac0 (.clk(clk), .rst_n(rst_n), .clear(fp_clear), .in_valid(fp_stream_en), .a_fp32(xfp_a0), .b_fp32(fp_b0), .flush(fp_flush), .result_valid(fp_rv0), .result_fp32(fp_res0));
    fp32_mac u_fpmac1 (.clk(clk), .rst_n(rst_n), .clear(fp_clear), .in_valid(fp_stream_en), .a_fp32(xfp_a1), .b_fp32(fp_b1), .flush(fp_flush), .result_valid(fp_rv1), .result_fp32(fp_res1));
    fp32_mac u_fpmac2 (.clk(clk), .rst_n(rst_n), .clear(fp_clear), .in_valid(fp_stream_en), .a_fp32(xfp_a2), .b_fp32(fp_b2), .flush(fp_flush), .result_valid(fp_rv2), .result_fp32(fp_res2));
    fp32_mac u_fpmac3 (.clk(clk), .rst_n(rst_n), .clear(fp_clear), .in_valid(fp_stream_en), .a_fp32(xfp_a3), .b_fp32(fp_b3), .flush(fp_flush), .result_valid(fp_rv3), .result_fp32(fp_res3));

    // Shared 4-stage adder for combining even+odd halves in FP16 B=1 decode mode
    reg         fp_pair_v;
    wire        fp_pair_out_v;
    wire [1:0]  fp_pair_out_tag;
    wire [31:0] fp_pair_sum;

    fp32_add_pipe u_fp_pair_add (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear     (fp_clear),
        .in_valid  (fp_pair_v),
        .in_tag    (2'd0),
        .a         (fp_res0),
        .b         (fp_res1),
        .out_valid (fp_pair_out_v),
        .out_tag   (fp_pair_out_tag),
        .sum_out   (fp_pair_sum)
    );

    wire [31:0] fp_final0 = (lat_mode == MODE_FP16 && !is_fp16_batch) ? fp_pair_sum : fp_res0;
    wire signed [15:0] fp_q0, fp_q1, fp_q2, fp_q3;
    fp32_to_q8_8 u_f2q0 (.f_in(fp_final0), .q_out(fp_q0));
    fp32_to_q8_8 u_f2q1 (.f_in(fp_res1),   .q_out(fp_q1));
    fp32_to_q8_8 u_f2q2 (.f_in(fp_res2),   .q_out(fp_q2));
    fp32_to_q8_8 u_f2q3 (.f_in(fp_res3),   .q_out(fp_q3));

    // ------------------------------------------------------------------------
    // Rounding & Saturation Helpers
    // ------------------------------------------------------------------------
    function signed [15:0] sat16;
        input signed [47:0] val;
        begin
            if (val > 48'sd32767)
                sat16 = 16'sd32767;
            else if (val < -48'sd32768)
                sat16 = 16'sh8000;
            else
                sat16 = val[15:0];
        end
    endfunction

    wire signed [47:0] fq4_0 = (f_com0 + 48'sd2048) >>> 12;
    wire signed [47:0] fq4_1 = (f_com1 + 48'sd2048) >>> 12;
    wire signed [47:0] fq4_2 = (f_com2 + 48'sd2048) >>> 12;
    wire signed [47:0] fq4_3 = (f_com3 + 48'sd2048) >>> 12;

    wire signed [47:0] fq8_0 = (f_com0 + 48'sd128) >>> 8;
    wire signed [47:0] fq8_1 = (f_com1 + 48'sd128) >>> 8;
    wire signed [47:0] fq8_2 = (f_com2 + 48'sd128) >>> 8;
    wire signed [47:0] fq8_3 = (f_com3 + 48'sd128) >>> 8;

    wire signed [15:0] f_sat0 = (lat_mode == MODE_Q8_8) ? sat16(fq8_0) : sat16(fq4_0);
    wire signed [15:0] f_sat1 = (lat_mode == MODE_Q8_8) ? sat16(fq8_1) : sat16(fq4_1);
    wire signed [15:0] f_sat2 = (lat_mode == MODE_Q8_8) ? sat16(fq8_2) : sat16(fq4_2);
    wire signed [15:0] f_sat3 = (lat_mode == MODE_Q8_8) ? sat16(fq8_3) : sat16(fq4_3);

    wire signed [15:0] i8_sat0 = sat16({{16{sm_out0[31]}}, sm_out0});
    wire signed [15:0] i8_sat1 = sat16({{16{sm_out1[31]}}, sm_out1});
    wire signed [15:0] i8_sat2 = sat16({{16{sm_out2[31]}}, sm_out2});
    wire signed [15:0] i8_sat3 = sat16({{16{sm_out3[31]}}, sm_out3});

    wire signed [15:0] i4_sat0 = sat16({{8{i4_sum0[39]}}, i4_sum0});
    wire signed [15:0] i4_sat1 = sat16({{8{i4_sum1[39]}}, i4_sum1});
    wire signed [15:0] i4_sat2 = sat16({{8{i4_sum2[39]}}, i4_sum2});
    wire signed [15:0] i4_sat3 = sat16({{8{i4_sum3[39]}}, i4_sum3});

    // Tile burst length calculations (in 32-bit words!)
    wire [15:0] rem_rows      = lat_out_dim - tile_row_base;
    wire [10:0] next_tile_r   = (rem_rows > 16'd1024) ? 11'd1024 : rem_rows[10:0];
    wire        is_in1024     = lat_in_dim[10]; // 1 for 1024, 0 for 192

    // Scale words32 per tile: INT8 = tile_rows/2, INT4 = tile_rows * (in_dim/64)
    // For in_dim=192: in_dim/64 = 3 -> (tile_rows<<1) + tile_rows
    // For in_dim=1024: in_dim/64 = 16 -> tile_rows<<4
    wire [13:0] tile_s_words32 = (lat_mode == MODE_INT8) ? {4'd0, tile_rows[10:1]} :
                                 is_in1024               ? {tile_rows[9:0], 4'd0}  :
                                                           ({2'd0, tile_rows, 1'b0} + {3'd0, tile_rows});

    // Weight words32 per row:
    //   in_dim=192 : INT4=24, INT8=48, Q4/Q8/FP16=96, FP32=192
    //   in_dim=1024: INT4=128, INT8=256, Q4/Q8/FP16=512, FP32=1024
    reg [10:0] w32_per_row;
    always @(*) begin
        case (lat_mode)
            MODE_INT4: w32_per_row = is_in1024 ? 11'd128  : 11'd24;
            MODE_INT8: w32_per_row = is_in1024 ? 11'd256  : 11'd48;
            MODE_FP32: w32_per_row = is_in1024 ? 11'd1024 : 11'd192;
            default:   w32_per_row = is_in1024 ? 11'd512  : 11'd96;
        endcase
    end
    // Exact product tile_rows * w32_per_row (max 1024 * 1024 = 1,048,576 -> 21 bits)
    wire [23:0] tile_w_words32 = {13'd0, tile_rows} * {13'd0, w32_per_row};

    reg [15:0] fp_row_abs;

    // ------------------------------------------------------------------------
    // Main Pipelined Streaming Engine + Zero-Bubble Writeback
    // ------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= ST_IDLE;
            done             <= 1'b0;
            argmax_idx       <= 15'd0;
            argmax_val       <= 16'sh8000;
            lat_mode         <= MODE_Q4_12;
            lat_batch_m1     <= 2'd0;
            lat_out_dim      <= 16'd0;
            lat_in_dim       <= 11'd0;
            lat_store_y      <= 1'b1;
            w_ptr            <= 25'd0;
            s_ptr            <= 25'd0;
            tile_row_base    <= 16'd0;
            tile_rows        <= 11'd0;
            row_in_tile      <= 11'd0;
            col_idx          <= 11'd0;
            scale_idx        <= 13'd0;
            fp16_sub         <= 1'b0;
            drain_cnt        <= 4'd0;
            tile_w_done      <= 1'b0;
            sram_we          <= 1'b0;
            sram_waddr       <= 12'd0;
            s_load_idx       <= 12'd0;
            sram_wdata       <= 32'd0;
            p1_fixed_v       <= 1'b0;
            p1_int_v         <= 1'b0;
            p1_row_end       <= 1'b0;
            p1_grp_end       <= 1'b0;
            p1_scale_hi      <= 1'b0;
            p1_row_abs       <= 16'd0;
            p1_pf0           <= 33'sd0; p1_pf1 <= 33'sd0; p1_pf2 <= 33'sd0; p1_pf3 <= 33'sd0;
            p1_pi0           <= 27'sd0; p1_pi1 <= 27'sd0; p1_pi2 <= 27'sd0; p1_pi3 <= 27'sd0;
            acc_f0           <= 48'sd0; acc_f1 <= 48'sd0; acc_f2 <= 48'sd0; acc_f3 <= 48'sd0;
            acc_i0           <= 40'sd0; acc_i1 <= 40'sd0; acc_i2 <= 40'sd0; acc_i3 <= 40'sd0;
            f_com_v          <= 1'b0;
            f_com_row        <= 16'd0;
            f_com0           <= 48'sd0; f_com1 <= 48'sd0; f_com2 <= 48'sd0; f_com3 <= 48'sd0;
            sm_in_v          <= 1'b0;
            sm_in_row_end    <= 1'b0;
            sm_in_row        <= 16'd0;
            sm_in_scale      <= 16'd0;
            sm_in0           <= 40'sd0; sm_in1 <= 40'sd0; sm_in2 <= 40'sd0; sm_in3 <= 40'sd0;
            sm_re_d1         <= 1'b0; sm_re_d2 <= 1'b0; sm_re_d3 <= 1'b0;
            sm_row_d1        <= 16'd0; sm_row_d2 <= 16'd0; sm_row_d3 <= 16'd0;
            i4_row0          <= 40'sd0; i4_row1 <= 40'sd0; i4_row2 <= 40'sd0; i4_row3 <= 40'sd0;
            fp_clear         <= 1'b0;
            fp_flush         <= 1'b0;
            fp_pair_v        <= 1'b0;
            fp_row_abs       <= 16'd0;
            y_wr_en          <= 1'b0;
            y_wr_addr        <= 10'd0;
            y_wr_d0          <= 16'sd0; y_wr_d1 <= 16'sd0; y_wr_d2 <= 16'sd0; y_wr_d3 <= 16'sd0;
            sdram_req_valid  <= 1'b0;
            sdram_req_addr   <= 25'd0;
            sdram_req_blen32 <= 24'd1;
        end else if (abort) begin
            state           <= ST_IDLE;
            done            <= 1'b0;
            sram_we         <= 1'b0;
            p1_fixed_v      <= 1'b0;
            p1_int_v        <= 1'b0;
            f_com_v         <= 1'b0;
            sm_in_v         <= 1'b0;
            fp_clear        <= 1'b1;
            fp_flush        <= 1'b0;
            fp_pair_v       <= 1'b0;
            y_wr_en         <= 1'b0;
            sdram_req_valid <= 1'b0;
        end else begin
            done            <= 1'b0;
            sram_we         <= 1'b0;
            p1_fixed_v      <= 1'b0;
            p1_int_v        <= 1'b0;
            f_com_v         <= 1'b0;
            sm_in_v         <= 1'b0;
            fp_clear        <= 1'b0;
            fp_flush        <= 1'b0;
            fp_pair_v       <= 1'b0;
            y_wr_en         <= 1'b0;
            sdram_req_valid <= 1'b0;

            // Shift metadata alongside 3-stage fp16_scale_mul
            sm_re_d1  <= sm_in_row_end;
            sm_re_d2  <= sm_re_d1;
            sm_re_d3  <= sm_re_d2;
            sm_row_d1 <= sm_in_row;
            sm_row_d2 <= sm_row_d1;
            sm_row_d3 <= sm_row_d2;

            // ----------------------------------------------------------------
            // Stage P2: Zero-Bubble Fixed-Point & Integer Accumulation
            // ----------------------------------------------------------------
            if (p1_fixed_v) begin
                if (p1_row_end) begin
                    f_com_v   <= 1'b1;
                    f_com_row <= p1_row_abs;
                    f_com0    <= next_f0;
                    f_com1    <= next_f1;
                    f_com2    <= next_f2;
                    f_com3    <= next_f3;
                    acc_f0    <= 48'sd0;
                    acc_f1    <= 48'sd0;
                    acc_f2    <= 48'sd0;
                    acc_f3    <= 48'sd0;
                end else begin
                    acc_f0 <= next_f0;
                    acc_f1 <= next_f1;
                    acc_f2 <= next_f2;
                    acc_f3 <= next_f3;
                end
            end

            if (p1_int_v) begin
                if ((lat_mode == MODE_INT8 && p1_row_end) || (lat_mode == MODE_INT4 && p1_grp_end)) begin
                    sm_in_v       <= 1'b1;
                    sm_in_row_end <= p1_row_end;
                    sm_in_row     <= p1_row_abs;
                    sm_in_scale   <= p1_scale_hi ? sram_rdata[31:16] : sram_rdata[15:0];
                    sm_in0        <= next_i0;
                    sm_in1        <= next_i1;
                    sm_in2        <= next_i2;
                    sm_in3        <= next_i3;
                    acc_i0        <= 40'sd0;
                    acc_i1        <= 40'sd0;
                    acc_i2        <= 40'sd0;
                    acc_i3        <= 40'sd0;
                end else begin
                    acc_i0 <= next_i0;
                    acc_i1 <= next_i1;
                    acc_i2 <= next_i2;
                    acc_i3 <= next_i3;
                end
            end

            // ----------------------------------------------------------------
            // Stage P3: Zero-Bubble Output Commit + Streaming Argmax (Fixed & INT)
            // ----------------------------------------------------------------
            if (f_com_v) begin
                if (lat_store_y) begin
                    y_wr_en   <= 1'b1;
                    y_wr_addr <= f_com_row[9:0];
                    y_wr_d0   <= f_sat0;
                    y_wr_d1   <= f_sat1;
                    y_wr_d2   <= f_sat2;
                    y_wr_d3   <= f_sat3;
                end
                if (f_com_row == 16'd0 || f_sat0 > argmax_val) begin
                    argmax_val <= f_sat0;
                    argmax_idx <= f_com_row[14:0];
                end
            end

            if (sm_out_v0) begin
                if (lat_mode == MODE_INT8) begin
                    if (lat_store_y) begin
                        y_wr_en   <= 1'b1;
                        y_wr_addr <= sm_row_d3[9:0];
                        y_wr_d0   <= i8_sat0;
                        y_wr_d1   <= i8_sat1;
                        y_wr_d2   <= i8_sat2;
                        y_wr_d3   <= i8_sat3;
                    end
                    if (sm_row_d3 == 16'd0 || i8_sat0 > argmax_val) begin
                        argmax_val <= i8_sat0;
                        argmax_idx <= sm_row_d3[14:0];
                    end
                end else begin
                    // MODE_INT4: sum group outputs across groups of the row
                    if (sm_re_d3) begin
                        if (lat_store_y) begin
                            y_wr_en   <= 1'b1;
                            y_wr_addr <= sm_row_d3[9:0];
                            y_wr_d0   <= i4_sat0;
                            y_wr_d1   <= i4_sat1;
                            y_wr_d2   <= i4_sat2;
                            y_wr_d3   <= i4_sat3;
                        end
                        if (sm_row_d3 == 16'd0 || i4_sat0 > argmax_val) begin
                            argmax_val <= i4_sat0;
                            argmax_idx <= sm_row_d3[14:0];
                        end
                        i4_row0 <= 40'sd0;
                        i4_row1 <= 40'sd0;
                        i4_row2 <= 40'sd0;
                        i4_row3 <= 40'sd0;
                    end else begin
                        i4_row0 <= i4_sum0;
                        i4_row1 <= i4_sum1;
                        i4_row2 <= i4_sum2;
                        i4_row3 <= i4_sum3;
                    end
                end
            end

            // ----------------------------------------------------------------
            // Main Control FSM (Tile-by-Tile Whole-Matrix Streaming)
            // ----------------------------------------------------------------
            case (state)
                ST_IDLE: begin
                    if (start) begin
                        lat_mode      <= prec_mode;
                        lat_batch_m1  <= batch_m1;
                        lat_out_dim   <= out_dim;
                        lat_in_dim    <= in_dim;
                        lat_store_y   <= store_y;
                        w_ptr         <= w_base_word;
                        s_ptr         <= s_base_word;
                        tile_row_base <= 16'd0;
                        argmax_idx    <= 15'd0;
                        argmax_val    <= 16'sh8000;
                        acc_f0        <= 48'sd0; acc_f1 <= 48'sd0; acc_f2 <= 48'sd0; acc_f3 <= 48'sd0;
                        acc_i0        <= 40'sd0; acc_i1 <= 40'sd0; acc_i2 <= 40'sd0; acc_i3 <= 40'sd0;
                        i4_row0       <= 40'sd0; i4_row1 <= 40'sd0; i4_row2 <= 40'sd0; i4_row3 <= 40'sd0;
                        fp_clear      <= 1'b1;
                        state         <= ST_TILE_PREP;
                    end
                end

                ST_TILE_PREP: begin
                    tile_rows   <= next_tile_r;
                    row_in_tile <= 11'd0;
                    col_idx     <= 11'd0;
                    scale_idx   <= 13'd0;
                    fp16_sub    <= 1'b0;
                    tile_w_done <= 1'b0;
                    s_load_idx  <= 12'd0;
                    if (lat_mode == MODE_INT8 || lat_mode == MODE_INT4)
                        state <= ST_REQ_S;
                    else
                        state <= ST_REQ_W;
                end

                // Prefetch ENTIRE scale table of this tile into on-chip M9K (Optimization A!)
                ST_REQ_S: begin
                    if (sdram_req_ready) begin
                        sdram_req_valid  <= 1'b1;
                        sdram_req_addr   <= s_ptr;
                        sdram_req_blen32 <= {10'd0, tile_s_words32};
                        s_ptr            <= s_ptr + {10'd0, tile_s_words32, 1'b0};
                        s_load_idx       <= 12'd0;
                        state            <= ST_LOAD_S;
                    end
                end

                ST_LOAD_S: begin
                    if (sdram_rsp_valid) begin
                        sram_we    <= 1'b1;
                        sram_waddr <= s_load_idx;
                        sram_wdata <= sdram_rsp_rdata32;
                        s_load_idx <= s_load_idx + 12'd1;
                        if (sdram_rsp_last) begin
                            state <= ST_REQ_W;
                        end
                    end
                end

                // Request ENTIRE weight matrix of this tile in ONE continuous 32-bit burst!
                ST_REQ_W: begin
                    if (sdram_req_ready) begin
                        sdram_req_valid  <= 1'b1;
                        sdram_req_addr   <= w_ptr;
                        sdram_req_blen32 <= tile_w_words32;
                        w_ptr            <= w_ptr + {tile_w_words32, 1'b0};
                        col_idx          <= 11'd0;
                        row_in_tile      <= 11'd0;
                        scale_idx        <= 13'd0;
                        fp16_sub         <= 1'b0;
                        tile_w_done      <= 1'b0;
                        state            <= ST_STREAM;
                    end
                end

                // Zero-Bubble Continuous Streaming across rows & groups!
                ST_STREAM: begin
                    if (sdram_rsp_valid) begin
                        case (lat_mode)
                            MODE_Q4_12,
                            MODE_Q8_8: begin
                                p1_fixed_v <= 1'b1;
                                p1_row_end <= hit_row_end;
                                p1_row_abs <= tile_row_base + {5'd0, row_in_tile};
                                p1_pf0     <= pf0;
                                p1_pf1     <= pf1;
                                p1_pf2     <= pf2;
                                p1_pf3     <= pf3;
                            end

                            MODE_INT8: begin
                                p1_int_v    <= 1'b1;
                                p1_row_end  <= hit_row_end;
                                p1_grp_end  <= 1'b0;
                                p1_scale_hi <= scale_idx[0];
                                p1_row_abs  <= tile_row_base + {5'd0, row_in_tile};
                                p1_pi0      <= {pi8_0[25], pi8_0};
                                p1_pi1      <= {pi8_1[25], pi8_1};
                                p1_pi2      <= {pi8_2[25], pi8_2};
                                p1_pi3      <= {pi8_3[25], pi8_3};
                                if (hit_row_end) begin
                                    scale_idx  <= scale_idx + 13'd1;
                                end
                            end

                            MODE_INT4: begin
                                p1_int_v    <= 1'b1;
                                p1_row_end  <= hit_row_end;
                                p1_grp_end  <= hit_grp_end;
                                p1_scale_hi <= scale_idx[0];
                                p1_row_abs  <= tile_row_base + {5'd0, row_in_tile};
                                p1_pi0      <= {{3{pi4_0a[23]}}, pi4_0a} + {{3{pi4_0b[23]}}, pi4_0b};
                                p1_pi1      <= {{3{pi4_1a[23]}}, pi4_1a} + {{3{pi4_1b[23]}}, pi4_1b};
                                p1_pi2      <= {{3{pi4_2a[23]}}, pi4_2a} + {{3{pi4_2b[23]}}, pi4_2b};
                                p1_pi3      <= {{3{pi4_3a[23]}}, pi4_3a} + {{3{pi4_3b[23]}}, pi4_3b};
                                if (hit_grp_end) begin
                                    scale_idx  <= scale_idx + 13'd1;
                                end
                            end

                            default: begin
                                // MODE_FP16 & MODE_FP32 feed u_fpmac[0..3] via fp_stream_en
                                if (is_fp16_batch)
                                    fp16_sub <= ~fp16_sub;
                            end
                        endcase

                        // Advance col / row counters
                        if (hit_row_end) begin
                            col_idx     <= 11'd0;
                            row_in_tile <= row_in_tile + 11'd1;
                            fp_row_abs  <= tile_row_base + {5'd0, row_in_tile};
                        end else begin
                            col_idx <= col_next_raw;
                        end

                        // Handle row end for FP16/FP32 (flush u_fpmac[0..3]) or tile completion
                        if (lat_mode == MODE_FP16 || lat_mode == MODE_FP32) begin
                            if (hit_row_end) begin
                                if (pop_word32 && sdram_rsp_last)
                                    tile_w_done <= 1'b1;
                                state <= ST_FP_FLUSH;
                            end
                        end else if (pop_word32 && sdram_rsp_last) begin
                            drain_cnt <= 4'd6; // Drain P1 -> P2 -> sm(3) -> writeback
                            state     <= ST_TILE_DRAIN;
                        end
                    end
                end

                // FP16 / FP32 row flush (backpressures SDRAM FIFO cleanly via sdram_rsp_ready=0!)
                ST_FP_FLUSH: begin
                    fp_flush <= 1'b1;
                    state    <= ST_FP_WAIT;
                end

                ST_FP_WAIT: begin
                    if (fp_rv0) begin
                        if (lat_mode == MODE_FP16 && !is_fp16_batch) begin
                            // Combine even (fp_res0) + odd (fp_res1) accumulators
                            fp_pair_v <= 1'b1;
                            state     <= ST_FP_PAIR_W;
                        end else begin
                            if (lat_store_y) begin
                                y_wr_en   <= 1'b1;
                                y_wr_addr <= fp_row_abs[9:0];
                                y_wr_d0   <= fp_q0;
                                y_wr_d1   <= fp_q1;
                                y_wr_d2   <= fp_q2;
                                y_wr_d3   <= fp_q3;
                            end
                            if (fp_row_abs == 16'd0 || fp_q0 > argmax_val) begin
                                argmax_val <= fp_q0;
                                argmax_idx <= fp_row_abs[14:0];
                            end
                            fp_clear <= 1'b1;
                            if (tile_w_done) begin
                                drain_cnt <= 4'd1;
                                state     <= ST_TILE_DRAIN;
                            end else begin
                                state <= ST_STREAM;
                            end
                        end
                    end
                end

                ST_FP_PAIR_W: begin
                    if (fp_pair_out_v) begin
                        if (lat_store_y) begin
                            y_wr_en   <= 1'b1;
                            y_wr_addr <= fp_row_abs[9:0];
                            y_wr_d0   <= fp_q0;
                            y_wr_d1   <= 16'sd0;
                            y_wr_d2   <= 16'sd0;
                            y_wr_d3   <= 16'sd0;
                        end
                        if (fp_row_abs == 16'd0 || fp_q0 > argmax_val) begin
                            argmax_val <= fp_q0;
                            argmax_idx <= fp_row_abs[14:0];
                        end
                        fp_clear <= 1'b1;
                        if (tile_w_done) begin
                            drain_cnt <= 4'd1;
                            state     <= ST_TILE_DRAIN;
                        end else begin
                            state <= ST_STREAM;
                        end
                    end
                end

                ST_TILE_DRAIN: begin
                    if (drain_cnt == 4'd0) begin
                        if (tile_row_base + {5'd0, tile_rows} >= lat_out_dim) begin
                            state <= ST_DONE;
                        end else begin
                            tile_row_base <= tile_row_base + {5'd0, tile_rows};
                            state         <= ST_TILE_PREP;
                        end
                    end else begin
                        drain_cnt <= drain_cnt - 4'd1;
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
