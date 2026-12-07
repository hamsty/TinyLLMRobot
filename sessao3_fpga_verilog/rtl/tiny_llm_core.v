// ============================================================================
// tiny_llm_core.v (v3) - Ultra-Fast 6-Precision Batched Tiny-LLM Core (A+B+C)
// Target: Terasic DE10-Lite (Intel MAX 10 10M50DAF484C7G) + 100 MHz 64 MB SDRAM
//
// v3 Upgrades:
//   - Optimization A: On-chip M9K scale prefetch + continuous matrix bursts
//   - Optimization B: 100 MHz SDRAM -> 32-bit/cyc (200 MB/s) -> 2x wide MACs
//   - Optimization C: Batched Prefill (B = 1..4 parallel token lanes, GEMM!)
//   - Shared act192 (4x4x32b M9K) & qo_b0..3 to stay cleanly within 182 M9Ks
//   - Single-port read muxing on x/qo/k buffers (zero Quartus RAM duplication!)
//   - Synchronous hardware Panic Abort input (returns cleanly to S_IDLE)
// ============================================================================
module tiny_llm_core #(
    parameter RSQRT_LUT_FILE    = "luts/rsqrt_lut.mem",
    parameter ROPE_COS_LUT_FILE = "luts/rope_cos_lut.mem",
    parameter ROPE_SIN_LUT_FILE = "luts/rope_sin_lut.mem",
    parameter EXP_LUT_FILE      = "luts/exp_lut.mem",
    parameter SILU_LUT_FILE     = "luts/silu_lut.mem",
    parameter PREFIX_ROM_FILE   = "luts/prefix_rom.mem"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               abort,           // Hardware Panic Button abort

    // Control interface
    input  wire               start,
    input  wire        [2:0]  prec_mode,       // 0=Q4.12, 1=Q8.8, 2=INT8, 3=INT4, 4=FP16, 5=FP32
    input  wire               head_full,       // 0=pruned (22), 1=full (32,000 @ 0xD00000)
    input  wire               skip_lm_head,    // 1=skip final_norm+lm_head
    input  wire        [1:0]  batch_m1,        // 0..3 -> 1..4 tokens processed in parallel!
    input  wire        [6:0]  pos,             // Start position (lane b uses pos + b)
    input  wire        [1:0]  embed_src0,      // 0=host x_buf, 1=SDRAM embed, 2=prefix_rom
    input  wire        [1:0]  embed_src1,
    input  wire        [1:0]  embed_src2,
    input  wire        [1:0]  embed_src3,
    input  wire        [14:0] token_id0,       // vocab_id (src=1) or prefix slot 0..5 (src=2)
    input  wire        [14:0] token_id1,
    input  wire        [14:0] token_id2,
    input  wire        [14:0] token_id3,
    output reg                done,
    output reg         [14:0] pred_id,         // Prediction from last token of batch
    output reg         [31:0] cycle_count,

    // Host write port into x_b0..3 (used when embed_src[lane]==0)
    input  wire               host_x_wr_en,
    input  wire        [1:0]  host_x_wr_lane,
    input  wire        [7:0]  host_x_wr_addr,
    input  wire signed [15:0] host_x_wr_data,

    // Host read port for pruned logits_buf[0..21]
    input  wire        [4:0]  host_logit_rd_addr,
    output reg  signed [15:0] host_logit_rd_data,

    // 32-Bit Streaming Burst SDRAM Master Read Interface (200 MB/s!)
    output reg                sdram_req_valid,
    output reg         [24:0] sdram_req_addr,
    output reg         [23:0] sdram_req_blen32,
    input  wire               sdram_req_ready,
    input  wire        [31:0] sdram_rsp_rdata32,
    input  wire               sdram_rsp_valid,
    input  wire               sdram_rsp_last,
    output reg                sdram_rsp_ready
);
    // ------------------------------------------------------------------------
    // SDRAM Base Word Addresses (exact match to memory_map.json)
    // ------------------------------------------------------------------------
    localparam [24:0] BASE_Q4        = 25'h000000;
    localparam [24:0] BASE_Q8        = 25'h100000;
    localparam [24:0] BASE_INT8      = 25'h200000;
    localparam [24:0] BASE_INT4      = 25'h280000;
    localparam [24:0] BASE_FP16      = 25'h300000;
    localparam [24:0] BASE_FP32      = 25'h400000;
    localparam [24:0] BASE_EMBED     = 25'h600000;
    localparam [24:0] BASE_FULL_HEAD = 25'hD00000;

    localparam [24:0] OFF16_NORM1 = 25'd0;
    localparam [24:0] OFF16_Q     = 25'd192;
    localparam [24:0] OFF16_K     = 25'd37056;
    localparam [24:0] OFF16_V     = 25'd55488;
    localparam [24:0] OFF16_O     = 25'd73920;
    localparam [24:0] OFF16_NORM2 = 25'd110784;
    localparam [24:0] OFF16_GATE  = 25'd110976;
    localparam [24:0] OFF16_UP    = 25'd307584;
    localparam [24:0] OFF16_DOWN  = 25'd504192;
    localparam [24:0] OFF16_FNORM = 25'd700800;
    localparam [24:0] OFF16_HEAD  = 25'd700992;

    localparam [24:0] I8_NORM1 = 25'd0;
    localparam [24:0] I8_Q     = 25'd192;    localparam [24:0] I8_QS    = 25'd18624;
    localparam [24:0] I8_K     = 25'd18816;  localparam [24:0] I8_KS    = 25'd28032;
    localparam [24:0] I8_V     = 25'd28128;  localparam [24:0] I8_VS    = 25'd37344;
    localparam [24:0] I8_O     = 25'd37440;  localparam [24:0] I8_OS    = 25'd55872;
    localparam [24:0] I8_NORM2 = 25'd56064;
    localparam [24:0] I8_GATE  = 25'd56256;  localparam [24:0] I8_GATES = 25'd154560;
    localparam [24:0] I8_UP    = 25'd155584; localparam [24:0] I8_UPS   = 25'd253888;
    localparam [24:0] I8_DOWN  = 25'd254912; localparam [24:0] I8_DOWNS = 25'd353216;
    localparam [24:0] I8_FNORM = 25'd353408;
    localparam [24:0] I8_HEAD  = 25'd353600; localparam [24:0] I8_HEADS = 25'd355712;

    localparam [24:0] I4_NORM1 = 25'd0;
    localparam [24:0] I4_Q     = 25'd192;    localparam [24:0] I4_QS    = 25'd9408;
    localparam [24:0] I4_K     = 25'd10560;  localparam [24:0] I4_KS    = 25'd15168;
    localparam [24:0] I4_V     = 25'd15744;  localparam [24:0] I4_VS    = 25'd20352;
    localparam [24:0] I4_O     = 25'd20928;  localparam [24:0] I4_OS    = 25'd30144;
    localparam [24:0] I4_NORM2 = 25'd31296;
    localparam [24:0] I4_GATE  = 25'd31488;  localparam [24:0] I4_GATES = 25'd80640;
    localparam [24:0] I4_UP    = 25'd86784;  localparam [24:0] I4_UPS   = 25'd135936;
    localparam [24:0] I4_DOWN  = 25'd142080; localparam [24:0] I4_DOWNS = 25'd191232;
    localparam [24:0] I4_FNORM = 25'd197376;
    localparam [24:0] I4_HEAD  = 25'd197568; localparam [24:0] I4_HEADS = 25'd198624;

    localparam [24:0] F32_NORM1 = 25'd0;
    localparam [24:0] F32_Q     = 25'd192;
    localparam [24:0] F32_K     = 25'd73920;
    localparam [24:0] F32_V     = 25'd110784;
    localparam [24:0] F32_O     = 25'd147648;
    localparam [24:0] F32_NORM2 = 25'd221376;
    localparam [24:0] F32_GATE  = 25'd221568;
    localparam [24:0] F32_UP    = 25'd614784;
    localparam [24:0] F32_DOWN  = 25'd1008000;
    localparam [24:0] F32_FNORM = 25'd1401216;
    localparam [24:0] F32_HEAD  = 25'd1401408;

    localparam [24:0] FULL_I8_SCALE_OFF = 25'd3072000;
    localparam [24:0] FULL_I4_SCALE_OFF = 25'd1536000;

    // ------------------------------------------------------------------------
    // On-Chip Prefix/Suffix Prompt ROM (6 tokens x 192 Q8.8 = 4 KB M9K)
    // ------------------------------------------------------------------------
    (* ramstyle = "M9K" *) reg signed [15:0] prefix_rom [0:2047];
    initial begin
        $readmemh(PREFIX_ROM_FILE, prefix_rom);
    end
    reg [10:0]        prefix_rom_addr;
    reg signed [15:0] prefix_rom_q;
    always @(posedge clk) begin
        prefix_rom_q <= prefix_rom[prefix_rom_addr];
    end

    // ------------------------------------------------------------------------
    // On-Chip M9K Activation Buffers (4 Parallel Token Lanes, Zero Duplication!)
    // ------------------------------------------------------------------------
    // Residual stream x (4 lanes x 192) & shared Q/O buffer (4 lanes x 192)
    (* ramstyle = "M9K" *) reg signed [15:0] x_b0  [0:191], x_b1  [0:191], x_b2  [0:191], x_b3  [0:191];
    (* ramstyle = "M9K" *) reg signed [15:0] qo_b0 [0:191], qo_b1 [0:191], qo_b2 [0:191], qo_b3 [0:191];
    (* ramstyle = "M9K" *) reg signed [15:0] k_b0  [0:95],  k_b1  [0:95],  k_b2  [0:95],  k_b3  [0:95];
    (* ramstyle = "M9K" *) reg signed [15:0] v_b0  [0:95],  v_b1  [0:95],  v_b2  [0:95],  v_b3  [0:95];
    (* ramstyle = "M9K" *) reg signed [15:0] up_b0 [0:1023], up_b1 [0:1023], up_b2 [0:1023], up_b3 [0:1023];
    (* ramstyle = "M9K" *) reg signed [15:0] logits_buf [0:21];

    // Shared 192-dim 4-lane x 4-bank x 32-bit M9K (holds norm OR attn output = 16 M9Ks!)
    (* ramstyle = "M9K" *) reg [31:0] act0_w0 [0:23], act0_w1 [0:23], act0_w2 [0:23], act0_w3 [0:23];
    (* ramstyle = "M9K" *) reg [31:0] act1_w0 [0:23], act1_w1 [0:23], act1_w2 [0:23], act1_w3 [0:23];
    (* ramstyle = "M9K" *) reg [31:0] act2_w0 [0:23], act2_w1 [0:23], act2_w2 [0:23], act2_w3 [0:23];
    (* ramstyle = "M9K" *) reg [31:0] act3_w0 [0:23], act3_w1 [0:23], act3_w2 [0:23], act3_w3 [0:23];

    // 1024-dim 4-lane x 4-bank x 32-bit M9K (holds gate_proj / swiglu output = 16 M9Ks!)
    (* ramstyle = "M9K" *) reg [31:0] mlp0_w0 [0:127], mlp0_w1 [0:127], mlp0_w2 [0:127], mlp0_w3 [0:127];
    (* ramstyle = "M9K" *) reg [31:0] mlp1_w0 [0:127], mlp1_w1 [0:127], mlp1_w2 [0:127], mlp1_w3 [0:127];
    (* ramstyle = "M9K" *) reg [31:0] mlp2_w0 [0:127], mlp2_w1 [0:127], mlp2_w2 [0:127], mlp2_w3 [0:127];
    (* ramstyle = "M9K" *) reg [31:0] mlp3_w0 [0:127], mlp3_w1 [0:127], mlp3_w2 [0:127], mlp3_w3 [0:127];

    // ------------------------------------------------------------------------
    // FSM States
    // ------------------------------------------------------------------------
    localparam [4:0] S_IDLE       = 5'd0;
    localparam [4:0] S_EMB_DISP   = 5'd1;
    localparam [4:0] S_EMB_REQ    = 5'd2;
    localparam [4:0] S_EMB_STREAM = 5'd3;
    localparam [4:0] S_PREF_RD    = 5'd4;
    localparam [4:0] S_PREF_WR    = 5'd5;
    localparam [4:0] S_NORM1      = 5'd6;
    localparam [4:0] S_Q_PROJ     = 5'd7;
    localparam [4:0] S_K_PROJ     = 5'd8;
    localparam [4:0] S_V_PROJ     = 5'd9;
    localparam [4:0] S_ROPE_Q     = 5'd10;
    localparam [4:0] S_ROPE_K     = 5'd11;
    localparam [4:0] S_ATTN       = 5'd12;
    localparam [4:0] S_O_PROJ     = 5'd13;
    localparam [4:0] S_RES1_RD    = 5'd14;
    localparam [4:0] S_RES1_WR    = 5'd15;
    localparam [4:0] S_NORM2      = 5'd16;
    localparam [4:0] S_GATE_PROJ  = 5'd17;
    localparam [4:0] S_UP_PROJ    = 5'd18;
    localparam [4:0] S_SWIGLU     = 5'd19;
    localparam [4:0] S_DOWN_PROJ  = 5'd20;
    localparam [4:0] S_RES2_RD    = 5'd21;
    localparam [4:0] S_RES2_WR    = 5'd22;
    localparam [4:0] S_FNORM      = 5'd23;
    localparam [4:0] S_LM_HEAD    = 5'd24;
    localparam [4:0] S_DONE       = 5'd25;

    reg [4:0]  state;
    reg [2:0]  lat_mode;
    reg        lat_head_full;
    reg        lat_skip_head;
    reg [1:0]  lat_batch_m1;
    reg [6:0]  lat_pos;
    reg [1:0]  lat_esrc [0:3];
    reg [14:0] lat_tid  [0:3];

    reg [1:0]  cur_lane;       // Active lane 0..lat_batch_m1 for sequential per-token ops
    reg [7:0]  vec_idx;
    reg        emb_half;       // 0=low16, 1=high16 of 32-bit SDRAM embed word
    reg [24:0] emb_ptr;

    // Even-element holding registers for sequential 16->32-bit M9K packing
    reg signed [15:0] act_even_reg;
    reg signed [15:0] mlp_even0, mlp_even1, mlp_even2, mlp_even3;

    wire [6:0] cur_lane_pos = lat_pos + {5'd0, cur_lane};

    // ------------------------------------------------------------------------
    // Submodule Instances
    // ------------------------------------------------------------------------
    reg                rn_start;
    reg  [24:0]        rn_w_base;
    wire               rn_done;
    wire [7:0]         rn_x_addr;
    reg  signed [15:0] rn_x_data;
    wire               rn_y_we;
    wire [7:0]         rn_y_addr;
    wire signed [15:0] rn_y_data;
    wire               rn_sdram_req;
    wire [24:0]        rn_sdram_addr;
    wire [23:0]        rn_sdram_blen32;
    wire               rn_sdram_rdy;

    rms_norm #(.LUT_FILE(RSQRT_LUT_FILE)) u_rms_norm (
        .clk               (clk),
        .rst_n             (rst_n),
        .abort             (abort),
        .start             (rn_start),
        .w_is_q8_8         (lat_mode == 3'd1),
        .w_base_word       (rn_w_base),
        .done              (rn_done),
        .x_rd_addr         (rn_x_addr),
        .x_rd_data         (rn_x_data),
        .y_wr_en           (rn_y_we),
        .y_wr_addr         (rn_y_addr),
        .y_wr_data         (rn_y_data),
        .sdram_req_valid   (rn_sdram_req),
        .sdram_req_addr    (rn_sdram_addr),
        .sdram_req_blen32  (rn_sdram_blen32),
        .sdram_req_ready   (sdram_req_ready),
        .sdram_rsp_rdata32 (sdram_rsp_rdata32),
        .sdram_rsp_valid   (sdram_rsp_valid),
        .sdram_rsp_last    (sdram_rsp_last),
        .sdram_rsp_ready   (rn_sdram_rdy)
    );

    reg                gv_start;
    reg  [1:0]         gv_batch_m1;
    reg  [15:0]        gv_out_dim;
    reg  [10:0]        gv_in_dim;
    reg  [24:0]        gv_w_base;
    reg  [24:0]        gv_s_base;
    reg                gv_store_y;
    wire               gv_done;
    wire [14:0]        gv_argmax_idx;
    wire signed [15:0] gv_argmax_val;
    wire [6:0]         gv_x_baddr;
    reg  [31:0]        gv_x0_w0, gv_x0_w1, gv_x0_w2, gv_x0_w3;
    reg  [31:0]        gv_x1_w0, gv_x1_w1, gv_x1_w2, gv_x1_w3;
    reg  [31:0]        gv_x2_w0, gv_x2_w1, gv_x2_w2, gv_x2_w3;
    reg  [31:0]        gv_x3_w0, gv_x3_w1, gv_x3_w2, gv_x3_w3;
    wire               gv_y_we;
    wire [9:0]         gv_y_addr;
    wire signed [15:0] gv_y_d0, gv_y_d1, gv_y_d2, gv_y_d3;
    wire               gv_sdram_req;
    wire [24:0]        gv_sdram_addr;
    wire [23:0]        gv_sdram_blen32;
    wire               gv_sdram_rdy;

    gemv_engine u_gemv (
        .clk               (clk),
        .rst_n             (rst_n),
        .abort             (abort),
        .start             (gv_start),
        .prec_mode         (lat_mode),
        .batch_m1          (gv_batch_m1),
        .out_dim           (gv_out_dim),
        .in_dim            (gv_in_dim),
        .w_base_word       (gv_w_base),
        .s_base_word       (gv_s_base),
        .store_y           (gv_store_y),
        .done              (gv_done),
        .argmax_idx        (gv_argmax_idx),
        .argmax_val        (gv_argmax_val),
        .x_bank_addr       (gv_x_baddr),
        .x0_w0(gv_x0_w0), .x0_w1(gv_x0_w1), .x0_w2(gv_x0_w2), .x0_w3(gv_x0_w3),
        .x1_w0(gv_x1_w0), .x1_w1(gv_x1_w1), .x1_w2(gv_x1_w2), .x1_w3(gv_x1_w3),
        .x2_w0(gv_x2_w0), .x2_w1(gv_x2_w1), .x2_w2(gv_x2_w2), .x2_w3(gv_x2_w3),
        .x3_w0(gv_x3_w0), .x3_w1(gv_x3_w1), .x3_w2(gv_x3_w2), .x3_w3(gv_x3_w3),
        .y_wr_en           (gv_y_we),
        .y_wr_addr         (gv_y_addr),
        .y_wr_d0           (gv_y_d0),
        .y_wr_d1           (gv_y_d1),
        .y_wr_d2           (gv_y_d2),
        .y_wr_d3           (gv_y_d3),
        .sdram_req_valid   (gv_sdram_req),
        .sdram_req_addr    (gv_sdram_addr),
        .sdram_req_blen32  (gv_sdram_blen32),
        .sdram_req_ready   (sdram_req_ready),
        .sdram_rsp_rdata32 (sdram_rsp_rdata32),
        .sdram_rsp_valid   (sdram_rsp_valid),
        .sdram_rsp_last    (sdram_rsp_last),
        .sdram_rsp_ready   (gv_sdram_rdy)
    );

    reg                rp_start;
    reg  [1:0]         rp_heads;
    wire               rp_done;
    wire [7:0]         rp_rd_addr;
    reg  signed [15:0] rp_rd_data;
    wire               rp_wr_en;
    wire [7:0]         rp_wr_addr;
    wire signed [15:0] rp_wr_data;

    rope_unit #(
        .COS_LUT_FILE(ROPE_COS_LUT_FILE),
        .SIN_LUT_FILE(ROPE_SIN_LUT_FILE)
    ) u_rope (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (rp_start),
        .pos         (cur_lane_pos),
        .num_heads   (rp_heads),
        .done        (rp_done),
        .vec_rd_addr (rp_rd_addr),
        .vec_rd_data (rp_rd_data),
        .vec_wr_en   (rp_wr_en),
        .vec_wr_addr (rp_wr_addr),
        .vec_wr_data (rp_wr_data)
    );

    reg                at_start;
    wire               at_done;
    wire [7:0]         at_q_addr;
    reg  signed [15:0] at_q_data;
    wire [6:0]         at_kv_addr;
    reg  signed [15:0] at_k_data;
    reg  signed [15:0] at_v_data;
    wire               at_out_we;
    wire [7:0]         at_out_addr;
    wire signed [15:0] at_out_data;

    attention_unit #(.EXP_LUT_FILE(EXP_LUT_FILE)) u_attn (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (at_start),
        .pos         (cur_lane_pos),
        .done        (at_done),
        .q_rd_addr   (at_q_addr),
        .q_rd_data   (at_q_data),
        .kv_rd_addr  (at_kv_addr),
        .k_rd_data   (at_k_data),
        .v_rd_data   (at_v_data),
        .out_wr_en   (at_out_we),
        .out_wr_addr (at_out_addr),
        .out_wr_data (at_out_data)
    );

    reg                sw_start;
    wire               sw_done;
    wire [9:0]         sw_rd_addr;
    reg  signed [15:0] sw_gate_data;
    reg  signed [15:0] sw_up_data;
    wire               sw_wr_en;
    wire [9:0]         sw_wr_addr;
    wire signed [15:0] sw_wr_data;

    swiglu_unit #(.LUT_FILE(SILU_LUT_FILE)) u_swiglu (
        .clk          (clk),
        .rst_n        (rst_n),
        .start        (sw_start),
        .done         (sw_done),
        .rd_addr      (sw_rd_addr),
        .gate_rd_data (sw_gate_data),
        .up_rd_data   (sw_up_data),
        .wr_en        (sw_wr_en),
        .wr_addr      (sw_wr_addr),
        .wr_data      (sw_wr_data)
    );

    // ------------------------------------------------------------------------
    // SDRAM 32-Bit Burst Request & Ready Mux
    // ------------------------------------------------------------------------
    reg        emb_sdram_req;
    reg [24:0] emb_sdram_addr;
    wire       emb_sdram_rdy = (state == S_EMB_STREAM) && sdram_rsp_valid && emb_half;

    always @(*) begin
        if (state == S_EMB_REQ || state == S_EMB_STREAM) begin
            sdram_req_valid  = emb_sdram_req;
            sdram_req_addr   = emb_sdram_addr;
            sdram_req_blen32 = 24'd96; // 96 x 32-bit = 192 embedding words
            sdram_rsp_ready  = emb_sdram_rdy;
        end else if (state == S_NORM1 || state == S_NORM2 || state == S_FNORM) begin
            sdram_req_valid  = rn_sdram_req;
            sdram_req_addr   = rn_sdram_addr;
            sdram_req_blen32 = rn_sdram_blen32;
            sdram_rsp_ready  = rn_sdram_rdy;
        end else begin
            sdram_req_valid  = gv_sdram_req;
            sdram_req_addr   = gv_sdram_addr;
            sdram_req_blen32 = gv_sdram_blen32;
            sdram_rsp_ready  = gv_sdram_rdy;
        end
    end

    // ------------------------------------------------------------------------
    // Unified Single-Port Read Addresses (Zero Quartus M9K Duplication!)
    // ------------------------------------------------------------------------
    wire [7:0] x_rd_a  = (state == S_RES1_RD || state == S_RES2_RD) ? vec_idx : rn_x_addr;
    wire [7:0] qo_rd_a = (state == S_RES1_RD || state == S_RES2_RD) ? vec_idx :
                         (state == S_ROPE_Q)                        ? rp_rd_addr : at_q_addr;
    wire [6:0] k_rd_a  = (state == S_ROPE_K) ? rp_rd_addr[6:0] : at_kv_addr;
    wire [4:0] act_rba = gv_x_baddr[4:0];
    wire [6:0] mlp_rba = (state == S_SWIGLU) ? sw_rd_addr[9:3] : gv_x_baddr;

    // Registered M9K outputs
    reg signed [15:0] x_q0, x_q1, x_q2, x_q3;
    reg signed [15:0] qo_q0, qo_q1, qo_q2, qo_q3;
    reg signed [15:0] k_q0, k_q1, k_q2, k_q3;
    reg signed [15:0] v_q0, v_q1, v_q2, v_q3;
    reg signed [15:0] up_q0, up_q1, up_q2, up_q3;

    reg [31:0] a0_q0, a0_q1, a0_q2, a0_q3;
    reg [31:0] a1_q0, a1_q1, a1_q2, a1_q3;
    reg [31:0] a2_q0, a2_q1, a2_q2, a2_q3;
    reg [31:0] a3_q0, a3_q1, a3_q2, a3_q3;

    reg [31:0] m0_q0, m0_q1, m0_q2, m0_q3;
    reg [31:0] m1_q0, m1_q1, m1_q2, m1_q3;
    reg [31:0] m2_q0, m2_q1, m2_q2, m2_q3;
    reg [31:0] m3_q0, m3_q1, m3_q2, m3_q3;
    reg [2:0]  sw_elem_sel_q;

    // Helper functions
    function signed [15:0] sat_add16;
        input signed [15:0] a;
        input signed [15:0] b;
        reg signed [16:0] s;
        begin
            s = $signed({a[15], a}) + $signed({b[15], b});
            if (s > 17'sd32767)
                sat_add16 = 16'sd32767;
            else if (s < -17'sd32768)
                sat_add16 = 16'sh8000;
            else
                sat_add16 = s[15:0];
        end
    endfunction

    wire [15:0]        emb_w16  = emb_half ? sdram_rsp_rdata32[31:16] : sdram_rsp_rdata32[15:0];
    wire signed [15:0] emb_q8_8 = ($signed(emb_w16) + 16'sd8) >>> 4;

    // Lane-selected residual values
    reg signed [15:0] res_x_sel, res_o_sel;
    always @(*) begin
        case (cur_lane)
            2'd0:    begin res_x_sel = x_q0; res_o_sel = qo_q0; end
            2'd1:    begin res_x_sel = x_q1; res_o_sel = qo_q1; end
            2'd2:    begin res_x_sel = x_q2; res_o_sel = qo_q2; end
            default: begin res_x_sel = x_q3; res_o_sel = qo_q3; end
        endcase
    end
    wire signed [15:0] res_sum = sat_add16(res_x_sel, res_o_sel);

    // Target lane for act192 write (S_FNORM always writes to lane 0 for B=1 LM_HEAD!)
    wire [1:0] act_wr_lane = (state == S_FNORM) ? 2'd0 : cur_lane;
    wire       act_wr_en   = rn_y_we || (state == S_ATTN && at_out_we);
    wire [7:0] act_wr_addr = rn_y_we ? rn_y_addr : at_out_addr;
    wire signed [15:0] act_wr_data = rn_y_we ? rn_y_data : at_out_data;

    // ------------------------------------------------------------------------
    // Synchronous M9K Reads & Writes (No async reset -> 100% Clean M9K!)
    // ------------------------------------------------------------------------
    always @(posedge clk) begin
        // --- Reads ---
        x_q0  <= x_b0[x_rd_a];   x_q1  <= x_b1[x_rd_a];   x_q2  <= x_b2[x_rd_a];   x_q3  <= x_b3[x_rd_a];
        qo_q0 <= qo_b0[qo_rd_a]; qo_q1 <= qo_b1[qo_rd_a]; qo_q2 <= qo_b2[qo_rd_a]; qo_q3 <= qo_b3[qo_rd_a];
        k_q0  <= k_b0[k_rd_a];   k_q1  <= k_b1[k_rd_a];   k_q2  <= k_b2[k_rd_a];   k_q3  <= k_b3[k_rd_a];
        v_q0  <= v_b0[at_kv_addr]; v_q1 <= v_b1[at_kv_addr]; v_q2 <= v_b2[at_kv_addr]; v_q3 <= v_b3[at_kv_addr];
        up_q0 <= up_b0[sw_rd_addr]; up_q1 <= up_b1[sw_rd_addr]; up_q2 <= up_b2[sw_rd_addr]; up_q3 <= up_b3[sw_rd_addr];
        host_logit_rd_data <= logits_buf[host_logit_rd_addr];

        a0_q0 <= act0_w0[act_rba]; a0_q1 <= act0_w1[act_rba]; a0_q2 <= act0_w2[act_rba]; a0_q3 <= act0_w3[act_rba];
        a1_q0 <= act1_w0[act_rba]; a1_q1 <= act1_w1[act_rba]; a1_q2 <= act1_w2[act_rba]; a1_q3 <= act1_w3[act_rba];
        a2_q0 <= act2_w0[act_rba]; a2_q1 <= act2_w1[act_rba]; a2_q2 <= act2_w2[act_rba]; a2_q3 <= act2_w3[act_rba];
        a3_q0 <= act3_w0[act_rba]; a3_q1 <= act3_w1[act_rba]; a3_q2 <= act3_w2[act_rba]; a3_q3 <= act3_w3[act_rba];

        m0_q0 <= mlp0_w0[mlp_rba]; m0_q1 <= mlp0_w1[mlp_rba]; m0_q2 <= mlp0_w2[mlp_rba]; m0_q3 <= mlp0_w3[mlp_rba];
        m1_q0 <= mlp1_w0[mlp_rba]; m1_q1 <= mlp1_w1[mlp_rba]; m1_q2 <= mlp1_w2[mlp_rba]; m1_q3 <= mlp1_w3[mlp_rba];
        m2_q0 <= mlp2_w0[mlp_rba]; m2_q1 <= mlp2_w1[mlp_rba]; m2_q2 <= mlp2_w2[mlp_rba]; m2_q3 <= mlp2_w3[mlp_rba];
        m3_q0 <= mlp3_w0[mlp_rba]; m3_q1 <= mlp3_w1[mlp_rba]; m3_q2 <= mlp3_w2[mlp_rba]; m3_q3 <= mlp3_w3[mlp_rba];
        sw_elem_sel_q <= sw_rd_addr[2:0];

        // --- Writes to x_b0..3 ---
        if (host_x_wr_en && state == S_IDLE) begin
            case (host_x_wr_lane)
                2'd0: x_b0[host_x_wr_addr] <= host_x_wr_data;
                2'd1: x_b1[host_x_wr_addr] <= host_x_wr_data;
                2'd2: x_b2[host_x_wr_addr] <= host_x_wr_data;
                2'd3: x_b3[host_x_wr_addr] <= host_x_wr_data;
            endcase
        end else if (state == S_EMB_STREAM && sdram_rsp_valid) begin
            case (cur_lane)
                2'd0: x_b0[vec_idx] <= emb_q8_8;
                2'd1: x_b1[vec_idx] <= emb_q8_8;
                2'd2: x_b2[vec_idx] <= emb_q8_8;
                2'd3: x_b3[vec_idx] <= emb_q8_8;
            endcase
        end else if (state == S_PREF_WR) begin
            case (cur_lane)
                2'd0: x_b0[vec_idx] <= prefix_rom_q;
                2'd1: x_b1[vec_idx] <= prefix_rom_q;
                2'd2: x_b2[vec_idx] <= prefix_rom_q;
                2'd3: x_b3[vec_idx] <= prefix_rom_q;
            endcase
        end else if (state == S_RES1_WR || state == S_RES2_WR) begin
            case (cur_lane)
                2'd0: x_b0[vec_idx] <= res_sum;
                2'd1: x_b1[vec_idx] <= res_sum;
                2'd2: x_b2[vec_idx] <= res_sum;
                2'd3: x_b3[vec_idx] <= res_sum;
            endcase
        end

        // --- Sequential 16->32-bit packed writes into shared act192 M9Ks ---
        if (act_wr_en) begin
            if (!act_wr_addr[0]) begin
                act_even_reg <= act_wr_data;
            end else begin
                case ({act_wr_lane, act_wr_addr[2:1]})
                    4'b00_00: act0_w0[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b00_01: act0_w1[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b00_10: act0_w2[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b00_11: act0_w3[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b01_00: act1_w0[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b01_01: act1_w1[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b01_10: act1_w2[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b01_11: act1_w3[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b10_00: act2_w0[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b10_01: act2_w1[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b10_10: act2_w2[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b10_11: act2_w3[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b11_00: act3_w0[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b11_01: act3_w1[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b11_10: act3_w2[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                    4'b11_11: act3_w3[act_wr_addr[7:3]] <= {act_wr_data, act_even_reg};
                endcase
            end
        end

        // --- Sequential 16->32-bit packed writes into mlp M9Ks (parallel gate_proj or per-lane swiglu) ---
        if (state == S_GATE_PROJ && gv_y_we) begin
            if (!gv_y_addr[0]) begin
                mlp_even0 <= gv_y_d0; mlp_even1 <= gv_y_d1; mlp_even2 <= gv_y_d2; mlp_even3 <= gv_y_d3;
            end else begin
                case (gv_y_addr[2:1])
                    2'd0: begin
                        mlp0_w0[gv_y_addr[9:3]] <= {gv_y_d0, mlp_even0};
                        mlp1_w0[gv_y_addr[9:3]] <= {gv_y_d1, mlp_even1};
                        mlp2_w0[gv_y_addr[9:3]] <= {gv_y_d2, mlp_even2};
                        mlp3_w0[gv_y_addr[9:3]] <= {gv_y_d3, mlp_even3};
                    end
                    2'd1: begin
                        mlp0_w1[gv_y_addr[9:3]] <= {gv_y_d0, mlp_even0};
                        mlp1_w1[gv_y_addr[9:3]] <= {gv_y_d1, mlp_even1};
                        mlp2_w1[gv_y_addr[9:3]] <= {gv_y_d2, mlp_even2};
                        mlp3_w1[gv_y_addr[9:3]] <= {gv_y_d3, mlp_even3};
                    end
                    2'd2: begin
                        mlp0_w2[gv_y_addr[9:3]] <= {gv_y_d0, mlp_even0};
                        mlp1_w2[gv_y_addr[9:3]] <= {gv_y_d1, mlp_even1};
                        mlp2_w2[gv_y_addr[9:3]] <= {gv_y_d2, mlp_even2};
                        mlp3_w2[gv_y_addr[9:3]] <= {gv_y_d3, mlp_even3};
                    end
                    2'd3: begin
                        mlp0_w3[gv_y_addr[9:3]] <= {gv_y_d0, mlp_even0};
                        mlp1_w3[gv_y_addr[9:3]] <= {gv_y_d1, mlp_even1};
                        mlp2_w3[gv_y_addr[9:3]] <= {gv_y_d2, mlp_even2};
                        mlp3_w3[gv_y_addr[9:3]] <= {gv_y_d3, mlp_even3};
                    end
                endcase
            end
        end else if (state == S_SWIGLU && sw_wr_en) begin
            if (!sw_wr_addr[0]) begin
                mlp_even0 <= sw_wr_data;
            end else begin
                case ({cur_lane, sw_wr_addr[2:1]})
                    4'b00_00: mlp0_w0[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b00_01: mlp0_w1[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b00_10: mlp0_w2[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b00_11: mlp0_w3[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b01_00: mlp1_w0[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b01_01: mlp1_w1[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b01_10: mlp1_w2[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b01_11: mlp1_w3[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b10_00: mlp2_w0[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b10_01: mlp2_w1[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b10_10: mlp2_w2[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b10_11: mlp2_w3[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b11_00: mlp3_w0[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b11_01: mlp3_w1[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b11_10: mlp3_w2[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                    4'b11_11: mlp3_w3[sw_wr_addr[9:3]] <= {sw_wr_data, mlp_even0};
                endcase
            end
        end

        // --- Parallel 4-lane writes to qo_b0..3, k_b0..3, v_b0..3, up_b0..3 ---
        if ((state == S_Q_PROJ || state == S_O_PROJ || state == S_DOWN_PROJ) && gv_y_we) begin
            qo_b0[gv_y_addr[7:0]] <= gv_y_d0;
            qo_b1[gv_y_addr[7:0]] <= gv_y_d1;
            qo_b2[gv_y_addr[7:0]] <= gv_y_d2;
            qo_b3[gv_y_addr[7:0]] <= gv_y_d3;
        end else if (state == S_ROPE_Q && rp_wr_en) begin
            case (cur_lane)
                2'd0: qo_b0[rp_wr_addr] <= rp_wr_data;
                2'd1: qo_b1[rp_wr_addr] <= rp_wr_data;
                2'd2: qo_b2[rp_wr_addr] <= rp_wr_data;
                2'd3: qo_b3[rp_wr_addr] <= rp_wr_data;
            endcase
        end

        if (state == S_K_PROJ && gv_y_we) begin
            k_b0[gv_y_addr[6:0]] <= gv_y_d0;
            k_b1[gv_y_addr[6:0]] <= gv_y_d1;
            k_b2[gv_y_addr[6:0]] <= gv_y_d2;
            k_b3[gv_y_addr[6:0]] <= gv_y_d3;
        end else if (state == S_ROPE_K && rp_wr_en) begin
            case (cur_lane)
                2'd0: k_b0[rp_wr_addr[6:0]] <= rp_wr_data;
                2'd1: k_b1[rp_wr_addr[6:0]] <= rp_wr_data;
                2'd2: k_b2[rp_wr_addr[6:0]] <= rp_wr_data;
                2'd3: k_b3[rp_wr_addr[6:0]] <= rp_wr_data;
            endcase
        end

        if (state == S_V_PROJ && gv_y_we) begin
            v_b0[gv_y_addr[6:0]] <= gv_y_d0;
            v_b1[gv_y_addr[6:0]] <= gv_y_d1;
            v_b2[gv_y_addr[6:0]] <= gv_y_d2;
            v_b3[gv_y_addr[6:0]] <= gv_y_d3;
        end

        if (state == S_UP_PROJ && gv_y_we) begin
            up_b0[gv_y_addr] <= gv_y_d0;
            up_b1[gv_y_addr] <= gv_y_d1;
            up_b2[gv_y_addr] <= gv_y_d2;
            up_b3[gv_y_addr] <= gv_y_d3;
        end

        if (state == S_LM_HEAD && gv_y_we && !lat_head_full) begin
            logits_buf[gv_y_addr[4:0]] <= gv_y_d0;
        end
    end

    // ------------------------------------------------------------------------
    // Combinational Read Muxes into GEMV, RMSNorm, RoPE, Attention, SwiGLU
    // ------------------------------------------------------------------------
    reg [31:0] sw_m_w0, sw_m_w1, sw_m_w2, sw_m_w3;
    reg [31:0] sw_m_word;

    always @(*) begin
        // GEMV 4-lane input mux (mlp for S_DOWN_PROJ, shared act192 for all others)
        if (state == S_DOWN_PROJ) begin
            gv_x0_w0 = m0_q0; gv_x0_w1 = m0_q1; gv_x0_w2 = m0_q2; gv_x0_w3 = m0_q3;
            gv_x1_w0 = m1_q0; gv_x1_w1 = m1_q1; gv_x1_w2 = m1_q2; gv_x1_w3 = m1_q3;
            gv_x2_w0 = m2_q0; gv_x2_w1 = m2_q1; gv_x2_w2 = m2_q2; gv_x2_w3 = m2_q3;
            gv_x3_w0 = m3_q0; gv_x3_w1 = m3_q1; gv_x3_w2 = m3_q2; gv_x3_w3 = m3_q3;
        end else begin
            gv_x0_w0 = a0_q0; gv_x0_w1 = a0_q1; gv_x0_w2 = a0_q2; gv_x0_w3 = a0_q3;
            gv_x1_w0 = a1_q0; gv_x1_w1 = a1_q1; gv_x1_w2 = a1_q2; gv_x1_w3 = a1_q3;
            gv_x2_w0 = a2_q0; gv_x2_w1 = a2_q1; gv_x2_w2 = a2_q2; gv_x2_w3 = a2_q3;
            gv_x3_w0 = a3_q0; gv_x3_w1 = a3_q1; gv_x3_w2 = a3_q2; gv_x3_w3 = a3_q3;
        end

        // Lane-selected scalar reads
        case (cur_lane)
            2'd0: begin
                rn_x_data  = x_q0;
                at_q_data  = qo_q0;
                at_k_data  = k_q0;
                at_v_data  = v_q0;
                sw_up_data = up_q0;
                rp_rd_data = (state == S_ROPE_Q) ? qo_q0 : k_q0;
                sw_m_w0 = m0_q0; sw_m_w1 = m0_q1; sw_m_w2 = m0_q2; sw_m_w3 = m0_q3;
            end
            2'd1: begin
                rn_x_data  = x_q1;
                at_q_data  = qo_q1;
                at_k_data  = k_q1;
                at_v_data  = v_q1;
                sw_up_data = up_q1;
                rp_rd_data = (state == S_ROPE_Q) ? qo_q1 : k_q1;
                sw_m_w0 = m1_q0; sw_m_w1 = m1_q1; sw_m_w2 = m1_q2; sw_m_w3 = m1_q3;
            end
            2'd2: begin
                rn_x_data  = x_q2;
                at_q_data  = qo_q2;
                at_k_data  = k_q2;
                at_v_data  = v_q2;
                sw_up_data = up_q2;
                rp_rd_data = (state == S_ROPE_Q) ? qo_q2 : k_q2;
                sw_m_w0 = m2_q0; sw_m_w1 = m2_q1; sw_m_w2 = m2_q2; sw_m_w3 = m2_q3;
            end
            default: begin
                rn_x_data  = x_q3;
                at_q_data  = qo_q3;
                at_k_data  = k_q3;
                at_v_data  = v_q3;
                sw_up_data = up_q3;
                rp_rd_data = (state == S_ROPE_Q) ? qo_q3 : k_q3;
                sw_m_w0 = m3_q0; sw_m_w1 = m3_q1; sw_m_w2 = m3_q2; sw_m_w3 = m3_q3;
            end
        endcase

        case (sw_elem_sel_q[2:1])
            2'd0:    sw_m_word = sw_m_w0;
            2'd1:    sw_m_word = sw_m_w1;
            2'd2:    sw_m_word = sw_m_w2;
            default: sw_m_word = sw_m_w3;
        endcase
        sw_gate_data = sw_elem_sel_q[0] ? $signed(sw_m_word[31:16]) : $signed(sw_m_word[15:0]);
    end

    // ------------------------------------------------------------------------
    // 6-Precision SDRAM Address Selector Functions
    // ------------------------------------------------------------------------
    function [24:0] sel_w_addr;
        input [2:0]  m;
        input [24:0] off16;
        input [24:0] off_i8;
        input [24:0] off_i4;
        input [24:0] off_f32;
        begin
            case (m)
                3'd0:    sel_w_addr = BASE_Q4   + off16;
                3'd1:    sel_w_addr = BASE_Q8   + off16;
                3'd2:    sel_w_addr = BASE_INT8 + off_i8;
                3'd3:    sel_w_addr = BASE_INT4 + off_i4;
                3'd4:    sel_w_addr = BASE_FP16 + off16;
                default: sel_w_addr = BASE_FP32 + off_f32;
            endcase
        end
    endfunction

    function [24:0] sel_s_addr;
        input [2:0]  m;
        input [24:0] off_i8;
        input [24:0] off_i4;
        begin
            case (m)
                3'd2:    sel_s_addr = BASE_INT8 + off_i8;
                3'd3:    sel_s_addr = BASE_INT4 + off_i4;
                default: sel_s_addr = 25'd0;
            endcase
        end
    endfunction

    // ------------------------------------------------------------------------
    // Master Batched Sequencer FSM + Hardware Cycle Counter (with Panic Abort!)
    // ------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state           <= S_IDLE;
            done            <= 1'b0;
            pred_id         <= 15'd0;
            cycle_count     <= 32'd0;
            lat_mode        <= 3'd0;
            lat_head_full   <= 1'b0;
            lat_skip_head   <= 1'b0;
            lat_batch_m1    <= 2'd0;
            lat_pos         <= 7'd0;
            lat_esrc[0]     <= 2'd0; lat_esrc[1] <= 2'd0; lat_esrc[2] <= 2'd0; lat_esrc[3] <= 2'd0;
            lat_tid[0]      <= 15'd0; lat_tid[1] <= 15'd0; lat_tid[2] <= 15'd0; lat_tid[3] <= 15'd0;
            cur_lane        <= 2'd0;
            vec_idx         <= 8'd0;
            emb_half        <= 1'b0;
            emb_ptr         <= 25'd0;
            emb_sdram_req   <= 1'b0;
            emb_sdram_addr  <= 25'd0;
            prefix_rom_addr <= 11'd0;
            rn_start        <= 1'b0;
            rn_w_base       <= 25'd0;
            gv_start        <= 1'b0;
            gv_batch_m1     <= 2'd0;
            gv_out_dim      <= 16'd0;
            gv_in_dim       <= 11'd0;
            gv_w_base       <= 25'd0;
            gv_s_base       <= 25'd0;
            gv_store_y      <= 1'b1;
            rp_start        <= 1'b0;
            rp_heads        <= 2'd1;
            at_start        <= 1'b0;
            sw_start        <= 1'b0;
        end else if (abort) begin
            state         <= S_IDLE;
            done          <= 1'b0;
            emb_sdram_req <= 1'b0;
            rn_start      <= 1'b0;
            gv_start      <= 1'b0;
            rp_start      <= 1'b0;
            at_start      <= 1'b0;
            sw_start      <= 1'b0;
        end else begin
            done          <= 1'b0;
            emb_sdram_req <= 1'b0;
            rn_start      <= 1'b0;
            gv_start      <= 1'b0;
            rp_start      <= 1'b0;
            at_start      <= 1'b0;
            sw_start      <= 1'b0;

            if (state != S_IDLE && state != S_DONE) begin
                cycle_count <= cycle_count + 32'd1;
            end

            case (state)
                S_IDLE: begin
                    if (start) begin
                        lat_mode      <= prec_mode;
                        lat_head_full <= head_full;
                        lat_skip_head <= skip_lm_head;
                        lat_batch_m1  <= batch_m1;
                        lat_pos       <= pos;
                        lat_esrc[0]   <= embed_src0; lat_esrc[1] <= embed_src1;
                        lat_esrc[2]   <= embed_src2; lat_esrc[3] <= embed_src3;
                        lat_tid[0]    <= token_id0;  lat_tid[1]  <= token_id1;
                        lat_tid[2]    <= token_id2;  lat_tid[3]  <= token_id3;
                        cur_lane      <= 2'd0;
                        vec_idx       <= 8'd0;
                        emb_half      <= 1'b0;
                        cycle_count   <= 32'd0;
                        state         <= S_EMB_DISP;
                    end
                end

                // Dispatch embedding load for cur_lane (0..lat_batch_m1)
                S_EMB_DISP: begin
                    vec_idx  <= 8'd0;
                    emb_half <= 1'b0;
                    if (lat_esrc[cur_lane] == 2'd1) begin
                        emb_ptr <= BASE_EMBED + {3'd0, lat_tid[cur_lane], 7'd0} + {4'd0, lat_tid[cur_lane], 6'd0};
                        state   <= S_EMB_REQ;
                    end else if (lat_esrc[cur_lane] == 2'd2) begin
                        prefix_rom_addr <= {1'b0, lat_tid[cur_lane][2:0], 7'd0} + {2'b00, lat_tid[cur_lane][2:0], 6'd0};
                        state           <= S_PREF_RD;
                    end else begin
                        // Already loaded into x_b{cur_lane} by host
                        if (cur_lane == lat_batch_m1) begin
                            cur_lane  <= 2'd0;
                            rn_w_base <= sel_w_addr(lat_mode, OFF16_NORM1, I8_NORM1, I4_NORM1, F32_NORM1);
                            rn_start  <= 1'b1;
                            state     <= S_NORM1;
                        end else begin
                            cur_lane <= cur_lane + 2'd1;
                        end
                    end
                end

                S_EMB_REQ: begin
                    if (sdram_req_ready) begin
                        emb_sdram_req  <= 1'b1;
                        emb_sdram_addr <= emb_ptr;
                        state          <= S_EMB_STREAM;
                    end
                end

                S_EMB_STREAM: begin
                    if (sdram_rsp_valid) begin
                        emb_half <= ~emb_half;
                        if (emb_half && sdram_rsp_last) begin
                            if (cur_lane == lat_batch_m1) begin
                                cur_lane  <= 2'd0;
                                rn_w_base <= sel_w_addr(lat_mode, OFF16_NORM1, I8_NORM1, I4_NORM1, F32_NORM1);
                                rn_start  <= 1'b1;
                                state     <= S_NORM1;
                            end else begin
                                cur_lane <= cur_lane + 2'd1;
                                state    <= S_EMB_DISP;
                            end
                        end else begin
                            vec_idx <= vec_idx + 8'd1;
                        end
                    end
                end

                S_PREF_RD: state <= S_PREF_WR;

                S_PREF_WR: begin
                    if (vec_idx == 8'd191) begin
                        if (cur_lane == lat_batch_m1) begin
                            cur_lane  <= 2'd0;
                            rn_w_base <= sel_w_addr(lat_mode, OFF16_NORM1, I8_NORM1, I4_NORM1, F32_NORM1);
                            rn_start  <= 1'b1;
                            state     <= S_NORM1;
                        end else begin
                            cur_lane <= cur_lane + 2'd1;
                            state    <= S_EMB_DISP;
                        end
                    end else begin
                        vec_idx         <= vec_idx + 8'd1;
                        prefix_rom_addr <= prefix_rom_addr + 11'd1;
                        state           <= S_PREF_RD;
                    end
                end

                // Per-lane RMSNorm 1 (x_b{lane} -> act192[lane])
                S_NORM1: begin
                    if (rn_done) begin
                        if (cur_lane == lat_batch_m1) begin
                            gv_batch_m1 <= lat_batch_m1;
                            gv_out_dim  <= 16'd192;
                            gv_in_dim   <= 11'd192;
                            gv_w_base   <= sel_w_addr(lat_mode, OFF16_Q, I8_Q, I4_Q, F32_Q);
                            gv_s_base   <= sel_s_addr(lat_mode, I8_QS, I4_QS);
                            gv_store_y  <= 1'b1;
                            gv_start    <= 1'b1;
                            state       <= S_Q_PROJ;
                        end else begin
                            cur_lane  <= cur_lane + 2'd1;
                            rn_w_base <= sel_w_addr(lat_mode, OFF16_NORM1, I8_NORM1, I4_NORM1, F32_NORM1);
                            rn_start  <= 1'b1;
                        end
                    end
                end

                // Batched Q, K, V projections (ALL B lanes in parallel — 1 SDRAM weight read!)
                S_Q_PROJ: begin
                    if (gv_done) begin
                        gv_batch_m1 <= lat_batch_m1;
                        gv_out_dim  <= 16'd96;
                        gv_in_dim   <= 11'd192;
                        gv_w_base   <= sel_w_addr(lat_mode, OFF16_K, I8_K, I4_K, F32_K);
                        gv_s_base   <= sel_s_addr(lat_mode, I8_KS, I4_KS);
                        gv_store_y  <= 1'b1;
                        gv_start    <= 1'b1;
                        state       <= S_K_PROJ;
                    end
                end

                S_K_PROJ: begin
                    if (gv_done) begin
                        gv_batch_m1 <= lat_batch_m1;
                        gv_out_dim  <= 16'd96;
                        gv_in_dim   <= 11'd192;
                        gv_w_base   <= sel_w_addr(lat_mode, OFF16_V, I8_V, I4_V, F32_V);
                        gv_s_base   <= sel_s_addr(lat_mode, I8_VS, I4_VS);
                        gv_store_y  <= 1'b1;
                        gv_start    <= 1'b1;
                        state       <= S_V_PROJ;
                    end
                end

                S_V_PROJ: begin
                    if (gv_done) begin
                        cur_lane <= 2'd0;
                        rp_heads <= 2'd2;
                        rp_start <= 1'b1;
                        state    <= S_ROPE_Q;
                    end
                end

                // Per-lane causal RoPE Q -> RoPE K -> Attention (cur_lane_pos = lat_pos + cur_lane)
                S_ROPE_Q: begin
                    if (rp_done) begin
                        rp_heads <= 2'd1;
                        rp_start <= 1'b1;
                        state    <= S_ROPE_K;
                    end
                end

                S_ROPE_K: begin
                    if (rp_done) begin
                        at_start <= 1'b1;
                        state    <= S_ATTN;
                    end
                end

                S_ATTN: begin
                    if (at_done) begin
                        if (cur_lane == lat_batch_m1) begin
                            gv_batch_m1 <= lat_batch_m1;
                            gv_out_dim  <= 16'd192;
                            gv_in_dim   <= 11'd192;
                            gv_w_base   <= sel_w_addr(lat_mode, OFF16_O, I8_O, I4_O, F32_O);
                            gv_s_base   <= sel_s_addr(lat_mode, I8_OS, I4_OS);
                            gv_store_y  <= 1'b1;
                            gv_start    <= 1'b1;
                            state       <= S_O_PROJ;
                        end else begin
                            cur_lane <= cur_lane + 2'd1;
                            rp_heads <= 2'd2;
                            rp_start <= 1'b1;
                            state    <= S_ROPE_Q;
                        end
                    end
                end

                // Batched O projection (ALL B lanes in parallel!)
                S_O_PROJ: begin
                    if (gv_done) begin
                        cur_lane <= 2'd0;
                        vec_idx  <= 8'd0;
                        state    <= S_RES1_RD;
                    end
                end

                S_RES1_RD: state <= S_RES1_WR;

                S_RES1_WR: begin
                    if (vec_idx == 8'd191) begin
                        if (cur_lane == lat_batch_m1) begin
                            cur_lane  <= 2'd0;
                            rn_w_base <= sel_w_addr(lat_mode, OFF16_NORM2, I8_NORM2, I4_NORM2, F32_NORM2);
                            rn_start  <= 1'b1;
                            state     <= S_NORM2;
                        end else begin
                            cur_lane <= cur_lane + 2'd1;
                            vec_idx  <= 8'd0;
                            state    <= S_RES1_RD;
                        end
                    end else begin
                        vec_idx <= vec_idx + 8'd1;
                        state   <= S_RES1_RD;
                    end
                end

                // Per-lane RMSNorm 2
                S_NORM2: begin
                    if (rn_done) begin
                        if (cur_lane == lat_batch_m1) begin
                            gv_batch_m1 <= lat_batch_m1;
                            gv_out_dim  <= 16'd1024;
                            gv_in_dim   <= 11'd192;
                            gv_w_base   <= sel_w_addr(lat_mode, OFF16_GATE, I8_GATE, I4_GATE, F32_GATE);
                            gv_s_base   <= sel_s_addr(lat_mode, I8_GATES, I4_GATES);
                            gv_store_y  <= 1'b1;
                            gv_start    <= 1'b1;
                            state       <= S_GATE_PROJ;
                        end else begin
                            cur_lane  <= cur_lane + 2'd1;
                            rn_w_base <= sel_w_addr(lat_mode, OFF16_NORM2, I8_NORM2, I4_NORM2, F32_NORM2);
                            rn_start  <= 1'b1;
                        end
                    end
                end

                // Batched Gate & Up MLP projections (ALL B lanes in parallel — 84% of core weights!)
                S_GATE_PROJ: begin
                    if (gv_done) begin
                        gv_batch_m1 <= lat_batch_m1;
                        gv_out_dim  <= 16'd1024;
                        gv_in_dim   <= 11'd192;
                        gv_w_base   <= sel_w_addr(lat_mode, OFF16_UP, I8_UP, I4_UP, F32_UP);
                        gv_s_base   <= sel_s_addr(lat_mode, I8_UPS, I4_UPS);
                        gv_store_y  <= 1'b1;
                        gv_start    <= 1'b1;
                        state       <= S_UP_PROJ;
                    end
                end

                S_UP_PROJ: begin
                    if (gv_done) begin
                        cur_lane <= 2'd0;
                        sw_start <= 1'b1;
                        state    <= S_SWIGLU;
                    end
                end

                // Per-lane SwiGLU
                S_SWIGLU: begin
                    if (sw_done) begin
                        if (cur_lane == lat_batch_m1) begin
                            gv_batch_m1 <= lat_batch_m1;
                            gv_out_dim  <= 16'd192;
                            gv_in_dim   <= 11'd1024;
                            gv_w_base   <= sel_w_addr(lat_mode, OFF16_DOWN, I8_DOWN, I4_DOWN, F32_DOWN);
                            gv_s_base   <= sel_s_addr(lat_mode, I8_DOWNS, I4_DOWNS);
                            gv_store_y  <= 1'b1;
                            gv_start    <= 1'b1;
                            state       <= S_DOWN_PROJ;
                        end else begin
                            cur_lane <= cur_lane + 2'd1;
                            sw_start <= 1'b1;
                        end
                    end
                end

                // Batched Down projection (ALL B lanes in parallel!)
                S_DOWN_PROJ: begin
                    if (gv_done) begin
                        cur_lane <= 2'd0;
                        vec_idx  <= 8'd0;
                        state    <= S_RES2_RD;
                    end
                end

                S_RES2_RD: state <= S_RES2_WR;

                S_RES2_WR: begin
                    if (vec_idx == 8'd191) begin
                        if (cur_lane == lat_batch_m1) begin
                            if (lat_skip_head) begin
                                pred_id <= 15'd0;
                                state   <= S_DONE;
                            end else begin
                                // Run Final Norm on LAST token of batch -> writes act192[0]!
                                cur_lane  <= lat_batch_m1;
                                rn_w_base <= sel_w_addr(lat_mode, OFF16_FNORM, I8_FNORM, I4_FNORM, F32_FNORM);
                                rn_start  <= 1'b1;
                                state     <= S_FNORM;
                            end
                        end else begin
                            cur_lane <= cur_lane + 2'd1;
                            vec_idx  <= 8'd0;
                            state    <= S_RES2_RD;
                        end
                    end else begin
                        vec_idx <= vec_idx + 8'd1;
                        state   <= S_RES2_RD;
                    end
                end

                S_FNORM: begin
                    if (rn_done) begin
                        gv_batch_m1 <= 2'd0; // LM_HEAD runs B=1 on last token (200 MB/s!)
                        gv_in_dim   <= 11'd192;
                        if (lat_head_full) begin
                            gv_out_dim <= 16'd32000;
                            gv_w_base  <= BASE_FULL_HEAD;
                            gv_s_base  <= (lat_mode == 3'd2) ? (BASE_FULL_HEAD + FULL_I8_SCALE_OFF) :
                                          (lat_mode == 3'd3) ? (BASE_FULL_HEAD + FULL_I4_SCALE_OFF) :
                                          25'd0;
                            gv_store_y <= 1'b0;
                        end else begin
                            gv_out_dim <= 16'd22;
                            gv_w_base  <= sel_w_addr(lat_mode, OFF16_HEAD, I8_HEAD, I4_HEAD, F32_HEAD);
                            gv_s_base  <= sel_s_addr(lat_mode, I8_HEADS, I4_HEADS);
                            gv_store_y <= 1'b1;
                        end
                        gv_start <= 1'b1;
                        state    <= S_LM_HEAD;
                    end
                end

                S_LM_HEAD: begin
                    if (gv_done) begin
                        pred_id <= gv_argmax_idx;
                        state   <= S_DONE;
                    end
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
