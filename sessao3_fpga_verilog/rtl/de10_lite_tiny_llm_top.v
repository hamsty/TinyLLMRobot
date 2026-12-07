// ============================================================================
// de10_lite_tiny_llm_top.v (v3) - Terasic DE10-Lite Ultra-Fast v3 Top
// Autonomous Tiny-LLM (6 Precisions x Full/Pruned) with Optimizations A + B + C:
//   - Optimization A: On-chip M9K scale prefetch + continuous matrix bursts
//   - Optimization B: 100 MHz SDRAM (PLL 200 MB/s) -> 32-bit/cyc -> 2x wide MACs
//   - Optimization C: Batched Prefill (B = 1..4 parallel token lanes, GEMM!)
//   - Hardware Panic Button KEY[1] (PIN_A7): immediate abort + LED/HEX alarm + host abort pkt
//
// Direct UART Binary Protocol v3 (8N1, 2000000 baud + 64-byte register RX FIFO):
//   GPIO[0] (PIN_V10) = UART_TX | GPIO[1] (PIN_W10) = UART_RX
//   flags byte = {3'b0, head_full[4], skip_lm_head[3], prec_mode[2:0]}
//   0x01 PING         : [A5 01] -> [5A 01 init_done {panic,4'b0,SW[2:0]} 0x03]
//   0x02 SDRAM_WRITE  : [A5 02 a3 a2 a1 a0 len_hi len_lo (lo hi)*len] -> [5A 02 00]
//   0x03 SDRAM_READ   : [A5 03 a3 a2 a1 a0] -> [5A 03 lo hi]
//   0x04 STEP_EMBED   : [A5 04 flags pos (lo hi)*192] -> [5A 04 pred_lo pred_hi c0 c1 c2 c3]
//   0x05 STEP_TOKEN   : [A5 05 flags pos tok_lo tok_hi] -> [5A 05 pred_lo pred_hi c0 c1 c2 c3]
//   0x06 SET_DISPLAY  : [A5 06 action_code] -> [5A 06 action_code]
//   0x07 READ_LOGITS  : [A5 07] -> [5A 07 (lo hi)*22]
//   0x08 STEP_PREFIX  : [A5 08 flags pos slot] -> [5A 08 pred_lo pred_hi c0 c1 c2 c3]
//   0x09 STEP_BATCH   : [A5 09 flags start_pos batch_n (src payload)*batch_n]
//                       where src=0: 384B embed | src=1: tok_lo tok_hi | src=2: slot
//                       -> [5A 09 pred_lo pred_hi c0 c1 c2 c3] (or [5A FF 00..00] on PANIC!)
// ============================================================================
module de10_lite_tiny_llm_top #(
    parameter integer CLK_FREQ       = 50000000,
    parameter integer BAUD_RATE      = 2000000,
    parameter integer INIT_WAIT_CLKS = 20000,
    parameter RSQRT_LUT_FILE         = "luts/rsqrt_lut.mem",
    parameter ROPE_COS_LUT_FILE      = "luts/rope_cos_lut.mem",
    parameter ROPE_SIN_LUT_FILE      = "luts/rope_sin_lut.mem",
    parameter EXP_LUT_FILE           = "luts/exp_lut.mem",
    parameter SILU_LUT_FILE          = "luts/silu_lut.mem",
    parameter PREFIX_ROM_FILE        = "luts/prefix_rom.mem"
) (
    input  wire        MAX10_CLK1_50,
    input  wire [1:0]  KEY,        // KEY[0] = Reset (active-low), KEY[1] = PANIC STOP (active-low!)
    input  wire [9:0]  SW,         // SW[2:0] = precision label when idle

    output wire [9:0]  LEDR,
    output wire [7:0]  HEX0,
    output wire [7:0]  HEX1,
    output wire [7:0]  HEX2,
    output wire [7:0]  HEX3,
    output wire [7:0]  HEX4,
    output wire [7:0]  HEX5,

    output wire        UART_TX,
    input  wire        UART_RX,

    output wire [12:0] DRAM_ADDR,
    output wire [1:0]  DRAM_BA,
    output wire        DRAM_CAS_N,
    output wire        DRAM_CKE,
    output wire        DRAM_CLK,
    output wire        DRAM_CS_N,
    inout  wire [15:0] DRAM_DQ,
    output wire        DRAM_LDQM,
    output wire        DRAM_RAS_N,
    output wire        DRAM_UDQM,
    output wire        DRAM_WE_N
);
    // ------------------------------------------------------------------------
    // Hardware ALTPLL (50 MHz Core, 100 MHz SDRAM, 100 MHz -60° DRAM_CLK)
    // ------------------------------------------------------------------------
    wire clk;        // 50 MHz core clock (PLL c0)
    wire clk_sdram;  // 100 MHz SDRAM controller clock (PLL c1)
    wire pll_locked;

    pll_sys_adc u_pll (
        .inclk_50  (MAX10_CLK1_50),
        .areset    (!KEY[0]),
        .clk_core  (clk),
        .clk_sdram (clk_sdram),
        .dram_clk  (DRAM_CLK),
        .locked    (pll_locked)
    );

    // Hold system cleanly in reset until KEY[0] released AND PLL locked
    wire rst_n = KEY[0] & pll_locked;

    // ------------------------------------------------------------------------
    // Hardware Panic Button KEY[1] (Active-Low -> Latched Emergency Stop!)
    // Cleared only by KEY[0] hard reset.
    // ------------------------------------------------------------------------
    reg        key1_s1, key1_s2;
    reg        panic_latched;
    reg [24:0] blink_cnt;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            key1_s1       <= 1'b1;
            key1_s2       <= 1'b1;
            panic_latched <= 1'b0;
            blink_cnt     <= 25'd0;
        end else begin
            key1_s1   <= KEY[1];
            key1_s2   <= key1_s1;
            blink_cnt <= blink_cnt + 25'd1;
            if (!key1_s2) begin
                panic_latched <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------------
    // UART Transceiver (2000000 bps = 50 MHz / 25 exact!) + 64-Byte Register RX FIFO
    // ------------------------------------------------------------------------
    wire [7:0] raw_rx_data;
    wire       raw_rx_valid;
    reg        tx_start;
    reg  [7:0] tx_data;
    wire       tx_busy;

    uart_rx #(.CLK_FREQ(CLK_FREQ), .BAUD_RATE(BAUD_RATE)) u_uart_rx (
        .clk      (clk),
        .rst_n    (rst_n),
        .rx       (UART_RX),
        .rx_data  (raw_rx_data),
        .rx_valid (raw_rx_valid)
    );

    uart_tx #(.CLK_FREQ(CLK_FREQ), .BAUD_RATE(BAUD_RATE)) u_uart_tx (
        .clk      (clk),
        .rst_n    (rst_n),
        .tx_start (tx_start),
        .tx_data  (tx_data),
        .tx       (UART_TX),
        .tx_busy  (tx_busy)
    );

    (* ramstyle = "logic" *) reg [7:0] rx_fifo [0:63];
    reg [5:0] fifo_wr_ptr;
    reg [5:0] fifo_rd_ptr;
    reg [6:0] fifo_count;

    wire       fifo_empty = (fifo_count == 7'd0);
    wire       fifo_full  = (fifo_count == 7'd64);
    wire [7:0] rx_data    = rx_fifo[fifo_rd_ptr];
    wire       rx_valid   = !fifo_empty;
    reg        rx_pop;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fifo_wr_ptr <= 6'd0;
            fifo_rd_ptr <= 6'd0;
            fifo_count  <= 7'd0;
        end else begin
            if (raw_rx_valid && !fifo_full) begin
                rx_fifo[fifo_wr_ptr] <= raw_rx_data;
                fifo_wr_ptr          <= fifo_wr_ptr + 6'd1;
            end
            if (rx_pop && !fifo_empty) begin
                fifo_rd_ptr <= fifo_rd_ptr + 6'd1;
            end
            case ({(raw_rx_valid && !fifo_full), (rx_pop && !fifo_empty)})
                2'b10:   fifo_count <= fifo_count + 7'd1;
                2'b01:   fifo_count <= fifo_count - 7'd1;
                default: ;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // 100 MHz 32-Bit Burst SDRAM Controller + Host/Core Arbiter
    // ------------------------------------------------------------------------
    reg         host_sdram_req;
    reg         host_sdram_we;
    reg  [24:0] host_sdram_addr;
    reg  [15:0] host_sdram_wdata;

    wire        core_sdram_req;
    wire [24:0] core_sdram_addr;
    wire [23:0] core_sdram_blen32;
    wire        core_sdram_rdy;

    reg         core_busy;
    wire        sdram_req_valid   = core_busy ? core_sdram_req    : host_sdram_req;
    wire        sdram_req_we      = core_busy ? 1'b0              : host_sdram_we;
    wire        sdram_req_burst32 = core_busy ? 1'b1              : 1'b0;
    wire [24:0] sdram_req_addr    = core_busy ? core_sdram_addr   : host_sdram_addr;
    wire [15:0] sdram_req_wdata   = core_busy ? 16'd0             : host_sdram_wdata;
    wire [23:0] sdram_req_blen32  = core_busy ? core_sdram_blen32 : 24'd1;

    wire        sdram_req_ready;
    wire        single_rsp_valid;
    wire [15:0] single_rsp_rdata;
    wire        burst_rsp_valid;
    wire [31:0] burst_rsp_rdata;
    wire        burst_rsp_last;
    wire        sdram_init_done;

    sdram_ctrl_100m #(
        .INIT_WAIT_CLKS(INIT_WAIT_CLKS),
        .REF_INTERVAL  (740)
    ) u_sdram (
        .clk_core         (clk),
        .clk_sdram        (clk_sdram),
        .rst_n            (rst_n),
        .abort            (panic_latched),
        .req_valid        (sdram_req_valid),
        .req_we           (sdram_req_we),
        .req_is_burst32   (sdram_req_burst32),
        .req_addr         (sdram_req_addr),
        .req_wdata        (sdram_req_wdata),
        .req_burst_len32  (sdram_req_blen32),
        .req_ready        (sdram_req_ready),
        .single_rsp_valid (single_rsp_valid),
        .single_rsp_rdata (single_rsp_rdata),
        .burst_rsp_valid  (burst_rsp_valid),
        .burst_rsp_rdata  (burst_rsp_rdata),
        .burst_rsp_last   (burst_rsp_last),
        .burst_rsp_ready  (core_sdram_rdy),
        .init_done        (sdram_init_done),
        .dram_addr        (DRAM_ADDR),
        .dram_ba          (DRAM_BA),
        .dram_cas_n       (DRAM_CAS_N),
        .dram_cke         (DRAM_CKE),
        .dram_cs_n        (DRAM_CS_N),
        .dram_dq          (DRAM_DQ),
        .dram_ldqm        (DRAM_LDQM),
        .dram_ras_n       (DRAM_RAS_N),
        .dram_udqm        (DRAM_UDQM),
        .dram_we_n        (DRAM_WE_N)
    );

    // ------------------------------------------------------------------------
    // Autonomous Tiny-LLM v3 Core (A + B + C)
    // ------------------------------------------------------------------------
    reg                core_start;
    reg  [2:0]         core_prec_mode;
    reg                core_head_full;
    reg                core_skip_head;
    reg  [1:0]         core_batch_m1;
    reg  [6:0]         core_pos;
    reg  [1:0]         core_esrc [0:3];
    reg  [14:0]        core_tid  [0:3];
    wire               core_done;
    wire [14:0]        core_pred_id;
    wire [31:0]        core_cycle_count;

    reg                host_x_wr_en;
    reg  [1:0]         host_x_wr_lane;
    reg  [7:0]         host_x_wr_addr;
    reg  signed [15:0] host_x_wr_data;
    reg  [4:0]         host_logit_rd_addr;
    wire signed [15:0] host_logit_rd_data;

    tiny_llm_core #(
        .RSQRT_LUT_FILE   (RSQRT_LUT_FILE),
        .ROPE_COS_LUT_FILE(ROPE_COS_LUT_FILE),
        .ROPE_SIN_LUT_FILE(ROPE_SIN_LUT_FILE),
        .EXP_LUT_FILE     (EXP_LUT_FILE),
        .SILU_LUT_FILE    (SILU_LUT_FILE),
        .PREFIX_ROM_FILE  (PREFIX_ROM_FILE)
    ) u_core (
        .clk                (clk),
        .rst_n              (rst_n),
        .abort              (panic_latched),
        .start              (core_start),
        .prec_mode          (core_prec_mode),
        .head_full          (core_head_full),
        .skip_lm_head       (core_skip_head),
        .batch_m1           (core_batch_m1),
        .pos                (core_pos),
        .embed_src0         (core_esrc[0]),
        .embed_src1         (core_esrc[1]),
        .embed_src2         (core_esrc[2]),
        .embed_src3         (core_esrc[3]),
        .token_id0          (core_tid[0]),
        .token_id1          (core_tid[1]),
        .token_id2          (core_tid[2]),
        .token_id3          (core_tid[3]),
        .done               (core_done),
        .pred_id            (core_pred_id),
        .cycle_count        (core_cycle_count),
        .host_x_wr_en       (host_x_wr_en),
        .host_x_wr_lane     (host_x_wr_lane),
        .host_x_wr_addr     (host_x_wr_addr),
        .host_x_wr_data     (host_x_wr_data),
        .host_logit_rd_addr (host_logit_rd_addr),
        .host_logit_rd_data (host_logit_rd_data),
        .sdram_req_valid    (core_sdram_req),
        .sdram_req_addr     (core_sdram_addr),
        .sdram_req_blen32   (core_sdram_blen32),
        .sdram_req_ready    (sdram_req_ready),
        .sdram_rsp_rdata32  (burst_rsp_rdata),
        .sdram_rsp_valid    (burst_rsp_valid),
        .sdram_rsp_last     (burst_rsp_last),
        .sdram_rsp_ready    (core_sdram_rdy)
    );

    // ------------------------------------------------------------------------
    // Direct Binary UART Protocol v3 FSM (with STEP_BATCH 0x09 & PANIC 0xFF!)
    // ------------------------------------------------------------------------
    localparam [7:0] SYNC_RX = 8'hA5;
    localparam [7:0] SYNC_TX = 8'h5A;

    localparam [7:0] OP_PING        = 8'h01;
    localparam [7:0] OP_SDRAM_WR    = 8'h02;
    localparam [7:0] OP_SDRAM_RD    = 8'h03;
    localparam [7:0] OP_STEP_EMBED  = 8'h04;
    localparam [7:0] OP_STEP_TOKEN  = 8'h05;
    localparam [7:0] OP_SET_DISPLAY = 8'h06;
    localparam [7:0] OP_READ_LOGITS = 8'h07;
    localparam [7:0] OP_STEP_PREFIX = 8'h08;
    localparam [7:0] OP_STEP_BATCH  = 8'h09;
    localparam [7:0] OP_PANIC_ABORT = 8'hFF;

    localparam [4:0] U_SYNC          = 5'd0;
    localparam [4:0] U_GET_OP        = 5'd1;
    localparam [4:0] U_HDR           = 5'd2;
    localparam [4:0] U_WR_LO         = 5'd3;
    localparam [4:0] U_WR_HI         = 5'd4;
    localparam [4:0] U_WR_SDRAM_REQ  = 5'd5;
    localparam [4:0] U_WR_SDRAM_WAIT = 5'd6;
    localparam [4:0] U_RD_SDRAM_REQ  = 5'd7;
    localparam [4:0] U_RD_SDRAM_WAIT = 5'd8;
    localparam [4:0] U_EMB_LO        = 5'd9;
    localparam [4:0] U_EMB_HI        = 5'd10;
    localparam [4:0] U_BATCH_SRC     = 5'd11;
    localparam [4:0] U_BATCH_TOK_LO  = 5'd12;
    localparam [4:0] U_BATCH_TOK_HI  = 5'd13;
    localparam [4:0] U_BATCH_SLOT    = 5'd14;
    localparam [4:0] U_CORE_WAIT     = 5'd15;
    localparam [4:0] U_TX_SEND       = 5'd16;
    localparam [4:0] U_TX_WAIT       = 5'd17;
    localparam [4:0] U_LOGIT_RD      = 5'd18;
    localparam [4:0] U_LOGIT_TX_LO   = 5'd19;
    localparam [4:0] U_LOGIT_TX_HI   = 5'd20;

    reg [4:0]  u_state;
    reg [7:0]  u_opcode;
    reg [2:0]  hdr_idx;
    reg [2:0]  hdr_len;
    reg [7:0]  hdr_buf [0:5];
    reg [15:0] word_cnt;
    reg [15:0] word_total;
    reg [7:0]  byte_lo;
    reg [1:0]  batch_lane_idx;
    reg        in_batch_rx;

    reg [7:0]  tx_buf [0:7];
    reg [3:0]  tx_len;
    reg [3:0]  tx_idx;
    reg        tx_then_logits;
    reg [4:0]  logit_idx;

    reg [2:0]  action_code;
    reg        rx_toggle;

    // Combinational FIFO pop whenever the current state consumes rx_data
    always @(*) begin
        rx_pop = 1'b0;
        if (rx_valid) begin
            case (u_state)
                U_SYNC, U_GET_OP, U_HDR, U_WR_LO, U_WR_HI, U_EMB_LO, U_EMB_HI,
                U_BATCH_SRC, U_BATCH_TOK_LO, U_BATCH_TOK_HI, U_BATCH_SLOT:
                    rx_pop = 1'b1;
                default:
                    rx_pop = 1'b0;
            endcase
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            u_state            <= U_SYNC;
            u_opcode           <= 8'd0;
            hdr_idx            <= 3'd0;
            hdr_len            <= 3'd0;
            word_cnt           <= 16'd0;
            word_total         <= 16'd0;
            byte_lo            <= 8'd0;
            batch_lane_idx     <= 2'd0;
            in_batch_rx        <= 1'b0;
            tx_start           <= 1'b0;
            tx_data            <= 8'd0;
            tx_len             <= 4'd0;
            tx_idx             <= 4'd0;
            tx_then_logits     <= 1'b0;
            logit_idx          <= 5'd0;
            host_sdram_req     <= 1'b0;
            host_sdram_we      <= 1'b0;
            host_sdram_addr    <= 25'd0;
            host_sdram_wdata   <= 16'd0;
            core_busy          <= 1'b0;
            core_start         <= 1'b0;
            core_prec_mode     <= 3'd0;
            core_head_full     <= 1'b0;
            core_skip_head     <= 1'b0;
            core_batch_m1      <= 2'd0;
            core_pos           <= 7'd0;
            core_esrc[0]       <= 2'd0; core_esrc[1] <= 2'd0; core_esrc[2] <= 2'd0; core_esrc[3] <= 2'd0;
            core_tid[0]        <= 15'd0; core_tid[1] <= 15'd0; core_tid[2] <= 15'd0; core_tid[3] <= 15'd0;
            host_x_wr_en       <= 1'b0;
            host_x_wr_lane     <= 2'd0;
            host_x_wr_addr     <= 8'd0;
            host_x_wr_data     <= 16'sd0;
            host_logit_rd_addr <= 5'd0;
            action_code        <= 3'd0;
            rx_toggle          <= 1'b0;
        end else begin
            tx_start       <= 1'b0;
            host_sdram_req <= 1'b0;
            core_start     <= 1'b0;
            host_x_wr_en   <= 1'b0;

            if (raw_rx_valid) begin
                rx_toggle <= ~rx_toggle;
            end

            case (u_state)
                U_SYNC: begin
                    tx_then_logits <= 1'b0;
                    in_batch_rx    <= 1'b0;
                    if (rx_valid && rx_data == SYNC_RX) begin
                        u_state <= U_GET_OP;
                    end
                end

                U_GET_OP: begin
                    if (rx_valid) begin
                        u_opcode <= rx_data;
                        hdr_idx  <= 3'd0;
                        case (rx_data)
                            OP_PING: begin
                                // 5-byte v3 PING reply with panic bit
                                tx_buf[0] <= SYNC_TX;
                                tx_buf[1] <= OP_PING;
                                tx_buf[2] <= {7'd0, sdram_init_done};
                                tx_buf[3] <= {panic_latched, 4'd0, SW[2:0]};
                                tx_buf[4] <= 8'h03; // Protocol v3
                                tx_len    <= 4'd5;
                                tx_idx    <= 4'd0;
                                u_state   <= U_TX_SEND;
                            end
                            OP_SDRAM_WR: begin
                                hdr_len <= 3'd6;
                                u_state <= U_HDR;
                            end
                            OP_SDRAM_RD: begin
                                hdr_len <= 3'd4;
                                u_state <= U_HDR;
                            end
                            OP_STEP_EMBED: begin
                                hdr_len <= 3'd2;
                                u_state <= U_HDR;
                            end
                            OP_STEP_TOKEN: begin
                                hdr_len <= 3'd4;
                                u_state <= U_HDR;
                            end
                            OP_SET_DISPLAY: begin
                                hdr_len <= 3'd1;
                                u_state <= U_HDR;
                            end
                            OP_READ_LOGITS: begin
                                tx_buf[0]      <= SYNC_TX;
                                tx_buf[1]      <= OP_READ_LOGITS;
                                tx_len         <= 4'd2;
                                tx_idx         <= 4'd0;
                                tx_then_logits <= 1'b1;
                                logit_idx      <= 5'd0;
                                u_state        <= U_TX_SEND;
                            end
                            OP_STEP_PREFIX: begin
                                hdr_len <= 3'd3;
                                u_state <= U_HDR;
                            end
                            OP_STEP_BATCH: begin
                                hdr_len <= 3'd3; // flags, start_pos, batch_n (1..4)
                                u_state <= U_HDR;
                            end
                            default: u_state <= U_SYNC;
                        endcase
                    end
                end

                U_HDR: begin
                    if (rx_valid) begin
                        hdr_buf[hdr_idx] <= rx_data;
                        if (hdr_idx + 3'd1 >= hdr_len) begin
                            case (u_opcode)
                                OP_SDRAM_WR: begin
                                    host_sdram_addr <= {hdr_buf[0][0], hdr_buf[1], hdr_buf[2], hdr_buf[3]};
                                    word_total      <= {hdr_buf[4], rx_data};
                                    word_cnt        <= 16'd0;
                                    if (panic_latched || {hdr_buf[4], rx_data} == 16'd0) begin
                                        tx_buf[0] <= SYNC_TX;
                                        tx_buf[1] <= panic_latched ? OP_PANIC_ABORT : OP_SDRAM_WR;
                                        tx_buf[2] <= panic_latched ? 8'hFF : 8'h00;
                                        tx_len    <= 4'd3;
                                        tx_idx    <= 4'd0;
                                        u_state   <= U_TX_SEND;
                                    end else begin
                                        u_state <= U_WR_LO;
                                    end
                                end
                                OP_SDRAM_RD: begin
                                    host_sdram_addr <= {hdr_buf[0][0], hdr_buf[1], hdr_buf[2], rx_data};
                                    if (panic_latched) begin
                                        tx_buf[0] <= SYNC_TX;
                                        tx_buf[1] <= OP_PANIC_ABORT;
                                        tx_buf[2] <= 8'h00;
                                        tx_buf[3] <= 8'h00;
                                        tx_len    <= 4'd4;
                                        tx_idx    <= 4'd0;
                                        u_state   <= U_TX_SEND;
                                    end else begin
                                        u_state <= U_RD_SDRAM_REQ;
                                    end
                                end
                                OP_STEP_EMBED: begin
                                    core_prec_mode <= hdr_buf[0][2:0];
                                    core_skip_head <= hdr_buf[0][3];
                                    core_head_full <= hdr_buf[0][4];
                                    core_batch_m1  <= 2'd0;
                                    core_pos       <= rx_data[6:0];
                                    core_esrc[0]   <= 2'd0;
                                    batch_lane_idx <= 2'd0;
                                    in_batch_rx    <= 1'b0;
                                    word_cnt       <= 16'd0;
                                    u_state        <= U_EMB_LO;
                                end
                                OP_STEP_TOKEN: begin
                                    core_prec_mode <= hdr_buf[0][2:0];
                                    core_skip_head <= hdr_buf[0][3];
                                    core_head_full <= hdr_buf[0][4];
                                    core_batch_m1  <= 2'd0;
                                    core_pos       <= hdr_buf[1][6:0];
                                    core_tid[0]    <= {rx_data[6:0], hdr_buf[2]};
                                    core_esrc[0]   <= 2'd1;
                                    core_busy      <= 1'b1;
                                    core_start     <= !panic_latched;
                                    u_state        <= U_CORE_WAIT;
                                end
                                OP_STEP_PREFIX: begin
                                    core_prec_mode <= hdr_buf[0][2:0];
                                    core_skip_head <= hdr_buf[0][3];
                                    core_head_full <= hdr_buf[0][4];
                                    core_batch_m1  <= 2'd0;
                                    core_pos       <= hdr_buf[1][6:0];
                                    core_tid[0]    <= {12'd0, rx_data[2:0]};
                                    core_esrc[0]   <= 2'd2;
                                    core_busy      <= 1'b1;
                                    core_start     <= !panic_latched;
                                    u_state        <= U_CORE_WAIT;
                                end
                                OP_STEP_BATCH: begin
                                    core_prec_mode <= hdr_buf[0][2:0];
                                    core_skip_head <= hdr_buf[0][3];
                                    core_head_full <= hdr_buf[0][4];
                                    core_pos       <= hdr_buf[1][6:0];
                                    core_batch_m1  <= (rx_data >= 8'd4) ? 2'd3 :
                                                      (rx_data <= 8'd1) ? 2'd0 : (rx_data[1:0] - 2'd1);
                                    batch_lane_idx <= 2'd0;
                                    in_batch_rx    <= 1'b1;
                                    u_state        <= U_BATCH_SRC;
                                end
                                OP_SET_DISPLAY: begin
                                    action_code <= rx_data[2:0];
                                    tx_buf[0]   <= SYNC_TX;
                                    tx_buf[1]   <= OP_SET_DISPLAY;
                                    tx_buf[2]   <= rx_data;
                                    tx_len      <= 4'd3;
                                    tx_idx      <= 4'd0;
                                    u_state     <= U_TX_SEND;
                                end
                                default: u_state <= U_SYNC;
                            endcase
                        end else begin
                            hdr_idx <= hdr_idx + 3'd1;
                        end
                    end
                end

                // --- Batched Prefill Descriptor Receiver (OP_STEP_BATCH = 0x09) ---
                U_BATCH_SRC: begin
                    if (rx_valid) begin
                        core_esrc[batch_lane_idx] <= rx_data[1:0];
                        if (rx_data[1:0] == 2'd0) begin
                            word_cnt <= 16'd0;
                            u_state  <= U_EMB_LO;
                        end else if (rx_data[1:0] == 2'd1) begin
                            u_state  <= U_BATCH_TOK_LO;
                        end else begin
                            u_state  <= U_BATCH_SLOT;
                        end
                    end
                end

                U_BATCH_TOK_LO: begin
                    if (rx_valid) begin
                        byte_lo <= rx_data;
                        u_state <= U_BATCH_TOK_HI;
                    end
                end

                U_BATCH_TOK_HI: begin
                    if (rx_valid) begin
                        core_tid[batch_lane_idx] <= {rx_data[6:0], byte_lo};
                        if (batch_lane_idx == core_batch_m1) begin
                            core_busy  <= 1'b1;
                            core_start <= !panic_latched;
                            u_state    <= U_CORE_WAIT;
                        end else begin
                            batch_lane_idx <= batch_lane_idx + 2'd1;
                            u_state        <= U_BATCH_SRC;
                        end
                    end
                end

                U_BATCH_SLOT: begin
                    if (rx_valid) begin
                        core_tid[batch_lane_idx] <= {12'd0, rx_data[2:0]};
                        if (batch_lane_idx == core_batch_m1) begin
                            core_busy  <= 1'b1;
                            core_start <= !panic_latched;
                            u_state    <= U_CORE_WAIT;
                        end else begin
                            batch_lane_idx <= batch_lane_idx + 2'd1;
                            u_state        <= U_BATCH_SRC;
                        end
                    end
                end

                // --- Single-Word SDRAM Write Loop ---
                U_WR_LO: begin
                    if (rx_valid) begin
                        byte_lo <= rx_data;
                        u_state <= U_WR_HI;
                    end
                end

                U_WR_HI: begin
                    if (rx_valid) begin
                        host_sdram_wdata <= {rx_data, byte_lo};
                        u_state          <= U_WR_SDRAM_REQ;
                    end
                end

                U_WR_SDRAM_REQ: begin
                    if (panic_latched) begin
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= OP_PANIC_ABORT;
                        tx_buf[2] <= 8'hFF;
                        tx_len    <= 4'd3;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end else if (sdram_req_ready) begin
                        host_sdram_req <= 1'b1;
                        host_sdram_we  <= 1'b1;
                        u_state        <= U_WR_SDRAM_WAIT;
                    end
                end

                U_WR_SDRAM_WAIT: begin
                    if (panic_latched) begin
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= OP_PANIC_ABORT;
                        tx_buf[2] <= 8'hFF;
                        tx_len    <= 4'd3;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end else if (single_rsp_valid) begin
                        host_sdram_addr <= host_sdram_addr + 25'd1;
                        if (word_cnt + 16'd1 >= word_total) begin
                            tx_buf[0] <= SYNC_TX;
                            tx_buf[1] <= OP_SDRAM_WR;
                            tx_buf[2] <= 8'h00;
                            tx_len    <= 4'd3;
                            tx_idx    <= 4'd0;
                            u_state   <= U_TX_SEND;
                        end else begin
                            word_cnt <= word_cnt + 16'd1;
                            u_state  <= U_WR_LO;
                        end
                    end
                end

                // --- Single-Word SDRAM Read ---
                U_RD_SDRAM_REQ: begin
                    if (panic_latched) begin
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= OP_PANIC_ABORT;
                        tx_buf[2] <= 8'h00;
                        tx_buf[3] <= 8'h00;
                        tx_len    <= 4'd4;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end else if (sdram_req_ready) begin
                        host_sdram_req <= 1'b1;
                        host_sdram_we  <= 1'b0;
                        u_state        <= U_RD_SDRAM_WAIT;
                    end
                end

                U_RD_SDRAM_WAIT: begin
                    if (panic_latched) begin
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= OP_PANIC_ABORT;
                        tx_buf[2] <= 8'h00;
                        tx_buf[3] <= 8'h00;
                        tx_len    <= 4'd4;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end else if (single_rsp_valid) begin
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= OP_SDRAM_RD;
                        tx_buf[2] <= single_rsp_rdata[7:0];
                        tx_buf[3] <= single_rsp_rdata[15:8];
                        tx_len    <= 4'd4;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end
                end

                // --- Receive 192 Q8.8 Embeddings for STEP_EMBED or STEP_BATCH lane ---
                U_EMB_LO: begin
                    if (rx_valid) begin
                        byte_lo <= rx_data;
                        u_state <= U_EMB_HI;
                    end
                end

                U_EMB_HI: begin
                    if (rx_valid) begin
                        host_x_wr_en   <= 1'b1;
                        host_x_wr_lane <= batch_lane_idx;
                        host_x_wr_addr <= word_cnt[7:0];
                        host_x_wr_data <= $signed({rx_data, byte_lo});
                        if (word_cnt == 16'd191) begin
                            if (in_batch_rx && (batch_lane_idx < core_batch_m1)) begin
                                batch_lane_idx <= batch_lane_idx + 2'd1;
                                u_state        <= U_BATCH_SRC;
                            end else begin
                                core_busy  <= 1'b1;
                                core_start <= !panic_latched;
                                u_state    <= U_CORE_WAIT;
                            end
                        end else begin
                            word_cnt <= word_cnt + 16'd1;
                            u_state  <= U_EMB_LO;
                        end
                    end
                end

                // --- Wait for Core OR Immediate Hardware Panic Abort! ---
                U_CORE_WAIT: begin
                    if (panic_latched) begin
                        core_busy <= 1'b0;
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= OP_PANIC_ABORT;
                        tx_buf[2] <= 8'h00;
                        tx_buf[3] <= 8'h00;
                        tx_buf[4] <= 8'h00;
                        tx_buf[5] <= 8'h00;
                        tx_buf[6] <= 8'h00;
                        tx_buf[7] <= 8'h00;
                        tx_len    <= 4'd8;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end else if (core_done) begin
                        core_busy <= 1'b0;
                        tx_buf[0] <= SYNC_TX;
                        tx_buf[1] <= u_opcode;
                        tx_buf[2] <= core_pred_id[7:0];
                        tx_buf[3] <= {1'b0, core_pred_id[14:8]};
                        tx_buf[4] <= core_cycle_count[7:0];
                        tx_buf[5] <= core_cycle_count[15:8];
                        tx_buf[6] <= core_cycle_count[23:16];
                        tx_buf[7] <= core_cycle_count[31:24];
                        tx_len    <= 4'd8;
                        tx_idx    <= 4'd0;
                        u_state   <= U_TX_SEND;
                    end
                end

                // --- UART Reply Serializer ---
                U_TX_SEND: begin
                    if (!tx_busy && !tx_start) begin
                        tx_data  <= tx_buf[tx_idx];
                        tx_start <= 1'b1;
                        u_state  <= U_TX_WAIT;
                    end
                end

                U_TX_WAIT: begin
                    if (!tx_busy && !tx_start) begin
                        if (tx_idx + 4'd1 >= tx_len) begin
                            if (tx_then_logits) begin
                                host_logit_rd_addr <= 5'd0;
                                u_state            <= U_LOGIT_RD;
                            end else begin
                                u_state <= U_SYNC;
                            end
                        end else begin
                            tx_idx  <= tx_idx + 4'd1;
                            u_state <= U_TX_SEND;
                        end
                    end
                end

                // --- Stream 22 int16 Pruned Logits (44 bytes LE) ---
                U_LOGIT_RD: u_state <= U_LOGIT_TX_LO;

                U_LOGIT_TX_LO: begin
                    if (!tx_busy && !tx_start) begin
                        tx_data  <= host_logit_rd_data[7:0];
                        tx_start <= 1'b1;
                        u_state  <= U_LOGIT_TX_HI;
                    end
                end

                U_LOGIT_TX_HI: begin
                    if (!tx_busy && !tx_start) begin
                        tx_data  <= host_logit_rd_data[15:8];
                        tx_start <= 1'b1;
                        if (logit_idx == 5'd21) begin
                            tx_then_logits <= 1'b0;
                            tx_idx         <= 4'd0;
                            tx_len         <= 4'd1;
                            u_state        <= U_TX_WAIT;
                        end else begin
                            logit_idx          <= logit_idx + 5'd1;
                            host_logit_rd_addr <= logit_idx + 5'd1;
                            u_state            <= U_LOGIT_RD;
                        end
                    end
                end

                default: u_state <= U_SYNC;
            endcase
        end
    end

    // ------------------------------------------------------------------------
    // LEDs & Action / Precision / Panic 7-Segment Display
    // ------------------------------------------------------------------------
    assign LEDR = panic_latched ? {10{blink_cnt[23]}} : {
        action_code,
        core_prec_mode,
        core_head_full,
        rx_toggle,
        core_busy,
        sdram_init_done
    };

    seven_seg_cmd u_hex (
        .action_code (action_code),
        .prec_mode   (core_busy ? core_prec_mode : SW[2:0]),
        .panic       (panic_latched),
        .blink_phase (blink_cnt[24]),
        .hex5        (HEX5),
        .hex4        (HEX4),
        .hex3        (HEX3),
        .hex2        (HEX2),
        .hex1        (HEX1),
        .hex0        (HEX0)
    );
endmodule
