// ============================================================================
// tb_tiny_llm_core.v (v2) - End-to-End 6-Precision Burst SDRAM RTL Testbench
// ============================================================================
`timescale 1ns/1ps

module tb_tiny_llm_core;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    always #10 clk = ~clk; // 50 MHz

    reg                core_start = 1'b0;
    reg  [2:0]         prec_mode  = 3'd0;
    reg  [6:0]         pos        = 7'd0;
    reg                skip_head  = 1'b0;
    wire               core_done;
    wire [14:0]        pred_id;
    wire [31:0]        cycle_count;

    reg                host_x_wr_en = 1'b0;
    reg  [7:0]         host_x_wr_addr = 8'd0;
    reg  signed [15:0] host_x_wr_data = 16'sd0;
    reg  [4:0]         host_logit_rd_addr = 5'd0;
    wire signed [15:0] host_logit_rd_data;

    wire        sdram_req_valid;
    wire [24:0] sdram_req_addr;
    wire [11:0] sdram_req_blen;
    wire        sdram_req_ready;
    wire [15:0] sdram_rsp_rdata;
    wire        sdram_rsp_valid;
    wire        sdram_burst_done;
    wire        sdram_init_done;

    wire [12:0] dram_addr;
    wire [1:0]  dram_ba;
    wire        dram_cas_n, dram_cke, dram_cs_n, dram_ldqm, dram_ras_n, dram_udqm, dram_we_n;
    wire [15:0] dram_dq;

    sdram_ctrl #(.INIT_WAIT_CLKS(50), .REF_INTERVAL(370)) u_sdram (
        .clk           (clk),
        .rst_n         (rst_n),
        .req_valid     (sdram_req_valid),
        .req_we        (1'b0),
        .req_addr      (sdram_req_addr),
        .req_wdata     (16'd0),
        .req_burst_len (sdram_req_blen),
        .req_ready     (sdram_req_ready),
        .rsp_rdata     (sdram_rsp_rdata),
        .rsp_valid     (sdram_rsp_valid),
        .burst_done    (sdram_burst_done),
        .init_done     (sdram_init_done),
        .dram_addr     (dram_addr),
        .dram_ba       (dram_ba),
        .dram_cas_n    (dram_cas_n),
        .dram_cke      (dram_cke),
        .dram_cs_n     (dram_cs_n),
        .dram_dq       (dram_dq),
        .dram_ldqm     (dram_ldqm),
        .dram_ras_n    (dram_ras_n),
        .dram_udqm     (dram_udqm),
        .dram_we_n     (dram_we_n)
    );

    sdram_model #(.MEM_WORDS(2097152), .INIT_FILE("tb/sim_sdram_image.mem")) u_mem (
        .clk   (~clk),
        .addr  (dram_addr),
        .ba    (dram_ba),
        .cas_n (dram_cas_n),
        .cke   (dram_cke),
        .cs_n  (dram_cs_n),
        .dq    (dram_dq),
        .ldqm  (dram_ldqm),
        .ras_n (dram_ras_n),
        .udqm  (dram_udqm),
        .we_n  (dram_we_n)
    );

    tiny_llm_core #(
        .RSQRT_LUT_FILE   ("rtl/luts/rsqrt_lut.mem"),
        .ROPE_COS_LUT_FILE("rtl/luts/rope_cos_lut.mem"),
        .ROPE_SIN_LUT_FILE("rtl/luts/rope_sin_lut.mem"),
        .EXP_LUT_FILE     ("rtl/luts/exp_lut.mem"),
        .SILU_LUT_FILE    ("rtl/luts/silu_lut.mem"),
        .PREFIX_ROM_FILE  ("rtl/luts/prefix_rom.mem")
    ) dut (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start               (core_start),
        .prec_mode           (prec_mode),
        .head_full           (1'b0),
        .skip_lm_head        (skip_head),
        .pos                 (pos),
        .embed_src           (2'd0),
        .token_id            (15'd0),
        .done                (core_done),
        .pred_id             (pred_id),
        .cycle_count         (cycle_count),
        .host_x_wr_en        (host_x_wr_en),
        .host_x_wr_addr      (host_x_wr_addr),
        .host_x_wr_data      (host_x_wr_data),
        .host_logit_rd_addr  (host_logit_rd_addr),
        .host_logit_rd_data  (host_logit_rd_data),
        .sdram_req_valid     (sdram_req_valid),
        .sdram_req_addr      (sdram_req_addr),
        .sdram_req_burst_len (sdram_req_blen),
        .sdram_req_ready     (sdram_req_ready),
        .sdram_rsp_rdata     (sdram_rsp_rdata),
        .sdram_rsp_valid     (sdram_rsp_valid),
        .sdram_burst_done    (sdram_burst_done)
    );

    localparam integer PROMPT_LEN = 19;
    reg [15:0] prompt_embeds [0:PROMPT_LEN*192-1];

    integer t, i, total_cycles;

    initial begin
        $readmemh("tb/sim_fwd01_embeds.mem", prompt_embeds);
        #100 rst_n = 1'b1;
        wait (sdram_init_done);
        prec_mode    = 3'd0; // Q4.12
        total_cycles = 0;
        for (t = 0; t < PROMPT_LEN; t = t + 1) begin
            for (i = 0; i < 192; i = i + 1) begin
                @(posedge clk);
                host_x_wr_en   <= 1'b1;
                host_x_wr_addr <= i[7:0];
                host_x_wr_data <= prompt_embeds[t * 192 + i];
            end
            @(posedge clk);
            host_x_wr_en <= 1'b0;
            pos          <= t[6:0];
            skip_head    <= (t < PROMPT_LEN - 1);
            core_start   <= 1'b1;
            @(posedge clk);
            core_start   <= 1'b0;
            wait (core_done);
            @(posedge clk);
            total_cycles = total_cycles + cycle_count;
        end
        $display("[tb_tiny_llm_core v2] Q4.12 pred_id=%0d (exp=2) | prefill_cycles=%0d (%.2f ms @ 50MHz)",
                 pred_id, total_cycles, (total_cycles * 1.0) / 50000.0);
        $finish;
    end
endmodule
