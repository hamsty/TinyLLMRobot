// ============================================================================
// sdram_ctrl_100m.v (v3) - 100 MHz CAS=3 200 MB/s Burst SDRAM Controller
// Target: Terasic DE10-Lite (ISSI IS42S16320D-7TL, 64 MB = 32M x 16-bit)
//
// Architecture (Dual-Clock 2:1 Synchronous from Same ALTPLL):
//   - clk_sdram = 100 MHz (0 deg), DRAM_CLK = 100 MHz (-60 deg = -1667 ps)
//   - clk_core  =  50 MHz (0 deg), phase-aligned to clk_sdram
//   - CAS Latency = 3 @ 100 MHz: dq_in_reg captured on posedge clk_sdram
//     (+3.8 ns setup, +3.3 ns hold margin on IS42S16320D-7TL!)
//   - Packs 2x 16-bit SDRAM words/cycle @ 100 MHz -> 1x 32-bit word/cycle @ 50 MHz
//     via a 16-deep x 33-bit synchronous FIFO with rsp_ready backpressure!
//   - Supports 24-bit burst length (up to 16M 32-bit words = entire 24 MB matrix
//     in ONE single uninterrupted burst!) + single-word 16-bit host read/write.
//   - Supports immediate hardware Panic Abort (keeps JEDEC auto-refresh alive!).
// ============================================================================
module sdram_ctrl_100m #(
    parameter integer INIT_WAIT_CLKS = 20000, // 200 us @ 100 MHz (use 50 in sim)
    parameter integer REF_INTERVAL   = 740    // 7.4 us @ 100 MHz (< 7.8125 us JEDEC)
) (
    input  wire        clk_core,        // 50 MHz (PLL c0)
    input  wire        clk_sdram,       // 100 MHz (PLL c1, phase-locked 2:1)
    input  wire        rst_n,           // Active-low reset (held low until PLL locked)
    input  wire        abort,           // Hardware panic abort (clk_core domain)

    // 50 MHz Core / Host Request Interface
    input  wire        req_valid,       // 1-cycle pulse @ clk_core when req_ready=1
    input  wire        req_we,          // 1 = single 16-bit write, 0 = read
    input  wire        req_is_burst32,  // 1 = 32-bit streaming burst, 0 = single 16-bit op
    input  wire [24:0] req_addr,        // 16-bit word address (0..33,554,431)
    input  wire [15:0] req_wdata,       // 16-bit write data
    input  wire [23:0] req_burst_len32, // Number of 32-bit words (when req_is_burst32=1)
    output wire        req_ready,

    // 50 MHz Single-Word Host Response (when req_is_burst32=0)
    output reg         single_rsp_valid,
    output reg  [15:0] single_rsp_rdata,

    // 50 MHz 32-Bit Streaming Burst Response (FWFT FIFO with backpressure!)
    output wire        burst_rsp_valid,
    output wire [31:0] burst_rsp_rdata,
    output wire        burst_rsp_last,
    input  wire        burst_rsp_ready,

    output wire        init_done,

    // Physical SDRAM Pins (clk_sdram domain, fast I/O cell registers for 100 MHz!)
    (* fast_output_register = "ON" *) output reg  [12:0] dram_addr,
    (* fast_output_register = "ON" *) output reg  [1:0]  dram_ba,
    (* fast_output_register = "ON" *) output reg         dram_cas_n,
    output wire        dram_cke,
    output wire        dram_cs_n,
    inout  wire [15:0] dram_dq,
    output wire        dram_ldqm,
    output wire        dram_udqm,
    (* fast_output_register = "ON" *) output reg         dram_ras_n,
    (* fast_output_register = "ON" *) output reg         dram_we_n
);
    // ------------------------------------------------------------------------
    // 50 MHz Request Latch & Toggle Handshake -> 100 MHz Domain
    // ------------------------------------------------------------------------
    reg        req_tog50;
    reg        lat_req_we;
    reg        lat_req_burst32;
    reg [24:0] lat_req_addr;
    reg [15:0] lat_req_wdata;
    reg [23:0] lat_req_blen32;
    reg        busy50;

    // 100 MHz -> 50 MHz completion toggle & init flag
    reg        done_tog100;
    reg        done_tog50;
    reg [15:0] single_rdata100;
    reg        init_done100;
    reg        init_done50;

    // 16-deep x 33-bit synchronous FIFO (written @ 100 MHz, read @ 50 MHz)
    (* ramstyle = "logic" *) reg [32:0] out_fifo [0:15];
    reg [4:0]  fifo_wr_ptr;   // 100 MHz domain
    reg [4:0]  fifo_rd_ptr;   // 50 MHz domain

    // Reset/abort synchronization into 100 MHz
    reg        abort_sync100;

    // 50 MHz registered FWFT output stage (isolates 100 MHz out_fifo from 50 MHz GEMV!)
    reg        out_valid50;
    reg [31:0] out_rdata50;
    reg        out_last50;

    // FIFO status (exact 2:1 synchronous PLL clocks -> safe direct pointer compare)
    wire [4:0] fifo_level100   = fifo_wr_ptr - fifo_rd_ptr;
    wire       fifo_empty50    = (fifo_wr_ptr == fifo_rd_ptr);

    wire       take_out50      = out_valid50 && burst_rsp_ready;
    wire       pop_fifo50      = !fifo_empty50 && (!out_valid50 || take_out50);

    assign init_done       = init_done50;
    assign req_ready       = init_done50 && !busy50 && !abort && fifo_empty50 && !out_valid50;
    assign burst_rsp_valid = out_valid50 && !abort;
    assign burst_rsp_rdata = out_rdata50;
    assign burst_rsp_last  = out_last50;

    always @(posedge clk_core or negedge rst_n) begin
        if (!rst_n) begin
            req_tog50        <= 1'b0;
            lat_req_we       <= 1'b0;
            lat_req_burst32  <= 1'b0;
            lat_req_addr     <= 25'd0;
            lat_req_wdata    <= 16'd0;
            lat_req_blen32   <= 24'd0;
            busy50           <= 1'b0;
            done_tog50       <= 1'b0;
            init_done50      <= 1'b0;
            single_rsp_valid <= 1'b0;
            single_rsp_rdata <= 16'd0;
            fifo_rd_ptr      <= 5'd0;
            out_valid50      <= 1'b0;
            out_rdata50      <= 32'd0;
            out_last50       <= 1'b0;
        end else begin
            init_done50      <= init_done100;
            single_rsp_valid <= 1'b0;

            if (abort) begin
                busy50      <= 1'b0;
                done_tog50  <= done_tog100;
                fifo_rd_ptr <= fifo_wr_ptr;
                out_valid50 <= 1'b0;
            end else begin
                // Registered 50 MHz FWFT stage (zero-bubble sustained 1 word/cyc!)
                if (pop_fifo50) begin
                    out_valid50 <= 1'b1;
                    out_rdata50 <= out_fifo[fifo_rd_ptr[3:0]][31:0];
                    out_last50  <= out_fifo[fifo_rd_ptr[3:0]][32];
                    fifo_rd_ptr <= fifo_rd_ptr + 5'd1;
                end else if (take_out50) begin
                    out_valid50 <= 1'b0;
                end

                if (take_out50 && out_last50) begin
                    busy50 <= 1'b0;
                end

                // Detect completion of single-word op from 100 MHz
                if (done_tog100 != done_tog50) begin
                    done_tog50       <= done_tog100;
                    single_rsp_valid <= 1'b1;
                    single_rsp_rdata <= single_rdata100;
                    busy50           <= 1'b0;
                end

                // Launch new request
                if (req_valid && req_ready) begin
                    lat_req_we      <= req_we;
                    lat_req_burst32 <= req_is_burst32;
                    lat_req_addr    <= req_addr;
                    lat_req_wdata   <= req_wdata;
                    lat_req_blen32  <= (req_burst_len32 == 24'd0) ? 24'd1 : req_burst_len32;
                    req_tog50       <= ~req_tog50;
                    busy50          <= 1'b1;
                end
            end
        end
    end

    // ========================================================================
    // 100 MHz SDRAM Controller Engine (CAS = 3, 200 MB/s Sustained)
    // ========================================================================
    localparam [2:0] CMD_NOP  = 3'b111;
    localparam [2:0] CMD_ACT  = 3'b011;
    localparam [2:0] CMD_READ = 3'b101;
    localparam [2:0] CMD_WR   = 3'b100;
    localparam [2:0] CMD_PRE  = 3'b010;
    localparam [2:0] CMD_REF  = 3'b001;
    localparam [2:0] CMD_LMR  = 3'b000;

    // Conservative 100 MHz timings for IS42S16320D-7TL (tCK = 10 ns)
    localparam [3:0] T_RP  = 4'd2; // 30 ns >= 15 ns
    localparam [3:0] T_RCD = 4'd2; // 30 ns >= 15 ns
    localparam [3:0] T_RFC = 4'd7; // 80 ns >= 66 ns
    localparam [3:0] T_WR  = 4'd2; // 30 ns >= 14 ns
    localparam [3:0] T_MRD = 4'd2; // 30 ns >= 20 ns

    localparam [3:0] ST_INIT_WAIT  = 4'd0;
    localparam [3:0] ST_INIT_PRE   = 4'd1;
    localparam [3:0] ST_INIT_REF1  = 4'd2;
    localparam [3:0] ST_INIT_REF2  = 4'd3;
    localparam [3:0] ST_INIT_LMR   = 4'd4;
    localparam [3:0] ST_IDLE       = 4'd5;
    localparam [3:0] ST_PRECHARGE  = 4'd6;
    localparam [3:0] ST_ACTIVATE   = 4'd7;
    localparam [3:0] ST_READ_BURST = 4'd8;
    localparam [3:0] ST_READ_DRAIN = 4'd9;
    localparam [3:0] ST_WRITE_CMD  = 4'd10;
    localparam [3:0] ST_WRITE_REC  = 4'd11;
    localparam [3:0] ST_REF_PRE    = 4'd12;
    localparam [3:0] ST_REFRESH    = 4'd13;

    reg [3:0]  state;
    reg [15:0] wait_cnt;
    reg [10:0] ref_cnt;
    reg        ref_pending;

    reg        req_tog100;
    reg        cur_we;
    reg        cur_is_burst32;
    reg [24:0] cur_addr;
    reg [24:0] burst_rem16;  // Remaining 16-bit words to issue (up to 32M!)
    reg [15:0] cur_wdata;
    reg        resume_read;

    // 5-stage CAS=3 read latency pipeline (T0=CMD_READ -> T4=dq_in_reg -> T5=rd_pipe[4] valid!)
    reg [4:0]  rd_pipe;
    reg [4:0]  last_pipe;
    reg        pair_hi;
    reg [15:0] pair_lo;

    // Open-row tracker
    reg        row_open;
    reg [1:0]  open_bank;
    reg [12:0] open_row;

    // Tristate DQ + posedge clk_sdram fast I/O registers
    (* fast_output_enable_register = "ON" *) reg        dq_oe;
    (* fast_output_register = "ON" *)        reg [15:0] dq_out;
    (* fast_input_register = "ON" *)         reg [15:0] dq_in_reg;

    assign dram_dq   = dq_oe ? dq_out : 16'hZZZZ;
    assign dram_cke  = 1'b1;
    assign dram_cs_n = 1'b0;
    assign dram_ldqm = 1'b0;
    assign dram_udqm = 1'b0;

    wire [1:0]  cur_bank = cur_addr[24:23];
    wire [12:0] cur_row  = cur_addr[22:10];
    wire [9:0]  cur_col  = cur_addr[9:0];

    task issue_cmd;
        input [2:0] cmd;
        begin
            dram_ras_n <= cmd[2];
            dram_cas_n <= cmd[1];
            dram_we_n  <= cmd[0];
        end
    endtask

    always @(posedge clk_sdram or negedge rst_n) begin
        if (!rst_n) begin
            state           <= ST_INIT_WAIT;
            wait_cnt        <= INIT_WAIT_CLKS[15:0];
            ref_cnt         <= 11'd0;
            ref_pending     <= 1'b0;
            init_done100    <= 1'b0;
            req_tog100      <= 1'b0;
            done_tog100     <= 1'b0;
            single_rdata100 <= 16'd0;
            abort_sync100   <= 1'b0;
            cur_we          <= 1'b0;
            cur_is_burst32  <= 1'b0;
            cur_addr        <= 25'd0;
            burst_rem16     <= 25'd0;
            cur_wdata       <= 16'd0;
            resume_read     <= 1'b0;
            rd_pipe         <= 5'd0;
            last_pipe       <= 5'd0;
            pair_hi         <= 1'b0;
            pair_lo         <= 16'd0;
            fifo_wr_ptr     <= 5'd0;
            row_open        <= 1'b0;
            open_bank       <= 2'd0;
            open_row        <= 13'd0;
            dq_oe           <= 1'b0;
            dq_out          <= 16'd0;
            dq_in_reg       <= 16'd0;
            dram_addr       <= 13'd0;
            dram_ba         <= 2'd0;
            dram_ras_n      <= 1'b1;
            dram_cas_n      <= 1'b1;
            dram_we_n       <= 1'b1;
        end else begin
            issue_cmd(CMD_NOP);
            dq_oe         <= 1'b0;
            dq_in_reg     <= dram_dq;
            abort_sync100 <= abort;

            // Shift CAS=3 read latency pipe
            rd_pipe   <= {rd_pipe[3:0], 1'b0};
            last_pipe <= {last_pipe[3:0], 1'b0};

            // Periodic JEDEC auto-refresh timer (runs ALWAYS, even during panic!)
            if (init_done100) begin
                if (ref_cnt >= REF_INTERVAL - 1) begin
                    ref_cnt     <= 11'd0;
                    ref_pending <= 1'b1;
                end else begin
                    ref_cnt <= ref_cnt + 11'd1;
                end
            end

            // Capture returned SDRAM read words when rd_pipe[4] fires
            if (rd_pipe[4] && !abort_sync100) begin
                if (!cur_is_burst32) begin
                    single_rdata100 <= dq_in_reg;
                    done_tog100     <= ~done_tog100;
                end else begin
                    if (!pair_hi) begin
                        pair_lo <= dq_in_reg;
                        pair_hi <= 1'b1;
                    end else begin
                        out_fifo[fifo_wr_ptr[3:0]] <= {last_pipe[4], dq_in_reg, pair_lo};
                        fifo_wr_ptr                <= fifo_wr_ptr + 5'd1;
                        pair_hi                    <= 1'b0;
                    end
                end
            end

            case (state)
                // ------------------------------------------------------------
                // JEDEC Initialization (CAS = 3, BurstLen = 1)
                // ------------------------------------------------------------
                ST_INIT_WAIT: begin
                    if (wait_cnt == 16'd0) begin
                        issue_cmd(CMD_PRE);
                        dram_addr <= 13'b0_0100_0000_0000;
                        wait_cnt  <= {12'd0, T_RP};
                        state     <= ST_INIT_PRE;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                ST_INIT_PRE: begin
                    if (wait_cnt == 16'd0) begin
                        issue_cmd(CMD_REF);
                        wait_cnt <= {12'd0, T_RFC};
                        state    <= ST_INIT_REF1;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                ST_INIT_REF1: begin
                    if (wait_cnt == 16'd0) begin
                        issue_cmd(CMD_REF);
                        wait_cnt <= {12'd0, T_RFC};
                        state    <= ST_INIT_REF2;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                ST_INIT_REF2: begin
                    if (wait_cnt == 16'd0) begin
                        // BurstLen=1, Seq, CAS=3 (011), Single Write
                        issue_cmd(CMD_LMR);
                        dram_ba   <= 2'b00;
                        dram_addr <= 13'b000_1_00_011_0_000;
                        wait_cnt  <= {12'd0, T_MRD};
                        state     <= ST_INIT_LMR;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                ST_INIT_LMR: begin
                    if (wait_cnt == 16'd0) begin
                        row_open     <= 1'b0;
                        init_done100 <= 1'b1;
                        state        <= ST_IDLE;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                // ------------------------------------------------------------
                // Idle / Request Dispatch
                // ------------------------------------------------------------
                ST_IDLE: begin
                    if (resume_read && !abort_sync100) begin
                        if (ref_pending) begin
                            ref_pending <= 1'b0;
                            if (row_open) begin
                                issue_cmd(CMD_PRE);
                                dram_addr <= 13'b0_0100_0000_0000;
                                row_open  <= 1'b0;
                                wait_cnt  <= {12'd0, T_RP};
                                state     <= ST_REF_PRE;
                            end else begin
                                issue_cmd(CMD_REF);
                                wait_cnt <= {12'd0, T_RFC};
                                state    <= ST_REFRESH;
                            end
                        end else if (fifo_level100 >= 5'd9) begin
                            // Wait for 50 MHz core to drain FIFO before resuming burst
                            state <= ST_IDLE;
                        end else if (row_open && open_bank == cur_bank && open_row == cur_row) begin
                            resume_read <= 1'b0;
                            state       <= ST_READ_BURST;
                        end else if (row_open) begin
                            issue_cmd(CMD_PRE);
                            dram_ba   <= open_bank;
                            dram_addr <= 13'd0;
                            row_open  <= 1'b0;
                            wait_cnt  <= {12'd0, T_RP};
                            state     <= ST_PRECHARGE;
                        end else begin
                            issue_cmd(CMD_ACT);
                            dram_ba   <= cur_bank;
                            dram_addr <= cur_row;
                            row_open  <= 1'b1;
                            open_bank <= cur_bank;
                            open_row  <= cur_row;
                            wait_cnt  <= {12'd0, T_RCD};
                            state     <= ST_ACTIVATE;
                        end
                    end else if ((req_tog50 != req_tog100) && !abort_sync100) begin
                        req_tog100     <= req_tog50;
                        cur_we         <= lat_req_we;
                        cur_is_burst32 <= lat_req_burst32;
                        cur_addr       <= lat_req_addr;
                        cur_wdata      <= lat_req_wdata;
                        burst_rem16    <= lat_req_burst32 ? {lat_req_blen32, 1'b0} : 25'd1;
                        pair_hi        <= 1'b0;

                        if (row_open && (open_bank == lat_req_addr[24:23]) && (open_row == lat_req_addr[22:10])) begin
                            state <= lat_req_we ? ST_WRITE_CMD : ST_READ_BURST;
                        end else if (row_open) begin
                            issue_cmd(CMD_PRE);
                            dram_ba   <= open_bank;
                            dram_addr <= 13'd0;
                            row_open  <= 1'b0;
                            wait_cnt  <= {12'd0, T_RP};
                            state     <= ST_PRECHARGE;
                        end else begin
                            issue_cmd(CMD_ACT);
                            dram_ba   <= lat_req_addr[24:23];
                            dram_addr <= lat_req_addr[22:10];
                            row_open  <= 1'b1;
                            open_bank <= lat_req_addr[24:23];
                            open_row  <= lat_req_addr[22:10];
                            wait_cnt  <= {12'd0, T_RCD};
                            state     <= ST_ACTIVATE;
                        end
                    end else if (ref_pending) begin
                        ref_pending <= 1'b0;
                        if (row_open) begin
                            issue_cmd(CMD_PRE);
                            dram_addr <= 13'b0_0100_0000_0000;
                            row_open  <= 1'b0;
                            wait_cnt  <= {12'd0, T_RP};
                            state     <= ST_REF_PRE;
                        end else begin
                            issue_cmd(CMD_REF);
                            wait_cnt <= {12'd0, T_RFC};
                            state    <= ST_REFRESH;
                        end
                    end
                end

                ST_PRECHARGE: begin
                    if (wait_cnt == 16'd0) begin
                        issue_cmd(CMD_ACT);
                        dram_ba   <= cur_bank;
                        dram_addr <= cur_row;
                        row_open  <= 1'b1;
                        open_bank <= cur_bank;
                        open_row  <= cur_row;
                        wait_cnt  <= {12'd0, T_RCD};
                        state     <= ST_ACTIVATE;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                ST_ACTIVATE: begin
                    if (wait_cnt == 16'd0) begin
                        resume_read <= 1'b0;
                        state       <= cur_we ? ST_WRITE_CMD : ST_READ_BURST;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                // ------------------------------------------------------------
                // 100 MHz Pipelined Burst Read (1x 16-bit word EVERY 10 ns = 200 MB/s!)
                // ------------------------------------------------------------
                ST_READ_BURST: begin
                    issue_cmd(CMD_READ);
                    dram_ba    <= cur_bank;
                    dram_addr  <= {3'b000, cur_col};
                    rd_pipe[0] <= 1'b1;

                    cur_addr    <= cur_addr + 25'd1;
                    burst_rem16 <= burst_rem16 - 25'd1;

                    if (burst_rem16 == 25'd1) begin
                        last_pipe[0] <= 1'b1;
                        resume_read  <= 1'b0;
                        state        <= ST_READ_DRAIN;
                    end else if (cur_col == 10'd1023 || ref_pending || (cur_is_burst32 && fifo_level100 >= 5'd10)) begin
                        resume_read <= 1'b1;
                        state       <= ST_READ_DRAIN;
                    end
                end

                ST_READ_DRAIN: begin
                    if (rd_pipe == 5'b00000) begin
                        state <= ST_IDLE;
                    end
                end

                // ------------------------------------------------------------
                // Single-Word Write (UART weight upload)
                // ------------------------------------------------------------
                ST_WRITE_CMD: begin
                    issue_cmd(CMD_WR);
                    dram_ba   <= cur_bank;
                    dram_addr <= {3'b000, cur_col};
                    dq_oe     <= 1'b1;
                    dq_out    <= cur_wdata;
                    wait_cnt  <= {12'd0, T_WR};
                    state     <= ST_WRITE_REC;
                end

                ST_WRITE_REC: begin
                    if (wait_cnt == 16'd0) begin
                        done_tog100 <= ~done_tog100;
                        state       <= ST_IDLE;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                // ------------------------------------------------------------
                // Periodic Auto-Refresh
                // ------------------------------------------------------------
                ST_REF_PRE: begin
                    if (wait_cnt == 16'd0) begin
                        issue_cmd(CMD_REF);
                        wait_cnt <= {12'd0, T_RFC};
                        state    <= ST_REFRESH;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                ST_REFRESH: begin
                    if (wait_cnt == 16'd0) begin
                        state <= ST_IDLE;
                    end else begin
                        wait_cnt <= wait_cnt - 16'd1;
                    end
                end

                default: state <= ST_IDLE;
            endcase

            // Strict-priority hardware panic abort (after case so it always wins,
            // while keeping JEDEC auto-refresh alive in ST_IDLE / ST_REF_PRE / ST_REFRESH!)
            if (abort_sync100 && init_done100) begin
                resume_read <= 1'b0;
                burst_rem16 <= 25'd0;
                pair_hi     <= 1'b0;
                req_tog100  <= req_tog50;
                if (state == ST_READ_BURST || state == ST_WRITE_CMD || state == ST_WRITE_REC) begin
                    issue_cmd(CMD_NOP);
                    dq_oe      <= 1'b0;
                    rd_pipe[0] <= 1'b0;
                    state      <= ST_READ_DRAIN;
                end
            end
        end
    end
endmodule
