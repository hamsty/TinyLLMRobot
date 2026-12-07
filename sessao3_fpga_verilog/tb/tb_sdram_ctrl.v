// ============================================================================
// tb_sdram_ctrl.v - Unit Testbench for DE10-Lite Open-Row SDRAM Controller
// Verifies JEDEC init, sequential writes/reads (row hits), cross-bank row misses,
// and periodic auto-refresh data retention.
// ============================================================================
`timescale 1ns/1ps

module tb_sdram_ctrl;
    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         req_valid = 1'b0;
    reg         req_we = 1'b0;
    reg  [24:0] req_addr = 25'd0;
    reg  [15:0] req_wdata = 16'd0;
    wire        req_ready;
    wire [15:0] rsp_rdata;
    wire        rsp_valid;
    wire        burst_done;
    wire        init_done;

    wire [12:0] dram_addr;
    wire [1:0]  dram_ba;
    wire        dram_cas_n, dram_cke, dram_cs_n, dram_ldqm, dram_ras_n, dram_udqm, dram_we_n;
    wire [15:0] dram_dq;

    always #10 clk = ~clk; // 50 MHz

    sdram_ctrl #(
        .INIT_WAIT_CLKS(50),
        .REF_INTERVAL  (120)
    ) dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .req_valid  (req_valid),
        .req_we     (req_we),
        .req_addr      (req_addr),
        .req_wdata     (req_wdata),
        .req_burst_len (12'd1),
        .req_ready     (req_ready),
        .rsp_rdata     (rsp_rdata),
        .rsp_valid     (rsp_valid),
        .burst_done    (burst_done),
        .init_done     (init_done),
        .dram_addr  (dram_addr),
        .dram_ba    (dram_ba),
        .dram_cas_n (dram_cas_n),
        .dram_cke   (dram_cke),
        .dram_cs_n  (dram_cs_n),
        .dram_dq    (dram_dq),
        .dram_ldqm  (dram_ldqm),
        .dram_ras_n (dram_ras_n),
        .dram_udqm  (dram_udqm),
        .dram_we_n  (dram_we_n)
    );

    sdram_model #(.MEM_WORDS(65536)) u_mem (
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

    task sdram_write;
        input [24:0] addr;
        input [15:0] data;
        begin
            @(posedge clk);
            while (!req_ready) @(posedge clk);
            req_valid <= 1'b1;
            req_we    <= 1'b1;
            req_addr  <= addr;
            req_wdata <= data;
            @(posedge clk);
            req_valid <= 1'b0;
            while (!rsp_valid) @(posedge clk);
        end
    endtask

    task sdram_read;
        input  [24:0] addr;
        output [15:0] data;
        begin
            @(posedge clk);
            while (!req_ready) @(posedge clk);
            req_valid <= 1'b1;
            req_we    <= 1'b0;
            req_addr  <= addr;
            @(posedge clk);
            req_valid <= 1'b0;
            while (!rsp_valid) @(posedge clk);
            data = rsp_rdata;
        end
    endtask

    integer i, errors;
    reg [15:0] got, exp;

    initial begin
        errors = 0;
        #100 rst_n = 1'b1;
        wait (init_done);
        $display("[tb_sdram_ctrl] SDRAM initialization complete at t=%0t", $time);

        // Sequential same-row writes (row hits) + cross-row writes
        for (i = 0; i < 32; i = i + 1) begin
            sdram_write(25'd100 + i[24:0], 16'hA000 + i[15:0]);
        end
        sdram_write(25'd2050, 16'h1234); // Different row
        sdram_write(25'd4096, 16'h5678); // Another row

        // Read back & verify
        for (i = 0; i < 32; i = i + 1) begin
            sdram_read(25'd100 + i[24:0], got);
            exp = 16'hA000 + i[15:0];
            if (got !== exp) begin
                $display("ERROR at addr %0d: got 0x%04X, exp 0x%04X", 100 + i, got, exp);
                errors = errors + 1;
            end
        end
        sdram_read(25'd2050, got);
        if (got !== 16'h1234) errors = errors + 1;
        sdram_read(25'd4096, got);
        if (got !== 16'h5678) errors = errors + 1;

        if (errors == 0)
            $display("[tb_sdram_ctrl] PASS (all 34 SDRAM write/read checks matched!)");
        else
            $display("[tb_sdram_ctrl] FAIL (%0d errors)", errors);
        $finish;
    end
endmodule
