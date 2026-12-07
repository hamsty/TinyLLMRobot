// ============================================================================
// sdram_model.v - Behavioral Model of Terasic DE10-Lite SDRAM (IS42S16320D-7TL)
// Models 4 banks, open rows, CAS=2 read latency, and direct $readmemh preload
// for fast RTL simulation of tiny_llm_core.v in Questa/ModelSim or Icarus Verilog.
// ============================================================================
`timescale 1ns/1ps

module sdram_model #(
    parameter integer MEM_WORDS  = 2097152, // 4 MB simulation window (covers Q4.12 + INT8 + INT4!)
    parameter         INIT_FILE  = ""
) (
    input  wire        clk,
    input  wire [12:0] addr,
    input  wire [1:0]  ba,
    input  wire        cas_n,
    input  wire        cke,
    input  wire        cs_n,
    inout  wire [15:0] dq,
    input  wire        ldqm,
    input  wire        ras_n,
    input  wire        udqm,
    input  wire        we_n
);
    reg [15:0] mem [0:MEM_WORDS-1];
    reg [12:0] active_row [0:3];
    reg        bank_open  [0:3];

    // True JEDEC CAS=2 read pipeline (READ @ T0 -> DQ valid after T1, sampled @ T2)
    reg        rd_pipe_v [0:1];
    reg [15:0] rd_pipe_d [0:1];

    integer i;
    initial begin
        for (i = 0; i < 4; i = i + 1) begin
            active_row[i] = 13'd0;
            bank_open[i]  = 1'b0;
        end
        for (i = 0; i < 2; i = i + 1) begin
            rd_pipe_v[i] = 1'b0;
            rd_pipe_d[i] = 16'd0;
        end
        if (INIT_FILE != "") begin
            $display("[sdram_model] Loading %s ...", INIT_FILE);
            $readmemh(INIT_FILE, mem);
        end
    end

    wire [2:0]  cmd       = {ras_n, cas_n, we_n};
    wire [24:0] word_addr = {ba, active_row[ba], addr[9:0]};

    assign dq = rd_pipe_v[1] ? rd_pipe_d[1] : 16'hZZZZ;

    always @(posedge clk) begin
        if (cke && !cs_n) begin
            // Shift CAS=2 read pipeline
            rd_pipe_v[1] <= rd_pipe_v[0];
            rd_pipe_d[1] <= rd_pipe_d[0];
            rd_pipe_v[0] <= 1'b0;
            rd_pipe_d[0] <= 16'd0;

            case (cmd)
                3'b011: begin // ACTIVATE
                    active_row[ba] <= addr;
                    bank_open[ba]  <= 1'b1;
                end
                3'b010: begin // PRECHARGE
                    if (addr[10]) begin
                        bank_open[0] <= 1'b0;
                        bank_open[1] <= 1'b0;
                        bank_open[2] <= 1'b0;
                        bank_open[3] <= 1'b0;
                    end else begin
                        bank_open[ba] <= 1'b0;
                    end
                end
                3'b101: begin // READ (CAS=2)
                    rd_pipe_v[0] <= 1'b1;
                    if (word_addr < MEM_WORDS)
                        rd_pipe_d[0] <= mem[word_addr];
                    else
                        rd_pipe_d[0] <= 16'hDEAD;
                end
                3'b100: begin // WRITE
                    if (word_addr < MEM_WORDS) begin
                        if (!ldqm) mem[word_addr][7:0]  <= dq[7:0];
                        if (!udqm) mem[word_addr][15:8] <= dq[15:8];
                    end
                end
                default: ; // NOP, REF, LMR
            endcase
        end
    end
endmodule
