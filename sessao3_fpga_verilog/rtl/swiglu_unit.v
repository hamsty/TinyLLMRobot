// ============================================================================
// swiglu_unit.v - Hardware SwiGLU Activation (1024-dim) via 1024-entry SiLU LUT
// Computes mlp_out[i] = sat16( (SiLU(gate[i]) * up[i] + 128) >>> 8 )
// where gate[i] and up[i] are signed 16-bit Q8.8 values.
// ============================================================================
module swiglu_unit #(
    parameter LUT_FILE = "luts/silu_lut.mem"
) (
    input  wire               clk,
    input  wire               rst_n,

    input  wire               start,
    output reg                done,

    output reg         [9:0]  rd_addr,
    input  wire signed [15:0] gate_rd_data,
    input  wire signed [15:0] up_rd_data,

    output reg                wr_en,
    output reg         [9:0]  wr_addr,
    output reg  signed [15:0] wr_data
);
    localparam integer INTERMEDIATE_SIZE = 1024;

    (* ramstyle = "M9K" *) reg signed [15:0] silu_rom [0:1023];
    initial begin
        $readmemh(LUT_FILE, silu_rom);
    end

    localparam [2:0] ST_IDLE = 3'd0;
    localparam [2:0] ST_READ = 3'd1;
    localparam [2:0] ST_LUT  = 3'd2;
    localparam [2:0] ST_MUL  = 3'd3;
    localparam [2:0] ST_DONE = 3'd4;

    reg [2:0]         state;
    reg [9:0]         idx;
    reg signed [15:0] g_reg;
    reg signed [15:0] u_reg;
    reg signed [15:0] silu_lut_q;

    wire [15:0]        g_in_shifted = gate_rd_data + 16'sd2048;
    wire [9:0]         lut_idx      = g_in_shifted[11:2];

    // Dedicated synchronous ROM read -> M9K inference
    always @(posedge clk) begin
        silu_lut_q <= silu_rom[lut_idx];
    end

    wire signed [15:0] silu_val = (g_reg <= -16'sd2048) ? 16'sd0 :
                                  (g_reg >=  16'sd2048) ? g_reg  : silu_lut_q;

    wire signed [31:0] prod      = silu_val * u_reg;
    wire signed [31:0] prod_rnd  = (prod + 32'sd128) >>> 8;

    function signed [15:0] sat16_32;
        input signed [31:0] v;
        begin
            if (v > 32'sd32767)
                sat16_32 = 16'sd32767;
            else if (v < -32'sd32768)
                sat16_32 = 16'sh8000;
            else
                sat16_32 = v[15:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= ST_IDLE;
            done     <= 1'b0;
            idx      <= 10'd0;
            rd_addr  <= 10'd0;
            wr_en    <= 1'b0;
            wr_addr  <= 10'd0;
            wr_data  <= 16'sd0;
            g_reg    <= 16'sd0;
            u_reg    <= 16'sd0;
        end else begin
            done  <= 1'b0;
            wr_en <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        idx     <= 10'd0;
                        rd_addr <= 10'd0;
                        state   <= ST_READ;
                    end
                end

                ST_READ: begin
                    // 1-cycle BRAM read latency
                    state <= ST_LUT;
                end

                ST_LUT: begin
                    g_reg <= gate_rd_data;
                    u_reg <= up_rd_data;
                    state <= ST_MUL;
                end

                ST_MUL: begin
                    wr_en   <= 1'b1;
                    wr_addr <= idx;
                    wr_data <= sat16_32(prod_rnd);
                    if (idx == INTERMEDIATE_SIZE - 1) begin
                        state <= ST_DONE;
                    end else begin
                        idx     <= idx + 10'd1;
                        rd_addr <= idx + 10'd1;
                        state   <= ST_READ;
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
