// ============================================================================
// rope_unit.v (v2) - Hardware RoPE for MAX_SEQ=128 with True M9K ROM Inference
// Uses a registered counter address (lut_idx_reg) for cos_rom/sin_rom [0:8191]
// so Quartus cleanly maps both 16 KB tables into M9K BRAM (saving ~8,500 ALUTs!).
// ============================================================================
module rope_unit #(
    parameter COS_LUT_FILE = "luts/rope_cos_lut.mem",
    parameter SIN_LUT_FILE = "luts/rope_sin_lut.mem"
) (
    input  wire               clk,
    input  wire               rst_n,

    input  wire               start,
    input  wire        [6:0]  pos,        // Sequence position 0..127 (MAX_SEQ=128)
    input  wire        [1:0]  num_heads,  // 1 for K (96), 2 for Q (192)
    output reg                done,

    // In-place vector buffer interface (1-cycle read latency)
    output reg         [7:0]  vec_rd_addr,
    input  wire signed [15:0] vec_rd_data,
    output reg                vec_wr_en,
    output reg         [7:0]  vec_wr_addr,
    output reg  signed [15:0] vec_wr_data
);
    (* ramstyle = "M9K" *) reg signed [15:0] cos_rom [0:8191];
    (* ramstyle = "M9K" *) reg signed [15:0] sin_rom [0:8191];
    initial begin
        $readmemh(COS_LUT_FILE, cos_rom);
        $readmemh(SIN_LUT_FILE, sin_rom);
    end

    localparam [2:0] ST_IDLE    = 3'd0;
    localparam [2:0] ST_RD_X0   = 3'd1;
    localparam [2:0] ST_RD_X1   = 3'd2;
    localparam [2:0] ST_COMPUTE = 3'd3;
    localparam [2:0] ST_WR_R0   = 3'd4;
    localparam [2:0] ST_WR_R1   = 3'd5;
    localparam [2:0] ST_DONE    = 3'd6;

    reg [2:0]         state;
    reg [12:0]        base_lut_addr; // pos * 48 = (pos << 5) + (pos << 4)
    reg [12:0]        lut_idx_reg;   // Pure registered address -> M9K inference!
    reg [1:0]         lat_heads;
    reg [1:0]         head_idx;
    reg [5:0]         pair_idx;      // 0..47

    reg signed [15:0] x0_reg, x1_reg;
    reg signed [15:0] c_reg, s_reg;
    reg signed [15:0] r1_reg;

    wire [7:0]  head_base = (head_idx == 2'd0) ? 8'd0 : 8'd96;
    wire [12:0] pos_x48   = {1'b0, pos, 5'd0} + {2'b00, pos, 4'd0}; // exact pos * 48

    wire signed [31:0] x0_c = x0_reg * c_reg;
    wire signed [31:0] x1_s = x1_reg * s_reg;
    wire signed [31:0] x1_c = x1_reg * c_reg;
    wire signed [31:0] x0_s = x0_reg * s_reg;

    wire signed [33:0] x0_c_e = {{2{x0_c[31]}}, x0_c};
    wire signed [33:0] x1_s_e = {{2{x1_s[31]}}, x1_s};
    wire signed [33:0] x1_c_e = {{2{x1_c[31]}}, x1_c};
    wire signed [33:0] x0_s_e = {{2{x0_s[31]}}, x0_s};

    wire signed [33:0] r0_raw = (x0_c_e - x1_s_e + 34'sd8192) >>> 14;
    wire signed [33:0] r1_raw = (x1_c_e + x0_s_e + 34'sd8192) >>> 14;

    function signed [15:0] sat16_34;
        input signed [33:0] v;
        begin
            if (v > 34'sd32767)
                sat16_34 = 16'sd32767;
            else if (v < -34'sd32768)
                sat16_34 = 16'sh8000;
            else
                sat16_34 = v[15:0];
        end
    endfunction

    // Pure synchronous ROM read with registered address -> guaranteed M9K BRAM!
    always @(posedge clk) begin
        c_reg <= cos_rom[lut_idx_reg];
        s_reg <= sin_rom[lut_idx_reg];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= ST_IDLE;
            done          <= 1'b0;
            base_lut_addr <= 13'd0;
            lut_idx_reg   <= 13'd0;
            lat_heads     <= 2'd1;
            head_idx      <= 2'd0;
            pair_idx      <= 6'd0;
            x0_reg        <= 16'sd0;
            x1_reg        <= 16'sd0;
            r1_reg        <= 16'sd0;
            vec_rd_addr   <= 8'd0;
            vec_wr_en     <= 1'b0;
            vec_wr_addr   <= 8'd0;
            vec_wr_data   <= 16'sd0;
        end else begin
            done      <= 1'b0;
            vec_wr_en <= 1'b0;

            case (state)
                ST_IDLE: begin
                    if (start) begin
                        base_lut_addr <= pos_x48;
                        lut_idx_reg   <= pos_x48;
                        lat_heads     <= num_heads;
                        head_idx      <= 2'd0;
                        pair_idx      <= 6'd0;
                        vec_rd_addr   <= 8'd0;
                        state         <= ST_RD_X0;
                    end
                end

                ST_RD_X0: begin
                    vec_rd_addr <= head_base + {2'b00, pair_idx} + 8'd48;
                    state       <= ST_RD_X1;
                end

                ST_RD_X1: begin
                    x0_reg <= vec_rd_data;
                    state  <= ST_COMPUTE;
                end

                ST_COMPUTE: begin
                    x1_reg <= vec_rd_data;
                    state  <= ST_WR_R0;
                end

                ST_WR_R0: begin
                    r1_reg      <= sat16_34(r1_raw);
                    vec_wr_en   <= 1'b1;
                    vec_wr_addr <= head_base + {2'b00, pair_idx};
                    vec_wr_data <= sat16_34(r0_raw);
                    state       <= ST_WR_R1;
                end

                ST_WR_R1: begin
                    vec_wr_en   <= 1'b1;
                    vec_wr_addr <= head_base + {2'b00, pair_idx} + 8'd48;
                    vec_wr_data <= r1_reg;

                    if (pair_idx == 6'd47) begin
                        if (head_idx + 2'd1 >= lat_heads) begin
                            state <= ST_DONE;
                        end else begin
                            head_idx    <= head_idx + 2'd1;
                            pair_idx    <= 6'd0;
                            lut_idx_reg <= base_lut_addr;
                            vec_rd_addr <= 8'd96;
                            state       <= ST_RD_X0;
                        end
                    end else begin
                        pair_idx    <= pair_idx + 6'd1;
                        lut_idx_reg <= lut_idx_reg + 13'd1;
                        vec_rd_addr <= head_base + {2'b00, pair_idx} + 8'd1;
                        state       <= ST_RD_X0;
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
