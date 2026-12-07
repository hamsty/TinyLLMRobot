# ============================================================================
# de10_lite_tiny_llm.sdc (v3) - Timing Constraints for 50 MHz Core + 100 MHz SDRAM
# ============================================================================
create_clock -name MAX10_CLK1_50 -period 20.000 [get_ports {MAX10_CLK1_50}]

# Automatically derive all ALTPLL clocks:
#   u_pll|u_pll_sys|auto_generated|pll1|clk[0] =  50 MHz (clk_core)
#   u_pll|u_pll_sys|auto_generated|pll1|clk[1] = 100 MHz (clk_sdram)
#   u_pll|u_pll_sys|auto_generated|pll1|clk[2] = 100 MHz -60 deg (-1.667 ns -> DRAM_CLK)
derive_pll_clocks
derive_clock_uncertainty

# Generated clock at physical DRAM_CLK output pin (driven by PLL c2)
create_generated_clock -name DRAM_CLK_OUT -source [get_pins {u_pll|u_pll_sys|auto_generated|pll1|clk[2]}] [get_ports {DRAM_CLK}]

# External SDRAM IS42S16320D-7TL I/O timing at 100 MHz (CL=3: tAC=5.4ns, tOH=2.5ns, tDS=1.5ns, tDH=0.8ns)
set_input_delay  -clock DRAM_CLK_OUT -max 5.8 [get_ports {DRAM_DQ[*]}]
set_input_delay  -clock DRAM_CLK_OUT -min 2.2 [get_ports {DRAM_DQ[*]}]
set_output_delay -clock DRAM_CLK_OUT -max 1.8 [get_ports {DRAM_ADDR[*] DRAM_BA[*] DRAM_CAS_N DRAM_CKE DRAM_CS_N DRAM_DQ[*] DRAM_LDQM DRAM_RAS_N DRAM_UDQM DRAM_WE_N}]
set_output_delay -clock DRAM_CLK_OUT -min -1.0 [get_ports {DRAM_ADDR[*] DRAM_BA[*] DRAM_CAS_N DRAM_CKE DRAM_CS_N DRAM_DQ[*] DRAM_LDQM DRAM_RAS_N DRAM_UDQM DRAM_WE_N}]

# CAS=3 read data launched at DRAM_CLK (-1.67ns) is captured on the 2nd clk_sdram edge (+11.67ns setup, +1.67ns hold)
set_multicycle_path -setup -end -from [get_clocks {DRAM_CLK_OUT}] -to [get_clocks {u_pll|u_pll_sys|auto_generated|pll1|clk[1]}] 2

# Asynchronous human/UART I/O
set_false_path -from [get_ports {KEY[*] SW[*] UART_RX}]
set_false_path -to   [get_ports {LEDR[*] HEX0[*] HEX1[*] HEX2[*] HEX3[*] HEX4[*] HEX5[*] UART_TX}]
