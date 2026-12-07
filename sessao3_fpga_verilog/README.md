# Sessão 3 (v3) — Acelerador Ultra-Rápido 6-Precisões (Otimizações A + B + C) na DE10-Lite

Acelerador autônomo do `Tiny-LLM` em **Verilog-2001 puro** para a **Terasic DE10-Lite (`MAX 10 10M50DAF484C7G`, 64 MB SDRAM)**, cobrindo **todas as 12 configurações da Sessão 2** (`fp32`, `fp16`, `int8`, `int4`, `fixed_q4_12`, `fixed_q8_8` × `lm_head` `pruned` e `full`) com otimizações arquiteturais **A + B + C** e **botão físico de pânico (`KEY[1]`)**.

## Novidades da v3 (sobre a v2)
1. **Otimização A — Prefetch de Escalas em M9K + Burst Contínuo Zero-Bubble:**
   - Tabela de escalas FP16 pré-carregada em M9K on-chip (`4096 × 32 bits = 8192` escalas em `gemv_engine.v`) antes de cada *tile* (até 1.024 linhas).
   - Leitura contínua da matriz inteira em um único *burst* SDRAM de 24 bits sem bolhas entre linhas/grupos — elimina o *ping-pong* do `INT4` (`11,6×` mais rápido que v2 em `INT4`!).
2. **Otimização B — SDRAM a 100 MHz via ALTPLL (200 MB/s) + MACs 2× Mais Largos:**
   - `pll_sys_adc.v`: `u_pll_sys` gera `50 MHz` (core/UART), `100 MHz` (`sdram_ctrl_100m.v`, `CAS=3`) e `100 MHz @ -60°` (`-1667 ps` para `DRAM_CLK`).
   - `sdram_ctrl_100m.v` empacota 2 palavras de 16 bits/ciclo @ 100 MHz em **1 palavra de 32 bits/ciclo @ 50 MHz** via FIFO síncrono de 16×33 bits + estágio FWFT registrado com *backpressure* (`burst_rsp_ready`).
   - Largura dobrada no `gemv_engine.v`: **8 MACs/ciclo (`INT4`)**, **4 (`INT8`)**, **2 (`Q4.12`/`Q8.8`/`FP16`)** e **1 (`FP32`)** por token.
3. **Otimização C — *Batched Prefill* (`B = 1..4` tokens em paralelo, GEMV → GEMM):**
   - `tiny_llm_core.v` + `gemv_engine.v` mantêm **4 pistas paralelas de ativação** e transmitem (*broadcast*) cada palavra de 32 bits de peso da SDRAM para até 4 tokens do prompt simultaneamente (`OP_STEP_BATCH = 0x09`), atingindo até **32 MACs/ciclo em `INT4`**, **16 em `INT8`**, **8 em `Q4.12`/`Q8.8`** e **4 em `FP32`**.
4. **Botão Físico de Pânico (`KEY[1]`, `PIN_A7`, ativo-baixo):**
   - Interrompe imediatamente o `tiny_llm_core`, `gemv_engine`, `rms_norm` e qualquer *burst* da SDRAM (mantendo o *auto-refresh* JEDEC ativo).
   - Trava alarme visual (`LEDR[9:0]` piscando + `HEX5..HEX0` piscando `PAnIC`) e envia resposta imediata de aborto `[5A FF ...]` ao host Python (`HardwarePanicError`).
   - Para destravar e reiniciar o sistema, pressione **`KEY[0]`** (reset físico).

## Controles Físicos na Placa DE10-Lite
- **`KEY[0]` (`PIN_B8`):** Reset geral (também limpa estado de pânico).
- **`KEY[1]` (`PIN_A7`):** **Botão de Pânico** — parada imediata de emergência.
- **`SW[2:0]`:** Etiqueta de precisão exibida em `HEX1..HEX0` quando ocioso (`0=q4, 1=q8, 2=I8, 3=I4, 4=F1, 5=F3`).
- **`HEX5..HEX0`:** Ação do robô (`rdy`, `Fwd`, `bwd`, `LEFt`, `rGht`, `run`, `StoP`) + precisão (`q4`, `q8`, `I8`, `I4`, `F1`, `F3`), ou **`PAnIC`** piscando em modo pânico.
- **`GPIO[0]` (`PIN_V10`) = `UART_TX` | `GPIO[1]` (`PIN_W10`) = `UART_RX`** (`2000000 bps`, CH340).

## Passo a Passo para Compilar e Rodar na DE10-Lite

1. **Compilar no Quartus Prime Lite:**
   - Abra `sessao3_fpga_verilog/quartus/de10_lite_tiny_llm.qpf` → **Start Compilation** → **Start Power Analyzer** → grave o `.sof`.
2. **Testar UART a 2000000 bps e SDRAM a 100 MHz:**
   ```bash
   python sessao3_fpga_verilog/host/de10_host.py --port COM4 --ping
   python sessao3_fpga_verilog/host/de10_host.py --port COM4 --test-sdram
   ```
3. **Subir os 6 núcleos `pruned` e rodar o benchmark v3 (12 configurações):**
   ```bash
   # Teste rápido (6 comandos x 12 modos):
   python sessao3_fpga_verilog/host/de10_host.py --port COM4 --upload-weights --benchmark --quick

   # Benchmark completo (60 comandos x 6 precisões x pruned & full):
   python sessao3_fpga_verilog/host/de10_host.py --port COM4 --upload-weights --benchmark
   ```
   *(Saídas salvas em `sessao3_fpga_verilog/results_de10_lite_v3/fpga_benchmark.json` e `fpga_report.md`; os resultados da v2 permanecem preservados em `results_de10_lite_v2/`.)*
