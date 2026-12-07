# Consolidação Comparativa Final — GB10 (CPU/GPU) vs. DE10-Lite FPGA (v1 / v2 / v3)

> *Nota metodológica:* Potência da GB10 GPU medida na placa via NVML (~17–19 W); potência da DE10-Lite medida no die MAX 10 via Quartus Power Analyzer (`0,253 W` v1, `0,274 W` v2, `0,426 W` v3, sem SDRAM/reguladores externos).

## Tabela Mestre (`lm_head` `pruned` — 60 comandos)

| Precisão | GB10 GPU (ms / mJ) | GB10 CPU (ms) | FPGA v1 (ms) | FPGA v2 (ms / mJ) | **FPGA v3 (ms / mJ)** | Exato v3 | Speedup v1→v3 | Speedup v2→v3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | 8.8 ms / 162.9 mJ | 15.8 ms | — | 596.3 ms / 163.6 mJ | **165.2 ms / 70.4 mJ** | **100.0%** | — | 3.61x |
| `fp16` | 8.2 ms / 155.7 mJ | 27.1 ms | — | 317.2 ms / 87.0 mJ | **114.8 ms / 48.9 mJ** | **100.0%** | — | 2.76x |
| `fixed_q4_12` | 23.2 ms / 441.5 mJ | 32.2 ms | 2852.6 ms | 294.2 ms / 80.7 mJ | **80.4 ms / 34.3 mJ** | **100.0%** | 35.5x | 3.66x |
| `fixed_q8_8` | 22.9 ms / 440.5 mJ | 30.7 ms | — | 294.2 ms / 80.7 mJ | **80.4 ms / 34.3 mJ** | **100.0%** | — | 3.66x |
| `int8` | 10.9 ms / 209.2 mJ | 22.4 ms | 1767.4 ms | 177.7 ms / 48.8 mJ | **43.8 ms / 18.7 mJ** | **100.0%** | 40.3x | 4.06x |
| `int4` | 18.3 ms / 356.7 mJ | 46.3 ms | 1244.9 ms | 316.2 ms / 86.7 mJ | **27.3 ms / 11.6 mJ** | **98.3%** | 45.6x | 11.58x |
