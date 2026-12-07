# Sessão 4 — Relatório da Sessão Interativa (Capivara Robô)

- **Diretório:** `C:\Users\talle\OneDrive\Documentos\UFV\Mestrado\INF791-PLN\experimentos\sessao4_pipeline\logs\session_20261207_043208`
- **Total de comandos executados:** `8`
- **Taxa de sintaxe válida (`<ACTION>|<INT>|<TIME>`):** `87.5%`
- **Acurácia Fim-a-Fim (Voz → Ação):** `50.0% (3/6)`
- **Acurácia Pura da Tiny-LLM (descontando erros de STT):** **`100.0% (3/3)`**
- **Atribuição de Erros:** `Erro STT = 50.0% (3)` | `Erro LLM = 0.0% (0)`
- **Missões concluídas (objetivo atingido):** `1 / 1`
- **Latência média STT:** `933.4 ms` | **LLM HW:** `36.3 ms` | **Reação total:** `1158.3 ms`
- **Energia acumulada chip FPGA:** `108.4 mJ` | **Acionamentos de Pânico (`KEY[1]`):** `0`

## Registro de Comandos

| # | Missão | Modo | Backend/Prec | Texto Falado (STT) | Comando | Rótulo Esperado | Veredito | STT (ms) | LLM HW (ms) | Reação (ms) |
|---:|---|---|---|---|---|---|---|---:|---:|---:|
| 1 | `M1_RETA` | `manual` | `fpga_de10/int8` | Go forward. | `FWD|50|2` | `FWD|X|X` | `correct` | 893.0 | 37.3 | 2165.0 |
| 2 | `M1_RETA` | `manual` | `fpga_de10/int8` | Go forward. | `FWD|50|2` | `FWD|X|X` | `correct` | 1095.5 | 37.3 | 1182.9 |
| 3 | `M1_RETA` | `manual` | `fpga_de10/int8` | Don't lift. | `STOP|0|0` | `—` | `error_stt` | 866.2 | 34.0 | 950.4 |
| 4 | `M1_RETA` | `manual` | `fpga_de10/int8` | Turn left. | `LEFT|50|2` | `LEFT|X|X` | `correct` | 871.6 | 33.2 | 949.8 |
| 5 | `M1_RETA` | `manual` | `fpga_de10/int8` | Don't erase. | `STOP|0|0` | `—` | `error_stt` | 971.0 | 38.1 | 1063.8 |
| 6 | `M1_RETA` | `manual` | `fpga_de10/int8` |  | `` | `—` | `error_stt` | 810.8 | 0.0 | 819.2 |
| 7 | `M1_RETA` | `manual` | `fpga_de10/int8` | Turn the range. | `RIGHT|50|2` | `—` | `unmarked` | 810.8 | 37.7 | 900.4 |
| 8 | `M1_RETA` | `manual` | `fpga_de10/int8` | Run. | `RUN|100|2` | `—` | `unmarked` | 1148.3 | 36.9 | 1235.1 |

## Resumo das Missões

| Tentativa | Missão | Objetivo? | Tempo (s) | Comandos | Colisões | Corretos | Erro LLM | Erro STT | Reação Média (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `M1_RETA` | **SIM** | 65.0 | 8 | 0 | 3 | 0 | 3 | 1158.3 |
