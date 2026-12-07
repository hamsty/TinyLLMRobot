# Sessão 1 — Relatório de Baseline (Tiny-LLM sem Fine-Tuning)

## 1. Ambiente de Execução
- **Data:** 2026-12-02T13:27:43
- **SO / Arquitetura:** Linux-6.17.0-1021-nvidia-aarch64-with-glibc2.39 (`aarch64`)
- **CPU:** aarch64 (20 threads)
- **GPU:** NVIDIA GB10 (121.69 GB)
- **PyTorch / Transformers:** `2.13.0+cu130` / `5.13.0`

## 2. Resultados Comparativos (CPU vs. GPU e Precisões)

| Device | Precisão | Modo | Pesos (MB) | Bloco Trf (MB) | Formato Válido | Acurácia Ação | Match Operacional | Latência (ms) | TTFT (ms) | Tokens/s | Potência (W) | mJ/Cmd |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | `fp32` | `zero_shot` | 49.55 | 2.67 | 0.0% | 0.0% | 0.0% | 82.7 | 15.1 | 193.6 | N/A | N/A |
| cpu | `fp32` | `few_shot` | 49.55 | 2.67 | 0.0% | 0.0% | 0.0% | 99.5 | 26.8 | 160.8 | N/A | N/A |
| cpu | `fp16` | `zero_shot` | 24.77 | 1.34 | 0.0% | 0.0% | 0.0% | 323.4 | 21.6 | 49.5 | N/A | N/A |
| cpu | `fp16` | `few_shot` | 24.77 | 1.34 | 0.0% | 0.0% | 0.0% | 306.9 | 36.8 | 52.1 | N/A | N/A |
| cpu | `int8` | `zero_shot` | 12.52 | 0.68 | 0.0% | 0.0% | 0.0% | 143.6 | 18.9 | 111.4 | N/A | N/A |
| cpu | `int8` | `few_shot` | 12.52 | 0.68 | 0.0% | 0.0% | 0.0% | 146.6 | 32.7 | 109.2 | N/A | N/A |
| cpu | `int4` | `zero_shot` | 6.97 | 0.38 | 0.0% | 0.0% | 0.0% | 98.5 | 20.8 | 81.2 | N/A | N/A |
| cpu | `int4` | `few_shot` | 6.97 | 0.38 | 0.0% | 0.0% | 0.0% | 129.4 | 31.4 | 79.9 | N/A | N/A |
| cpu | `fixed_q4_12` | `zero_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 199.4 | 34.9 | 80.3 | N/A | N/A |
| cpu | `fixed_q4_12` | `few_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 205.0 | 50.1 | 78.0 | N/A | N/A |
| cpu | `fixed_q8_8` | `zero_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 169.3 | 33.7 | 94.5 | N/A | N/A |
| cpu | `fixed_q8_8` | `few_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 226.6 | 49.5 | 70.6 | N/A | N/A |
| cuda | `fp32` | `zero_shot` | 49.55 | 2.67 | 0.0% | 0.0% | 0.0% | 45.1 | 26.6 | 354.7 | 13.92 | 724.20 |
| cuda | `fp32` | `few_shot` | 49.55 | 2.67 | 0.0% | 0.0% | 0.0% | 21.0 | 2.5 | 761.3 | 15.03 | 424.11 |
| cuda | `fp16` | `zero_shot` | 24.77 | 1.34 | 0.0% | 0.0% | 0.0% | 89.9 | 8.5 | 177.9 | 14.16 | 1383.37 |
| cuda | `fp16` | `few_shot` | 24.77 | 1.34 | 0.0% | 0.0% | 0.0% | 87.2 | 6.0 | 183.4 | 15.13 | 1436.66 |
| cuda | `int8` | `zero_shot` | 12.52 | 0.68 | 0.0% | 0.0% | 0.0% | 30.4 | 2.5 | 526.5 | 15.99 | 609.68 |
| cuda | `int8` | `few_shot` | 12.52 | 0.68 | 0.0% | 0.0% | 0.0% | 30.1 | 2.9 | 531.1 | 17.25 | 683.14 |
| cuda | `int4` | `zero_shot` | 6.97 | 0.38 | 0.0% | 0.0% | 0.0% | 22.9 | 3.6 | 348.6 | 16.80 | 475.97 |
| cuda | `int4` | `few_shot` | 6.97 | 0.38 | 0.0% | 0.0% | 0.0% | 29.6 | 3.8 | 349.6 | 16.70 | 618.38 |
| cuda | `fixed_q4_12` | `zero_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 55.8 | 5.6 | 286.5 | 16.41 | 1009.42 |
| cuda | `fixed_q4_12` | `few_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 258.2 | 19.4 | 62.0 | 17.01 | 4589.98 |
| cuda | `fixed_q8_8` | `zero_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 256.8 | 18.1 | 62.3 | 16.64 | 4452.89 |
| cuda | `fixed_q8_8` | `few_shot` | 24.78 | 1.34 | 0.0% | 0.0% | 0.0% | 58.1 | 6.9 | 275.5 | 16.56 | 1081.20 |

## 3. Portão de Decisão (Sessão 1 -> Sessão 2)
- **Critérios mínimos:** Formato válido >= 85%, Acurácia de Ação >= 85%, Match Operacional >= 75%.
- **Melhor configuração sem fine-tuning:** `cpu` / `fp32` / `zero_shot` (valid=0.0%, action=0.0%, op_match=0.0%).
- **Decisão recomendada:** **EXECUTAR SESSÃO 2 (FINE-TUNING)** — o modelo base não atingiu os limiares mínimos de interpretação.
  - strict_valid_rate=0.0% < 85%
  - action_accuracy=0.0% < 85%
  - operational_match=0.0% < 75%
