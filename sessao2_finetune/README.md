# Sessão 2 — Fine-Tuning (SFT), Quantização Pós-Treino e Artefatos para a DE10-Lite

Esta sessão executa o ajuste fino supervisionado (*full fine-tuning*) do `Tiny-LLM` (~13M parâmetros) para interpretar comandos robóticos em inglês no formato `<ACAO>|<INTENSIDADE>|<TEMPO>` com prompt ultracurto (`IN: <fala>\nOUT:`), avalia todas as precisões em **CPU vs. GPU** (com `lm_head` completo e podado) e exporta os pesos e *golden vectors* para o acelerador em Verilog da Sessão 3 (**DE10-Lite**).

## Estrutura dos Arquivos

- `generate_dataset.py`: Gera `data/train_commands.jsonl` (4.800 amostras balanceadas) e `data/val_commands.jsonl` (480 amostras), garantindo **0 vazamento** em relação aos 60 comandos de teste da Sessão 1 (`../sessao1_baseline/data/eval_commands.jsonl`).
- `train_sft.py`: Treino SFT em PyTorch com máscara de perda apenas nos tokens do comando de saída + `</s>`, validação por geração real (*greedy*) a cada época e salvamento do melhor checkpoint em `checkpoints/tiny_llm_robot_sft/`.
- `pruned_head.py`: Poda da camada `lm_head` de 32.000 tokens (~12,3 MB em FP16) para apenas os **~23 tokens ativos da gramática robótica** (**< 10 KB** em ponto fixo 16-bit, cabendo na RAM M9K interna da DE10-Lite).
- `eval_and_benchmark.py`: Avalia o modelo ajustado nos **mesmos 60 comandos inéditos da Sessão 1**, comparando `cpu` vs. `cuda`, 6 precisões (`fp32`, `fp16`, `int8`, `int4`, `fixed_q4_12`, `fixed_q8_8`) e `lm_head` completo vs. podado — sem sincronização `.item()` durante a medição de latência.
- `export_fpga_artifacts.py`: Exporta pesos quantizados (`.bin`, `.mem` para `$readmemh` em Verilog e imagens SDRAM), `memory_map.json`, `vocab_pruned.json` e ***golden vectors* camada a camada** (`golden_vectors/`) para validação bit-a-bit do Verilog na Sessão 3.

## Como Executar na NVIDIA GB10 (via acesso remoto)

Mantenha `Tiny-LLM/`, `sessao1_baseline/` e `sessao2_finetune/` no mesmo diretório pai (os scripts da Sessão 2 reutilizam `quantization.py`, `metrics.py` e `energy_monitor.py` da Sessão 1).

1. **Gerar o dataset sintético balanceado (0 vazamento):**
   ```bash
   python3 sessao2_finetune/generate_dataset.py
   ```

2. **Treinar o `Tiny-LLM` na GPU NVIDIA GB10 (~1–2 minutos):**
   ```bash
   python3 sessao2_finetune/train_sft.py --device cuda --epochs 12 --batch-size 32 --lr 5e-4
   ```

3. **Avaliar e fazer benchmark completo (CPU vs. GPU × 6 precisões × `full` vs. `pruned` `lm_head`):**
   ```bash
   python3 sessao2_finetune/eval_and_benchmark.py \
     --devices cpu,cuda \
     --precisions fp32,fp16,int8,int4,fixed_q4_12,fixed_q8_8 \
     --head-modes full,pruned \
     --repeats 3 \
     --warmup-runs 5
   ```

4. **Exportar pesos e *golden vectors* para a DE10-Lite (Sessão 3):**
   ```bash
   python3 sessao2_finetune/export_fpga_artifacts.py
   ```

## Principais Saídas Geradas

- `sessao2_finetune/checkpoints/tiny_llm_robot_sft/`: Melhor checkpoint SFT + `training_history.json`.
- `sessao2_finetune/results/session2_report.md`, `summary.csv`, `summary.json`: Comparativo completo pós-fine-tuning.
- `sessao2_finetune/fpga_artifacts/`:
  - `memory_map.json` e `vocab_pruned.json`
  - `weights_fixed_q4_12/`, `weights_int8/`, `weights_int4/` (`.bin`, `.mem` e imagens SDRAM)
  - `golden_vectors/` (6 comandos — 1 por classe — com traços intermediários `Q8.8` em `.mem` para testbench Verilog)
