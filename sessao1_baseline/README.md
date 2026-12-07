# Sessão 1 — Baseline do Tiny-LLM em CPU e GPU (sem Fine-Tuning)

Esta sessão avalia o modelo base clonado (`Tiny-LLM`) **sem ajuste fino** na interpretação de comandos robóticos em inglês no formato estruturado `<ACAO>|<INTENSIDADE>|<TEMPO>`, comparando **CPU vs. GPU** na **NVIDIA GB10** nas precisões **FP32, FP16, INT8, INT4 e Ponto Fixo (`Q4.12` e `Q8.8`)**.

## Estrutura dos Arquivos

- `data/eval_commands.jsonl`: 60 comandos balanceados em inglês (10 por classe: `FWD`, `BWD`, `LEFT`, `RIGHT`, `RUN`, `STOP`), divididos em níveis `explicit`, `implicit` e `conversational`.
- `prompts.py`: Templates determinísticos para avaliação `zero_shot` e `few_shot` (exemplos disjuntos do conjunto de teste).
- `quantization.py`: Conversão e quantização portável (ARM64 + CUDA) em `fp32`, `fp16`, `int8` (simétrico por canal), `int4` (simétrico por grupo de 32 empacotado em `uint8`) e ponto fixo 16 bits (`fixed_q4_12`, `fixed_q8_8`) alinhado aos multiplicadores 18×18 da DE10-Lite.
- `metrics.py`: Parser estrito/relaxado, acurácia por classe, matriz de confusão, MAE de intensidade/tempo, *exact match* e **Portão de Decisão** (Sessão 2 Fine-Tuning vs. FPGA direto).
- `energy_monitor.py`: Coleta de potência/energia via `pynvml` / `nvidia-smi` (GPU) e `powercap` / `hwmon` Linux (CPU/SoC Grace-Blackwell).
- `run_baseline.py`: Executor principal do benchmark.

## Como Executar na NVIDIA GB10 (via acesso remoto)

Certifique-se de que as pastas `Tiny-LLM/` e `sessao1_baseline/` estejam no mesmo diretório pai no ambiente remoto.

1. **Instalar dependências (caso ainda não estejam no ambiente PyTorch da GB10):**
   ```bash
   pip install -r sessao1_baseline/requirements.txt
   ```
   *(Na GB10 com imagem NVIDIA/PyTorch já instalada, normalmente basta `transformers`, `safetensors`, `sentencepiece` e `nvidia-ml-py`.)*

2. **Teste rápido de sanidade (6 amostras — 1 por classe):**
   ```bash
   python3 sessao1_baseline/run_baseline.py --quick
   ```

3. **Benchmark completo da Sessão 1 (60 amostras × 2 repetições, CPU + GPU, 6 precisões, zero-shot + few-shot):**
   ```bash
   python3 sessao1_baseline/run_baseline.py \
     --devices cpu,cuda \
     --precisions fp32,fp16,int8,int4,fixed_q4_12,fixed_q8_8 \
     --prompt-modes zero_shot,few_shot \
     --repeats 2 \
     --warmup-runs 5
   ```

## Saídas Geradas (`sessao1_baseline/results/`)

- `baseline_report.md`: Tabela resumo pronta para leitura e decisão **Sessão 1 → Sessão 2**.
- `summary.csv`: Tabela plana para gráficos e planilhas.
- `summary.json`: Telemetria completa (hardware, tamanho de pesos total vs. bloco Transformer, clipping de ponto fixo, latência TTFT/TPOT/p50/p95, throughput, potência/energia e matriz de confusão).
- `predictions_<device>_<precision>_<prompt_mode>.jsonl`: Predições individuais por frase para inspeção qualitativa dos erros.
