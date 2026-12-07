# Sessão 4 — Pipeline Fim-a-Fim de Voz (Auto-VAD + STT → Tiny-LLM DE10-Lite v3 → Capivara Robô 2D)

Interface unificada de tela única e benchmark reproduzível de voz para controle robótico em borda:
- **Captura de Voz em 2 Modos:**
  - **Escuta Contínua (Auto-VAD):** detecta fala automaticamente (com *pre-roll* de `0,4 s`), segmenta nas pausas de silêncio e executa múltiplos comandos **em série** na fila da Capivara Robô (`STOP` ou `KEY[1]` interrompem imediatamente).
  - **Gravação Manual (`F2`):** grava um comando por vez.
- **STT local (`faster-whisper`):** seletor de microfone com resample automático para `16 kHz`, suporte a **Inglês (`en`)**, **Português traduzido (`pt -> en`)** e **Português direto (OOD)**.
- **Atribuição de Erros em 3 Classes:** **`Correto`**, **`Erro LLM`** e **`Erro STT`**, calculando automaticamente **Acurácia Fim-a-Fim** e **Acurácia Pura da Tiny-LLM** (descontando falhas do STT).
- **Auto-rotulagem Inline com Wildcard `X`:** ao clicar em **`Correto`** (ou editar o rótulo inline de qualquer comando no histórico), o áudio `.wav` é salvo com rótulo inteligente que usa **`X`** quando intensidade ou tempo não foram especificados (ex.: `FWD|X|3`, `LEFT|X|X`), aceitando qualquer valor válido naquele campo durante o benchmark WAV.
- **Simulador 2D da Capivara Robô (`capybara_robot.png`):** 6 missões progressivas com obstáculos, trilha, colisões, detecção automática do objetivo e parada de emergência física pelo **botão `KEY[1]`** da DE10-Lite.

## Como Executar

```powershell
# Conectando direto na DE10-Lite v3 (quantização pré-selecionada int8 pruned):
python sessao4_pipeline/capybara_studio.py --backend fpga_de10 --port COM4 --precision int8 --head-mode pruned --autoconnect

# Se precisar subir os pesos para a SDRAM junto:
python sessao4_pipeline/capybara_studio.py --backend fpga_de10 --port COM4 --precision int8 --upload-weights --autoconnect
```

## Benchmark Reprodutível nos WAVs Rotulados (CLI) & Gráficos Comparativos

```powershell
python sessao4_pipeline/run_wav_benchmark.py --backend fpga_de10 --port COM4 --precision int8
python sessao4_pipeline/consolidate_all_results.py
```
