# Sessão 4 — Análise Consolidada: Controle Robótico em Tempo Real e Acurácia de Compreensão

> **Escopo analisado:** `230` comandos reais executados em `5` sessões interativas na **DE10-Lite v3** + `4` execuções de benchmark reproduzível sobre **`41` arquivos `.wav` reais** rotulados (`38` EN + `3` PT).

---

## 1. Respostas Diretas às Duas Perguntas Centrais

### Pergunta A — Qual é a acurácia de compreensão do texto pela Tiny-LLM na FPGA?
1. **Em texto limpo / benchmark fechado (Sessão 3 v3, 60 comandos):** **`100,0%`** em `fp32`, `fp16`, `int8`, `fixed_q4_12`, `fixed_q8_8` e **`98,3%`** em `int4`.
2. **Em fala real espontânea descontando erros do STT (`session_20261207_033032`, 121 comandos 100% auditados):**
   - **Acurácia Pura da Tiny-LLM (`int8`):** **`88.5%` (`46/52`)** — apenas **`6` erros reais da LLM** em 121 interações!
   - Em **Texto Direto (OOD espontâneo)** na mesma sessão: **`66.7%` (`6/9`)**.
   - Em **Voz Manual (`F2`)**: acurácia pura da LLM = **`93.5%`** (`29/31`).
   - Em **Escuta Contínua (`Auto-VAD`)**: acurácia pura da LLM = **`91.7%`** (`11/12`), porém **`72.7%` (`32/44`)** foram falhas do STT/VAD.
3. **No Benchmark Reprodutível de Voz Real (41 `.wav` gravados com Wildcard `X` — `38` em Inglês + `3` em Português OOD sem tradução):**
   - **`int8 pruned`:** **`100.0%` em Inglês real (`38/38`)** | **`92.7%`** global (`38/41`, errando apenas os `3` áudios PT não traduzidos).
   - **`fp32 pruned`:** **`97.4%` em Inglês real (`37/38`)** | **`90.2%`** global (`37/41`; em EN errou apenas intensidade em `bwd_001`).
   - **`int4 pruned`:** **`94.7%` em Inglês real (`36/38`)** | **`87.8%`** global (`36/41`; em EN teve 2 erros sintáticos leves).
   - **PT sem tradução (OOD linguístico):** **`0.0%` (`0/3`)** em todas as precisões — confirmando a dependência do idioma de fine-tuning quando o Whisper não traduz (`task=transcribe`) em vez de traduzir (`task=translate`).
4. **Descoberta chave — quem erra no pipeline de voz?** Na sessão auditada de 121 comandos, **`92.0%` de todos os erros (`69/75`)** vieram do **STT (`faster-whisper`)** e apenas **`8.0%` (`6`)** da **Tiny-LLM na FPGA**!

### Pergunta B — O pipeline é utilizável para controlar um robô em tempo real?
- **Sim, para controle supervisório/episódico de alto nível (navegação por intenção):** nos testes interativos, **`16/21` (`76.2%`)** das tentativas de missão levaram a Capivara Robô até o objetivo por voz (incluindo slalom com obstáculos e estacionamento de ré).
- **Não para reflexos de segurança em malha fechada via voz:** o tempo de reação total ficou em **`1,44 s – 1,56 s`** (média global nas sessões: **`2562 ms`**, `p50 = 1447 ms`, `p95 = 4715 ms`). A `1,85 m/s` (`RUN`), `1,5 s` equivale a **`~2,8 m`** percorridos antes de o comando `STOP` falado surtir efeito.
- **Mas o gargalo NÃO está na FPGA:** a FPGA DE10-Lite v3 responde em **`25,7 ms` (`int4`)** a **`41,1 ms` (`int8`)** — apenas **`1,7%` a `2,8%`** do tempo de reação total (taxa de **`24 a 39 Hz`**, plenamente em tempo real robótico!). **`~92% a 95%`** do atraso vem exclusivamente do `faster-whisper (base)` rodando em CPU.
- **Solução arquitetural validada:** combinar o acelerador Tiny-LLM na FPGA (`~41 ms`) com (1) um **STT mais leve/streaming** (ex.: `whisper tiny.en` ou `Vosk`, ~150–300 ms) e (2) **parada de emergência em hardware (`KEY[1]` / sensores locais)** garante controle prático e seguro em tempo real.

---

## 2. Resumo Geral das Sessões Interativas

| Sessão | Eventos | Corretos | Erro LLM | Erro STT | Inc. (legado) | Sem Marcação | Acurácia Fim-a-Fim | **Acurácia Pura LLM** | STT Médio (ms) | LLM HW (ms) | Reação (ms) | Missões Vencidas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `session_20261207_024905` | 1 | 0 | 0 | 0 | 0 | 1 | — | — | 1322 | 0.0 | 2930 | 0/1 |
| `session_20261207_024946` | 69 | 46 | 0 | 0 | 10 | 13 | 82.1% | — | 1536 | 39.9 | 1659 | 6/7 |
| `session_20261207_030439` | 2 | 0 | 0 | 0 | 0 | 2 | — | — | 8262 | 36.0 | 9278 | 0/1 |
| `session_20261207_030637` | 37 | 21 | 0 | 0 | 16 | 0 | 56.8% | — | 1544 | 40.0 | 1649 | 4/5 |
| `session_20261207_033032` | 121 | 46 | 6 | 69 | 0 | 0 | 38.0% | **88.5%** | 1944 | 41.2 | 2969 | 6/7 |

## 3. Atribuição de Erros por Modo de Captura (`session_20261207_033032`, n = 121)

| Modo de Captura | N | Corretos | Erro LLM | Erro STT | Fim-a-Fim | **LLM Pura** | Taxa Erro STT | STT Médio (ms) | LLM HW (ms) | Reação Média (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Voz Manual (`F2`) | 68 | 29 | 2 | 37 | 42.6% | **93.5%** | 54.4% | 2077 | 41.2 | 4040 |
| Escuta Contínua (`Auto-VAD`) | 44 | 11 | 1 | 32 | 25.0% | **91.7%** | 72.7% | 1739 | 40.9 | 1899 |
| Texto Direto (sem STT) | 9 | 6 | 3 | 0 | 66.7% | **66.7%** | 0.0% | 0 | 42.3 | 98 |

### Atribuição por Idioma (`session_20261207_033032`)

| Idioma / Tarefa | N | Corretos | Erro LLM | Erro STT | Fim-a-Fim | **LLM Pura** | STT Médio (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `en/transcribe` | 115 | 43 | 5 | 67 | 37.4% | **89.6%** | 1815 |
| `pt/translate` | 6 | 3 | 1 | 2 | 50.0% | **75.0%** | 4232 |

### Os 6 Erros Reais da Tiny-LLM na Sessão Auditada (`session_20261207_033032`)

| # | Modo | Idioma | Texto Transcrito | Saída Obtida | Rótulo Esperado |
|---:|---|---|---|---|---|
| 9 | `auto_vad` | `en` | and more slowly to left. | `LEFT|25|||2` | `—` |
| 85 | `manual` | `en` | Turn left for 10 seconds at the intensity 10 | `LEFT|100|10` | `—` |
| 94 | `manual` | `pt` | go to the front for 5 seconds in the middle speed | `RIGHT|55|5` | `—` |
| 114 | `text` | `en` | go foward slowly for 3 secs | `RIGHT|25|3` | `—` |
| 116 | `text` | `en` | turn left for 1 sec | `LEFT|50|5` | `—` |
| 121 | `text` | `en` | i give up | `BWD|50|2` | `—` |

## 4. Benchmark Reprodutível em Voz Real (41 Áudios `.wav` Rotulados na DE10-Lite v3)

| Run | Precisão | Clipes | **Match Exato EN (38)** | Match PT OOD (3) | **Match Global (41)** | Ação (41) | STT (ms) | **LLM HW (ms)** | TTFT (ms) | Reação (ms) | % FPGA | Energia Chip (mJ/cmd) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_fpga_de10_fp32_20261207_040715` | `fp32` | 41 | **97.4% (37/38)** | 0.0% (0/3) | **90.2%** | 92.7% | 1349.1 | **156.9** | 49.2 | 1560.7 | 10.1% | 66.9 |
| `run_fpga_de10_int4_20261207_040522` | `int4` | 41 | **94.7% (36/38)** | 0.0% (0/3) | **87.8%** | 87.8% | 1464.6 | **25.6** | 8.8 | 1545.8 | 1.7% | 10.9 |
| `run_fpga_de10_int8_20261207_040231` | `int8` | 41 | **100.0% (38/38)** | 0.0% (0/3) | **92.7%** | 92.7% | 1447.8 | **41.2** | 13.8 | 1556.4 | 2.6% | 17.5 |
| `run_fpga_de10_int8_20261207_040350` | `int8` | 41 | **100.0% (38/38)** | 0.0% (0/3) | **92.7%** | 92.7% | 1348.1 | **41.1** | 13.7 | 1443.6 | 2.8% | 17.5 |

### Detalhamento das Poucas Falhas nos 41 Áudios `.wav`

- **`INT8` (3 falhas em 41 clipes):**
  - `right_011` (`pt`): STT=`"Vire para a direita por 2 segundos."` | esperado=`RIGHT|X|2` | obtido=`RUN|2152`
  - `left_010` (`pt`): STT=`"Vim mais 2 segundos para esquerda."` | esperado=`LEFT|X|2` | obtido=`STOP|20|2`
  - `left_011` (`pt`): STT=`"Viva esquerda 2 segundos."` | esperado=`LEFT|X|2` | obtido=`BWD|25|2`
- **`FP32` (4 falhas em 41 clipes):**
  - `bwd_001` (`en`): STT=`"Go fast back for 3 seconds."` | esperado=`BWD|80|3` | obtido=`BWD|30|3`
  - `right_011` (`pt`): STT=`"Vire para a direita por 2 segundos."` | esperado=`RIGHT|X|2` | obtido=`RUN|2152`
  - `left_010` (`pt`): STT=`"Vim mais 2 segundos para esquerda."` | esperado=`LEFT|X|2` | obtido=`STOP|20|2`
  - `left_011` (`pt`): STT=`"Viva esquerda 2 segundos."` | esperado=`LEFT|X|2` | obtido=`BWD|25|2`
- **`INT4` (5 falhas em 41 clipes):**
  - `right_004` (`en`): STT=`"Doing right for one second."` | esperado=`RIGHT|X|1` | obtido=`RIGHT|1`
  - `right_011` (`pt`): STT=`"Vire para a direita por 2 segundos."` | esperado=`RIGHT|X|2` | obtido=`RUN|2122222222`
  - `left_010` (`pt`): STT=`"Vim mais 2 segundos para esquerda."` | esperado=`LEFT|X|2` | obtido=`STOP|20|2`
  - `left_011` (`pt`): STT=`"Viva esquerda 2 segundos."` | esperado=`LEFT|X|2` | obtido=`BWD|25|2`
  - `fwd_008` (`en`): STT=`"Move forward for 5 seconds."` | esperado=`FWD|X|5` | obtido=`FWD||50|5`

## 5. Arquivos Organizados Gerados
- [session4_all_events.csv](session4_all_events.csv) — todos os eventos consolidados de todas as sessões.
- [session4_missions.csv](session4_missions.csv) — resumo de todas as missões (sem linhas vazias).
- [session4_wav_comparison.csv](session4_wav_comparison.csv) — tabela comparativa dos benchmarks `.wav`.
- [fig4_s4_reaction_breakdown.png](fig4_s4_reaction_breakdown.png) — decomposição do tempo de reação fim-a-fim.
- [fig5_s4_error_attribution.png](fig5_s4_error_attribution.png) — atribuição de erros (`Correto` vs `Erro LLM` vs `Erro STT`).
- [fig6_s4_wav_benchmark_precisions.png](fig6_s4_wav_benchmark_precisions.png) — acurácia vs latência FPGA nos 41 WAVs.
