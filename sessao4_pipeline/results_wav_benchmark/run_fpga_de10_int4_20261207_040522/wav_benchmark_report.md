# Sessão 4 — Benchmark de Voz (.WAV, suporte a Wildcard `X`) — `fpga_de10` (`int4` / `pruned`)

- **Data:** `2026-12-07T04:06:26`
- **STT:** `faster-whisper (base, int8 CPU)` | **Tarefa:** `transcribe`
- **Clipes avaliados:** `41`
- **Válido:** `92.7%` | **Ação:** `87.8%` | **Match Exato (com `X`):** **`87.8%`**
- **Decomposição do Tempo de Reação:** STT = `1464.6 ms` | LLM HW = `25.6 ms` (TTFT `8.8 ms`) | Wall+UART = `78.3 ms` | **Reação Total = `1545.8 ms`**
- **Energia média chip FPGA:** `10.9 mJ/cmd`

## Desempenho por Categoria

| Categoria | N | Válido | Ação | Exato (c/ `X`) | Reação Média (ms) |
|---|---:|---:|---:|---:|---:|
| `clean` | 38 | 94.7% | 94.7% | 94.7% | 1537.1 |
| `pt` | 3 | 66.7% | 0.0% | 0.0% | 1655.6 |

## Resultados por Áudio

| ID | Idioma | Cat | Transcrição STT | Esperado | Obtido | Match | STT (ms) | LLM (ms) | Reação (ms) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| `fwd_001` | `en` | `clean` | Go forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1204 | 26.3 | 1287 |
| `stop_001` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1299 | 19.7 | 1357 |
| `left_001` | `en` | `clean` | Turn slowly to left, to 2 seconds. | `LEFT|25|2` | `LEFT|25|2` | SIM | 1420 | 27.3 | 1509 |
| `fwd_002` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1330 | 26.3 | 1414 |
| `left_002` | `en` | `clean` | Turn left for two seconds | `LEFT|X|2` | `LEFT|50|2` | SIM | 2576 | 20.9 | 2642 |
| `left_003` | `en` | `clean` | I need you to turn left for more 2 seconds. | `LEFT|X|2` | `LEFT|25|2` | SIM | 1380 | 28.3 | 1476 |
| `left_004` | `en` | `clean` | Darn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1392 | 23.8 | 1467 |
| `right_001` | `en` | `clean` | Turn right for 5 seconds. | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1272 | 26.3 | 1354 |
| `left_005` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1335 | 23.4 | 1407 |
| `right_002` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1311 | 25.9 | 1390 |
| `right_003` | `en` | `clean` | Turn your right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1408 | 26.3 | 1491 |
| `run_001` | `en` | `clean` | RUN! | `RUN|100|X` | `RUN|100|1` | SIM | 3709 | 22.2 | 3774 |
| `left_006` | `en` | `clean` | Turn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1335 | 23.4 | 1409 |
| `right_004` | `en` | `clean` | Doing right for one second. | `RIGHT|X|1` | `RIGHT|1` | NÃO | 1386 | 18.8 | 1449 |
| `fwd_003` | `en` | `clean` | Go forward for 5th. | `FWD|X|X` | `FWD|50|5` | SIM | 1367 | 26.3 | 1450 |
| `bwd_001` | `en` | `clean` | Go fast back for 3 seconds. | `BWD|80|3` | `BWD|80|3` | SIM | 1393 | 26.8 | 1480 |
| `bwd_002` | `en` | `clean` | Go back for 3 seconds. | `BWD|X|3` | `BWD|30|3` | SIM | 1448 | 26.3 | 1531 |
| `bwd_003` | `en` | `clean` | Go back. | `BWD|X|X` | `BWD|50|2` | SIM | 1322 | 22.5 | 1388 |
| `left_007` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1376 | 23.4 | 1449 |
| `stop_002` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1418 | 19.7 | 1475 |
| `right_005` | `en` | `clean` | Turn the right for 5s | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1409 | 26.3 | 1492 |
| `fwd_004` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1372 | 26.3 | 1454 |
| `right_006` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1377 | 25.9 | 1457 |
| `right_007` | `en` | `clean` | Turn the range for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1442 | 26.3 | 1524 |
| `left_008` | `en` | `clean` | Turn left for 5 seconds. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1395 | 23.8 | 1472 |
| `right_008` | `en` | `clean` | Turn the average with the things to the 10 for 1 seconds. | `RIGHT|X|10` | `RIGHT|10|10` | SIM | 1613 | 38.1 | 1740 |
| `right_009` | `en` | `clean` | Turn right. | `RIGHT|X|X` | `RIGHT|50|2` | SIM | 1380 | 22.5 | 1448 |
| `right_010` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1415 | 25.9 | 1495 |
| `left_009` | `en` | `clean` | Turn left. | `LEFT|X|X` | `LEFT|50|2` | SIM | 1371 | 20.1 | 1432 |
| `right_011` | `pt` | `pt` | Vire para a direita por 2 segundos. | `RIGHT|X|2` | `RUN|2122222222` | NÃO | 1606 | 45.0 | 1749 |
| `left_010` | `pt` | `pt` | Vim mais 2 segundos para esquerda. | `LEFT|X|2` | `STOP|20|2` | NÃO | 1640 | 31.5 | 1745 |
| `left_011` | `pt` | `pt` | Viva esquerda 2 segundos. | `LEFT|X|2` | `BWD|25|2` | NÃO | 1373 | 30.4 | 1473 |
| `fwd_005` | `en` | `clean` | Go forward for once and | `FWD|X|X` | `FWD|50|2` | SIM | 1349 | 23.4 | 1422 |
| `right_012` | `en` | `clean` | Turn right for 3 seconds. | `RIGHT|X|3` | `RIGHT|30|3` | SIM | 1365 | 26.3 | 1448 |
| `fwd_006` | `en` | `clean` | Go forward for a few seconds. | `FWD|X|3` | `FWD|50|3` | SIM | 1388 | 26.3 | 1471 |
| `left_012` | `en` | `clean` | Turn left for more one second. | `LEFT|X|1` | `LEFT|25|1` | SIM | 1322 | 23.8 | 1398 |
| `left_013` | `en` | `clean` | Turn left for 5-6. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1384 | 24.3 | 1463 |
| `fwd_007` | `en` | `clean` | Go forward for 5-6. | `FWD|X|6` | `FWD|50|6` | SIM | 1292 | 26.8 | 1379 |
| `left_014` | `en` | `clean` | Don't left for 3 seconds. | `LEFT|X|3` | `LEFT|50|3` | SIM | 1340 | 24.7 | 1423 |
| `fwd_008` | `en` | `clean` | Move forward for 5 seconds. | `FWD|X|5` | `FWD||50|5` | NÃO | 1289 | 28.9 | 1379 |
| `left_015` | `en` | `clean` | Turn left for one second | `LEFT|X|1` | `LEFT|50|1` | SIM | 1246 | 20.9 | 1313 |
