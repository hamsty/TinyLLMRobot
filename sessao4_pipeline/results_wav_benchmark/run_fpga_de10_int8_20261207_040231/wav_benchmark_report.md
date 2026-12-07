# Sessão 4 — Benchmark de Voz (.WAV, suporte a Wildcard `X`) — `fpga_de10` (`int8` / `pruned`)

- **Data:** `2026-12-07T04:03:35`
- **STT:** `faster-whisper (base, int8 CPU)` | **Tarefa:** `transcribe`
- **Clipes avaliados:** `41`
- **Válido:** `97.6%` | **Ação:** `92.7%` | **Match Exato (com `X`):** **`92.7%`**
- **Decomposição do Tempo de Reação:** STT = `1447.8 ms` | LLM HW = `41.2 ms` (TTFT `13.8 ms`) | Wall+UART = `93.4 ms` | **Reação Total = `1556.4 ms`**
- **Energia média chip FPGA:** `17.5 mJ/cmd`

## Desempenho por Categoria

| Categoria | N | Válido | Ação | Exato (c/ `X`) | Reação Média (ms) |
|---|---:|---:|---:|---:|---:|
| `clean` | 38 | 100.0% | 100.0% | 100.0% | 1564.2 |
| `pt` | 3 | 66.7% | 0.0% | 0.0% | 1458.1 |

## Resultados por Áudio

| ID | Idioma | Cat | Transcrição STT | Esperado | Obtido | Match | STT (ms) | LLM (ms) | Reação (ms) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| `fwd_001` | `en` | `clean` | Go forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1313 | 42.7 | 1425 |
| `stop_001` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1231 | 32.8 | 1311 |
| `left_001` | `en` | `clean` | Turn slowly to left, to 2 seconds. | `LEFT|25|2` | `LEFT|25|2` | SIM | 1294 | 43.6 | 1413 |
| `fwd_002` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1328 | 42.7 | 1437 |
| `left_002` | `en` | `clean` | Turn left for 2 seconds | `LEFT|X|2` | `LEFT|50|2` | SIM | 1851 | 38.1 | 1950 |
| `left_003` | `en` | `clean` | I need you to turn left for more 2 seconds. | `LEFT|X|2` | `LEFT|25|2` | SIM | 1496 | 44.7 | 1620 |
| `left_004` | `en` | `clean` | Darn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1336 | 38.5 | 1439 |
| `right_001` | `en` | `clean` | Turn right for 5 seconds. | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1240 | 42.7 | 1350 |
| `left_005` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1185 | 38.1 | 1284 |
| `right_002` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1272 | 42.2 | 1381 |
| `right_003` | `en` | `clean` | Turn your right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1190 | 42.7 | 1299 |
| `run_001` | `en` | `clean` | RUN! | `RUN|100|X` | `RUN|100|1` | SIM | 5809 | 36.9 | 5903 |
| `left_006` | `en` | `clean` | Turn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1436 | 38.1 | 1537 |
| `right_004` | `en` | `clean` | Doing right for one second. | `RIGHT|X|1` | `RIGHT|10|1` | SIM | 1346 | 42.7 | 1459 |
| `fwd_003` | `en` | `clean` | Go forward for 5th. | `FWD|X|X` | `FWD|50|5` | SIM | 1299 | 42.7 | 1408 |
| `bwd_001` | `en` | `clean` | Go fast back for 3 seconds. | `BWD|80|3` | `BWD|80|3` | SIM | 1270 | 43.2 | 1384 |
| `bwd_002` | `en` | `clean` | Go back for 3 seconds. | `BWD|X|3` | `BWD|30|3` | SIM | 1263 | 42.7 | 1374 |
| `bwd_003` | `en` | `clean` | Go back. | `BWD|X|X` | `BWD|50|2` | SIM | 1318 | 37.3 | 1412 |
| `left_007` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1337 | 38.1 | 1436 |
| `stop_002` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1361 | 32.8 | 1442 |
| `right_005` | `en` | `clean` | Turn the right for 5s | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1267 | 42.7 | 1381 |
| `fwd_004` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1354 | 42.7 | 1465 |
| `right_006` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1352 | 42.2 | 1458 |
| `right_007` | `en` | `clean` | Turn the range for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1378 | 42.7 | 1487 |
| `left_008` | `en` | `clean` | Turn left for 5 seconds. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1531 | 38.5 | 1635 |
| `right_008` | `en` | `clean` | Turn the average with the things to the 10 for 1 seconds. | `RIGHT|X|10` | `RIGHT|10|10` | SIM | 1500 | 59.3 | 1658 |
| `right_009` | `en` | `clean` | Turn right. | `RIGHT|X|X` | `RIGHT|50|2` | SIM | 1215 | 37.3 | 1308 |
| `right_010` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1332 | 42.2 | 1438 |
| `left_009` | `en` | `clean` | Turn left. | `LEFT|X|X` | `LEFT|50|2` | SIM | 1353 | 33.2 | 1442 |
| `right_011` | `pt` | `pt` | Vire para a direita por 2 segundos. | `RIGHT|X|2` | `RUN|2152` | NÃO | 1331 | 45.2 | 1459 |
| `left_010` | `pt` | `pt` | Vim mais 2 segundos para esquerda. | `LEFT|X|2` | `STOP|20|2` | NÃO | 1373 | 49.5 | 1519 |
| `left_011` | `pt` | `pt` | Viva esquerda 2 segundos. | `LEFT|X|2` | `BWD|25|2` | NÃO | 1268 | 48.4 | 1396 |
| `fwd_005` | `en` | `clean` | Go forward for once and | `FWD|X|X` | `FWD|50|2` | SIM | 1288 | 38.1 | 1389 |
| `right_012` | `en` | `clean` | Turn right for 3 seconds. | `RIGHT|X|3` | `RIGHT|30|3` | SIM | 1310 | 42.7 | 1431 |
| `fwd_006` | `en` | `clean` | Go forward for a few seconds. | `FWD|X|3` | `FWD|50|3` | SIM | 1253 | 42.7 | 1363 |
| `left_012` | `en` | `clean` | Turn left for more one second. | `LEFT|X|1` | `LEFT|25|1` | SIM | 1365 | 38.5 | 1469 |
| `left_013` | `en` | `clean` | Turn left for 5-6. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1335 | 39.0 | 1439 |
| `fwd_007` | `en` | `clean` | Go forward for 5-6. | `FWD|X|6` | `FWD|50|6` | SIM | 1352 | 43.2 | 1468 |
| `left_014` | `en` | `clean` | Don't left for 3 seconds. | `LEFT|X|3` | `LEFT|50|3` | SIM | 1351 | 39.5 | 1463 |
| `fwd_008` | `en` | `clean` | Move forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1385 | 42.7 | 1498 |
| `left_015` | `en` | `clean` | Turn left for one second | `LEFT|X|1` | `LEFT|50|1` | SIM | 1292 | 34.0 | 1382 |
