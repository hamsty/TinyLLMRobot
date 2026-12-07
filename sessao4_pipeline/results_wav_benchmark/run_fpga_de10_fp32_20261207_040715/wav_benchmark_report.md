# Sessão 4 — Benchmark de Voz (.WAV, suporte a Wildcard `X`) — `fpga_de10` (`fp32` / `pruned`)

- **Data:** `2026-12-07T04:08:19`
- **STT:** `faster-whisper (base, int8 CPU)` | **Tarefa:** `transcribe`
- **Clipes avaliados:** `41`
- **Válido:** `97.6%` | **Ação:** `92.7%` | **Match Exato (com `X`):** **`90.2%`**
- **Decomposição do Tempo de Reação:** STT = `1349.1 ms` | LLM HW = `156.9 ms` (TTFT `49.2 ms`) | Wall+UART = `208.9 ms` | **Reação Total = `1560.7 ms`**
- **Energia média chip FPGA:** `66.9 mJ/cmd`

## Desempenho por Categoria

| Categoria | N | Válido | Ação | Exato (c/ `X`) | Reação Média (ms) |
|---|---:|---:|---:|---:|---:|
| `clean` | 38 | 100.0% | 100.0% | 97.4% | 1555.3 |
| `pt` | 3 | 66.7% | 0.0% | 0.0% | 1629.1 |

## Resultados por Áudio

| ID | Idioma | Cat | Transcrição STT | Esperado | Obtido | Match | STT (ms) | LLM (ms) | Reação (ms) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| `fwd_001` | `en` | `clean` | Go forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1184 | 163.6 | 1404 |
| `stop_001` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1137 | 129.5 | 1304 |
| `left_001` | `en` | `clean` | Turn slowly to left, to 2 seconds. | `LEFT|25|2` | `LEFT|25|2` | SIM | 1251 | 164.4 | 1476 |
| `fwd_002` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1181 | 163.6 | 1401 |
| `left_002` | `en` | `clean` | Turn left for two seconds | `LEFT|X|2` | `LEFT|50|2` | SIM | 1741 | 130.7 | 1916 |
| `left_003` | `en` | `clean` | I need you to turn left for more 2 seconds. | `LEFT|X|2` | `LEFT|25|2` | SIM | 1260 | 165.4 | 1492 |
| `left_004` | `en` | `clean` | Darn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1195 | 147.3 | 1393 |
| `right_001` | `en` | `clean` | Turn right for 5 seconds. | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1179 | 163.6 | 1399 |
| `left_005` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1192 | 146.8 | 1388 |
| `right_002` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1160 | 163.1 | 1378 |
| `right_003` | `en` | `clean` | Turn your right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1211 | 163.6 | 1431 |
| `run_001` | `en` | `clean` | RUN! | `RUN|100|X` | `RUN|100|1` | SIM | 4047 | 145.7 | 4235 |
| `left_006` | `en` | `clean` | Turn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1204 | 146.8 | 1400 |
| `right_004` | `en` | `clean` | Doing right for one second. | `RIGHT|X|1` | `RIGHT|10|1` | SIM | 1407 | 163.6 | 1626 |
| `fwd_003` | `en` | `clean` | Go forward for 5th. | `FWD|X|X` | `FWD|50|5` | SIM | 1404 | 163.6 | 1626 |
| `bwd_001` | `en` | `clean` | Go fast back for 3 seconds. | `BWD|80|3` | `BWD|30|3` | NÃO | 1425 | 164.0 | 1648 |
| `bwd_002` | `en` | `clean` | Go back for 3 seconds. | `BWD|X|3` | `BWD|30|3` | SIM | 1273 | 163.6 | 1494 |
| `bwd_003` | `en` | `clean` | Go back. | `BWD|X|X` | `BWD|50|2` | SIM | 1198 | 146.1 | 1388 |
| `left_007` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1169 | 146.8 | 1365 |
| `stop_002` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1239 | 129.5 | 1406 |
| `right_005` | `en` | `clean` | Turn the right for 5s | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1265 | 163.6 | 1485 |
| `fwd_004` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1255 | 163.5 | 1475 |
| `right_006` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1213 | 163.1 | 1429 |
| `right_007` | `en` | `clean` | Turn the range for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1261 | 163.6 | 1482 |
| `left_008` | `en` | `clean` | Turn left for 5 seconds. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1242 | 147.3 | 1441 |
| `right_008` | `en` | `clean` | Turn the average with the things to the 10 for 1 seconds. | `RIGHT|X|10` | `RIGHT|10|10` | SIM | 1308 | 216.3 | 1612 |
| `right_009` | `en` | `clean` | Turn right. | `RIGHT|X|X` | `RIGHT|50|2` | SIM | 1164 | 146.1 | 1353 |
| `right_010` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1269 | 163.1 | 1486 |
| `left_009` | `en` | `clean` | Turn left. | `LEFT|X|X` | `LEFT|50|2` | SIM | 1270 | 129.9 | 1440 |
| `right_011` | `pt` | `pt` | Vire para a direita por 2 segundos. | `RIGHT|X|2` | `RUN|2152` | NÃO | 1239 | 166.0 | 1475 |
| `left_010` | `pt` | `pt` | Vim mais 2 segundos para esquerda. | `LEFT|X|2` | `STOP|20|2` | NÃO | 1524 | 182.4 | 1782 |
| `left_011` | `pt` | `pt` | Viva esquerda 2 segundos. | `LEFT|X|2` | `BWD|25|2` | NÃO | 1379 | 181.3 | 1630 |
| `fwd_005` | `en` | `clean` | Go forward for once and | `FWD|X|X` | `FWD|50|2` | SIM | 1247 | 146.9 | 1444 |
| `right_012` | `en` | `clean` | Turn right for 3 seconds. | `RIGHT|X|3` | `RIGHT|30|3` | SIM | 1269 | 163.6 | 1489 |
| `fwd_006` | `en` | `clean` | Go forward for a few seconds. | `FWD|X|3` | `FWD|50|3` | SIM | 1402 | 163.6 | 1622 |
| `left_012` | `en` | `clean` | Turn left for more one second. | `LEFT|X|1` | `LEFT|25|1` | SIM | 1410 | 147.3 | 1609 |
| `left_013` | `en` | `clean` | Turn left for 5-6. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1310 | 147.7 | 1513 |
| `fwd_007` | `en` | `clean` | Go forward for 5-6. | `FWD|X|6` | `FWD|50|6` | SIM | 1272 | 164.0 | 1495 |
| `left_014` | `en` | `clean` | Don't left for 3 seconds. | `LEFT|X|3` | `LEFT|50|3` | SIM | 1462 | 148.2 | 1668 |
| `fwd_008` | `en` | `clean` | Move forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1276 | 163.6 | 1497 |
| `left_015` | `en` | `clean` | Turn left for one second | `LEFT|X|1` | `LEFT|50|1` | SIM | 1219 | 130.7 | 1395 |
