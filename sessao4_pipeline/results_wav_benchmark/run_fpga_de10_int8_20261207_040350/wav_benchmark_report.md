# Sessão 4 — Benchmark de Voz (.WAV, suporte a Wildcard `X`) — `fpga_de10` (`int8` / `pruned`)

- **Data:** `2026-12-07T04:04:49`
- **STT:** `faster-whisper (base, int8 CPU)` | **Tarefa:** `transcribe`
- **Clipes avaliados:** `41`
- **Válido:** `97.6%` | **Ação:** `92.7%` | **Match Exato (com `X`):** **`92.7%`**
- **Decomposição do Tempo de Reação:** STT = `1348.1 ms` | LLM HW = `41.1 ms` (TTFT `13.7 ms`) | Wall+UART = `92.8 ms` | **Reação Total = `1443.6 ms`**
- **Energia média chip FPGA:** `17.5 mJ/cmd`

## Desempenho por Categoria

| Categoria | N | Válido | Ação | Exato (c/ `X`) | Reação Média (ms) |
|---|---:|---:|---:|---:|---:|
| `clean` | 38 | 100.0% | 100.0% | 100.0% | 1457.2 |
| `pt` | 3 | 66.7% | 0.0% | 0.0% | 1271.3 |

## Resultados por Áudio

| ID | Idioma | Cat | Transcrição STT | Esperado | Obtido | Match | STT (ms) | LLM (ms) | Reação (ms) |
|---|---|---|---|---|---|---:|---:|---:|---:|
| `fwd_001` | `en` | `clean` | Go forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1244 | 42.7 | 1343 |
| `stop_001` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1354 | 32.8 | 1425 |
| `left_001` | `en` | `clean` | Turn slowly to left, to 2 seconds. | `LEFT|25|2` | `LEFT|25|2` | SIM | 1572 | 43.6 | 1678 |
| `fwd_002` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1372 | 42.7 | 1472 |
| `left_002` | `en` | `clean` | Turn left for two seconds | `LEFT|X|2` | `LEFT|50|2` | SIM | 2019 | 34.0 | 2097 |
| `left_003` | `en` | `clean` | I need you to turn left for more 2 seconds. | `LEFT|X|2` | `LEFT|25|2` | SIM | 1463 | 44.7 | 1574 |
| `left_004` | `en` | `clean` | Darn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1363 | 38.5 | 1453 |
| `right_001` | `en` | `clean` | Turn right for 5 seconds. | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1282 | 42.7 | 1382 |
| `left_005` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1439 | 38.1 | 1527 |
| `right_002` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1475 | 42.2 | 1572 |
| `right_003` | `en` | `clean` | Turn your right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1437 | 42.7 | 1537 |
| `run_001` | `en` | `clean` | RUN! | `RUN|100|X` | `RUN|100|1` | SIM | 3665 | 36.9 | 3743 |
| `left_006` | `en` | `clean` | Turn left for one second. | `LEFT|X|1` | `LEFT|50|1` | SIM | 1323 | 38.1 | 1410 |
| `right_004` | `en` | `clean` | Doing right for one second. | `RIGHT|X|1` | `RIGHT|10|1` | SIM | 1216 | 42.7 | 1314 |
| `fwd_003` | `en` | `clean` | Go forward for 5th. | `FWD|X|X` | `FWD|50|5` | SIM | 1321 | 42.7 | 1419 |
| `bwd_001` | `en` | `clean` | Go fast back for 3 seconds. | `BWD|80|3` | `BWD|80|3` | SIM | 1229 | 43.2 | 1331 |
| `bwd_002` | `en` | `clean` | Go back for 3 seconds. | `BWD|X|3` | `BWD|30|3` | SIM | 1278 | 42.7 | 1376 |
| `bwd_003` | `en` | `clean` | Go back. | `BWD|X|X` | `BWD|50|2` | SIM | 1203 | 37.3 | 1284 |
| `left_007` | `en` | `clean` | Turn left for 5 seconds | `LEFT|X|5` | `LEFT|50|5` | SIM | 1202 | 38.1 | 1290 |
| `stop_002` | `en` | `clean` | Stop! | `STOP|0|0` | `STOP|0|0` | SIM | 1216 | 32.8 | 1286 |
| `right_005` | `en` | `clean` | Turn the right for 5s | `RIGHT|X|5` | `RIGHT|50|5` | SIM | 1138 | 42.7 | 1236 |
| `fwd_004` | `en` | `clean` | Go forward for 5s. | `FWD|X|5` | `FWD|50|5` | SIM | 1207 | 42.7 | 1304 |
| `right_006` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1250 | 42.2 | 1345 |
| `right_007` | `en` | `clean` | Turn the range for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1195 | 42.7 | 1294 |
| `left_008` | `en` | `clean` | Turn left for 5 seconds. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1183 | 38.5 | 1274 |
| `right_008` | `en` | `clean` | Turn the average with the things to the 10 for 1 seconds. | `RIGHT|X|10` | `RIGHT|10|10` | SIM | 1191 | 59.3 | 1338 |
| `right_009` | `en` | `clean` | Turn right. | `RIGHT|X|X` | `RIGHT|50|2` | SIM | 1184 | 37.3 | 1266 |
| `right_010` | `en` | `clean` | Turn right for two seconds. | `RIGHT|X|2` | `RIGHT|50|2` | SIM | 1123 | 42.2 | 1218 |
| `left_009` | `en` | `clean` | Turn left. | `LEFT|X|X` | `LEFT|50|2` | SIM | 1132 | 33.2 | 1205 |
| `right_011` | `pt` | `pt` | Vire para a direita por 2 segundos. | `RIGHT|X|2` | `RUN|2152` | NÃO | 1135 | 45.2 | 1249 |
| `left_010` | `pt` | `pt` | Vim mais 2 segundos para esquerda. | `LEFT|X|2` | `STOP|20|2` | NÃO | 1234 | 49.5 | 1355 |
| `left_011` | `pt` | `pt` | Viva esquerda 2 segundos. | `LEFT|X|2` | `BWD|25|2` | NÃO | 1094 | 48.4 | 1210 |
| `fwd_005` | `en` | `clean` | Go forward for once and | `FWD|X|X` | `FWD|50|2` | SIM | 1138 | 38.1 | 1225 |
| `right_012` | `en` | `clean` | Turn right for 3 seconds. | `RIGHT|X|3` | `RIGHT|30|3` | SIM | 1132 | 42.7 | 1232 |
| `fwd_006` | `en` | `clean` | Go forward for a few seconds. | `FWD|X|3` | `FWD|50|3` | SIM | 1324 | 42.7 | 1423 |
| `left_012` | `en` | `clean` | Turn left for more one second. | `LEFT|X|1` | `LEFT|25|1` | SIM | 1262 | 38.5 | 1352 |
| `left_013` | `en` | `clean` | Turn left for 5-6. | `LEFT|X|5` | `LEFT|50|5` | SIM | 1212 | 39.0 | 1307 |
| `fwd_007` | `en` | `clean` | Go forward for 5-6. | `FWD|X|6` | `FWD|50|6` | SIM | 1491 | 43.2 | 1592 |
| `left_014` | `en` | `clean` | Don't left for 3 seconds. | `LEFT|X|3` | `LEFT|50|3` | SIM | 1491 | 39.5 | 1588 |
| `fwd_008` | `en` | `clean` | Move forward for 5 seconds. | `FWD|X|5` | `FWD|50|5` | SIM | 1251 | 42.7 | 1350 |
| `left_015` | `en` | `clean` | Turn left for one second | `LEFT|X|1` | `LEFT|50|1` | SIM | 1231 | 34.0 | 1310 |
