# System profile

CPU and GPU usage during the gate (`scripts/gate.sh` samples every 2 s with `scripts/system_profile.py`); do not edit by hand. A GPU column is `-` when `nvidia-smi` reported nothing. Look for rising memory or CPU peaks across rows: that is a resource regression.

```mermaid
xychart-beta
    title "CPU peak per gate run"
    x-axis ["b2cd83a", "60d2506", "727b460", "c7d4d8b", "c7d4d8b", "c7d4d8b", "c7d4d8b", "c7d4d8b", "38c1771", "38c1771", "38c1771", "38c1771"]
    y-axis "percent" 0 --> 121
    bar [91.9, 92.4, 99.8, 99.7, 93.4, 99.9, 93.6, 95.0, 99.0, 91.4, 98.3, 97.2]
```

<!-- profile:begin -->
| when | commit | label | seconds | CPU avg % | CPU peak % | memory peak MiB | GPU avg % | GPU peak % | GPU memory peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-30 07:56 | `38c1771` | gate | 1710 | 50.7 | 97.2 | 13879 | 1.0 | 42.0 | 334 |
| 2026-11-30 07:21 | `38c1771` | gate | 1522 | 41.7 | 98.3 | 11965 | 1.1 | 32.0 | 334 |
| 2026-11-30 06:52 | `38c1771` | gate | 1370 | 34.6 | 91.4 | 10862 | 1.2 | 31.0 | 398 |
| 2026-11-30 06:26 | `38c1771` | gate | 1715 | 45.3 | 99.0 | 12041 | 1.0 | 33.0 | 269 |
| 2026-11-26 10:38 | `c7d4d8b` | gate | 1520 | 41.1 | 95.0 | 8409 | 1.2 | 34.0 | 333 |
| 2026-11-26 10:08 | `c7d4d8b` | gate | 1509 | 42.8 | 93.6 | 8940 | 1.4 | 35.0 | 207 |
| 2026-11-26 07:32 | `c7d4d8b` | gate | 1406 | 41.0 | 99.9 | 9553 | 1.2 | 38.0 | 207 |
| 2026-11-26 07:07 | `c7d4d8b` | gate | 1390 | 38.3 | 93.4 | 8530 | 1.4 | 35.0 | 207 |
| 2026-11-26 06:44 | `c7d4d8b` | gate | 1546 | 41.4 | 99.7 | 9112 | 1.2 | 33.0 | 207 |
| 2026-11-25 18:14 | `727b460` | gate | 1425 | 40.6 | 99.8 | 11171 | 1.1 | 33.0 | 205 |
| 2026-11-25 17:28 | `60d2506` | gate | 1331 | 34.0 | 92.4 | 12310 | 1.3 | 33.0 | 207 |
| 2026-11-25 16:39 | `b2cd83a` | gate | 1517 | 39.4 | 91.9 | 11837 | 1.3 | 35.0 | 207 |
<!-- profile:end -->

<!-- load:begin -->
Load tests, measured 2026-11-25 17:50 on `727b460` (debug; heavy runs included build; `scripts/load_profile.py run`). Latency is per request, from connect to the last byte; a refusal is the documented 503 past the in-flight cap.

| name | clients | requests | ok | refused | seconds | rps | p50_ms | p95_ms | p99_ms | max_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| json-server-heavy | 96 | 3840 | 3812 | 28 | 1.39 | 2756 | 34.2 | 36.8 | 43.9 | 51.2 |
| json-server | 48 | 192 | 192 | 0 | 0.14 | 1408 | 32.5 | 37.7 | 38.1 | 38.3 |
| connection-cap | 16 | 32 | 0 | 32 | 0.01 | 5199 | 0.6 | 5.0 | 5.0 | 5.0 |
| connection-cap-after | 4 | 32 | 32 | 0 | 0.08 | 393 | 10.1 | 10.2 | 10.2 | 10.2 |
| gui-api-heavy | 96 | 3840 | 3840 | 0 | 1.41 | 2732 | 30.6 | 63.6 | 84.5 | 124.4 |
| gui-api | 32 | 192 | 192 | 0 | 0.10 | 1963 | 10.1 | 36.8 | 40.9 | 41.3 |
<!-- load:end -->
