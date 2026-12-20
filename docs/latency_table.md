# Latency Test Results

Measured against the Docker container `zomato-api` (includes Docker networking overhead on Windows).
200 requests per endpoint, 10 warm-up calls not counted. Source: `reports/latency_results.json`.

| Endpoint | OK | Errors | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| /predict/eta | 200 | 0 | 22.85 | 27.98 | 47.86 | 107.15 |
| /predict/cancel-risk | 200 | 0 | 24.21 | 31.99 | 48.96 | 78.27 |

Request log sample (last 20 lines): `docs/api_log_20.txt`
