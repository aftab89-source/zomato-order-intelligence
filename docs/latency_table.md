# Latency Test Results

Measured against the Docker container `zomato-api` (includes Docker networking overhead on Windows).
200 requests per endpoint, 10 warm-up calls not counted. Source: `reports/latency_results.json`.

| Endpoint | OK | Errors | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---|---|---|---|---|---|
| /predict/eta | 200 | 0 | 59.06 | 62.47 | 67.37 | 69.79 |
| /predict/cancel-risk | 200 | 0 | 58.89 | 62.19 | 63.45 | 63.76 |

Request log sample (last 20 lines): `docs/api_log_20.txt`
