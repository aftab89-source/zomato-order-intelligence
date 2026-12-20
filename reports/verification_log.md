
## Task 4b: Latency re-test after retrain (2026-12-20)
- Script: mlops/latency_test.py (200 requests per endpoint, 10 warm-up calls not counted), against Docker container zomato-api rebuilt 2026-12-20 10:10 UTC with the retrained models from commit e00530e
- /predict/eta: 200/200 OK, p50 22.85 ms, p95 27.98 ms, p99 47.86 ms, max 107.15 ms
- /predict/cancel-risk: 200/200 OK, p50 24.21 ms, p95 31.99 ms, p99 48.96 ms, max 78.27 ms
- Note: p50 fell from about 59 ms to about 23 ms compared with the previous Docker run. The fresh Docker Desktop restart probably explains part of that. The ETA max of 107 ms is a single outlier, since p99 is 47.86 ms.
