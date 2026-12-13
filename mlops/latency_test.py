"""Task 4: latency test, 200 requests per prediction endpoint."""
import json, random, statistics, time
from datetime import datetime, timedelta
import requests

BASE = "http://127.0.0.1:8000"
ENDPOINTS = ["/predict/eta", "/predict/cancel-risk"]
N, WARMUP = 200, 10
random.seed(42)

def sample_order():
    ts = datetime(2026, 11, 1) + timedelta(minutes=random.randint(0, 30 * 24 * 60))
    return {
        "restaurant_id": random.randint(1, 50),
        "order_ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "city": random.choice(["Delhi", "Pune", "Mumbai", "Hyderabad", "Bengaluru"]),
        "items": random.randint(1, 8),
        "order_value_inr": round(random.uniform(100, 2000), 2),
        "distance_km": round(random.uniform(0.5, 12), 2),
        "rider_load": random.randint(0, 5),
        "weather": random.choice(["clear", "rain", "heavy_rain"]),
        "payment_mode": random.choice(["upi", "card", "cod", "wallet"]),
        "promo_used": random.choice([0, 1]),
    }

def pct(data, p):
    data = sorted(data)
    k = (len(data) - 1) * p / 100
    f = int(k); c = min(f + 1, len(data) - 1)
    return data[f] + (data[c] - data[f]) * (k - f)

session = requests.Session()
results = {"run_at": datetime.now().isoformat(timespec="seconds"), "n": N, "endpoints": {}}

for ep in ENDPOINTS:
    for _ in range(WARMUP):  # warm-up calls are not counted
        session.post(BASE + ep, json=sample_order())
    times, errors = [], 0
    for _ in range(N):
        t0 = time.perf_counter()
        r = session.post(BASE + ep, json=sample_order())
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 200:
            times.append(ms)
        else:
            errors += 1
    stats = {
        "ok": len(times), "errors": errors,
        "mean_ms": round(statistics.mean(times), 2),
        "p50_ms": round(pct(times, 50), 2),
        "p95_ms": round(pct(times, 95), 2),
        "p99_ms": round(pct(times, 99), 2),
        "max_ms": round(max(times), 2),
    }
    results["endpoints"][ep] = stats
    print(f"{ep:22s} ok={stats['ok']} err={errors} "
          f"p50={stats['p50_ms']}ms p95={stats['p95_ms']}ms p99={stats['p99_ms']}ms max={stats['max_ms']}ms")

with open("reports/latency_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved reports/latency_results.json")
