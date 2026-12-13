"""Counter, gauge and latency distribution + JSON-line prediction log (no request bodies)."""
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"


class Metrics:
    def __init__(self):
        self.total_predictions = 0                 # counter
        self.total_errors = 0                      # counter
        self.recent_flags = deque(maxlen=100)      # gauge source: last 100 cancel-risk flags
        self.latencies_ms = []                     # distribution

    def record(self, latency_ms, flag=None):
        self.total_predictions += 1
        self.latencies_ms.append(latency_ms)
        if flag is not None:
            self.recent_flags.append(int(flag))

    def error(self):
        self.total_errors += 1

    def flagged_share(self):
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def snapshot(self):
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "flagged_share_last_100": self.flagged_share(),
            "latency_ms": {f"p{q}": float(np.percentile(lat, q)) for q in (50, 95, 99)},
        }


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per prediction. Never the request body, personal data or keys."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    line = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(latency_ms, 3),
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
