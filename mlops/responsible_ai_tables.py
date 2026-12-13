"""Fairness table per city and human-oversight bands for cancel risk, using test.csv.
Run from the repo root: $env:PYTHONPATH="src;."; python mlops/responsible_ai_tables.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

test = pd.read_csv(ROOT / "data" / "test.csv")
pipe = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
thr = float(json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"])

y = test["cancelled"].to_numpy()
p = pipe.predict_proba(test)[:, 1]
flag = (p >= thr).astype(int)

# Fairness: five numbers per city
rows = []
for city, idx in test.groupby("city").indices.items():
    yi, fi = y[idx], flag[idx]
    tp = int(((yi == 1) & (fi == 1)).sum())
    rows.append({
        "city": city,
        "orders": len(idx),
        "actual_cancel_rate": yi.mean(),
        "flag_rate": fi.mean(),
        "precision": tp / fi.sum() if fi.sum() else 0.0,
        "recall": tp / yi.sum() if yi.sum() else 0.0,
    })
fair = pd.DataFrame(rows).sort_values("city")

lines = [f"### Fairness by city (test set, threshold {thr:.3f})", "",
         "| City | Orders | Actual cancel rate | Flag rate | Precision | Recall |",
         "|---|---|---|---|---|---|"]
for r in fair.itertuples():
    lines.append(f"| {r.city} | {r.orders} | {r.actual_cancel_rate:.3f} | {r.flag_rate:.3f} "
                 f"| {r.precision:.3f} | {r.recall:.3f} |")
ratio = fair.flag_rate.min() / fair.flag_rate.max() if fair.flag_rate.max() else 1.0
lines += ["", "| Fairness measure | Value | Rule of thumb |", "|---|---|---|",
          f"| Flag-rate ratio (min / max city) | {ratio:.3f} | 0.8 or more is acceptable |",
          f"| Recall gap (max - min city) | {fair.recall.max() - fair.recall.min():.3f} | 0.10 or less is acceptable |",
          f"| Precision gap (max - min city) | {fair.precision.max() - fair.precision.min():.3f} | 0.10 or less is acceptable |"]

# Human oversight: three risk bands
high_cut = max(thr, float(np.quantile(p, 0.95)))
bands = [("Low", p < thr, "No action; order proceeds normally"),
         ("Medium", (p >= thr) & (p < high_cut), "Automatic check-in message to the customer; rider assignment unchanged"),
         ("High", p >= high_cut, "Human agent reviews before rider dispatch")]
lines += ["", f"### Human oversight bands (medium starts at {thr:.3f}, high at {high_cut:.3f})", "",
          "| Band | Action | Orders per 1,000 | Actual cancel rate in band |", "|---|---|---|---|"]
for name, mask, action in bands:
    rate = y[mask].mean() if mask.sum() else 0.0
    lines.append(f"| {name} | {action} | {1000 * mask.mean():.0f} | {rate:.3f} |")

out = "\n".join(lines)
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "responsible_ai_tables.md").write_text(out, encoding="utf-8")
print(out)
print("Saved reports/responsible_ai_tables.md")
