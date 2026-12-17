"""Part E Task 3 - release gates.
Run from repo root:
  $env:PYTHONPATH="src;."; python mlops/pipeline_gates.py
  $env:PYTHONPATH="src;."; python mlops/pipeline_gates.py --train data/train_constant.csv   (deliberate fail)
Exit 0 = all gates pass, exit 1 = release blocked."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, mean_squared_error  # noqa: E402

# Order-time input columns checked for constant values
INPUT_COLS = ["city", "items", "order_value_inr", "distance_km", "rider_load",
              "weather", "payment_mode", "promo_used"]


def data_quality_gate(df, pipe, min_minority):
    reasons = []
    X = pipe[:-1].transform(df)                       # build_features + imputation/encoding
    X = np.asarray(X, dtype=float)
    if np.isnan(X).sum() > 0:
        reasons.append(f"{int(np.isnan(X).sum())} missing values after imputation")
    expected = pipe[-1].n_features_in_
    if X.shape[1] != expected:
        reasons.append(f"feature count {X.shape[1]} != expected {expected}")
    if set(df["cancelled"].dropna().unique()) - {0, 1}:
        reasons.append("cancelled target is not binary")
    const = [c for c in INPUT_COLS if df[c].nunique(dropna=True) <= 1]
    if const:
        reasons.append(f"constant feature(s): {const}")
    share = df["cancelled"].mean()
    if share < min_minority:
        reasons.append(f"minority share {share:.3%} < {min_minority:.0%}")
    detail = f"features={X.shape[1]}/{expected}, minority share={share:.3%}"
    return not reasons, reasons, detail


def model_gate(train, test, eta, cancel):
    reasons = []
    done = test[test["delivery_time_min"].notna() & (test["cancelled"] == 0)]
    y = done["delivery_time_min"]
    rmse = mean_squared_error(y, eta.predict(done)) ** 0.5
    tr = train[train["delivery_time_min"].notna() & (train["cancelled"] == 0)]
    base = mean_squared_error(y, np.full(len(y), tr["delivery_time_min"].mean())) ** 0.5
    if rmse > 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.3f} not 30% below baseline {base:.3f}")
    p = cancel.predict_proba(test)[:, 1]
    if np.isnan(p).any():
        reasons.append("NaN in predicted probabilities")
    pos = test["cancelled"].mean()
    pr_auc = average_precision_score(test["cancelled"], np.nan_to_num(p))
    if pr_auc < 2 * pos:
        reasons.append(f"PR-AUC {pr_auc:.3f} < 2 x positive rate {2 * pos:.3f}")
    detail = (f"ETA RMSE={rmse:.3f} vs baseline {base:.3f} (limit {0.7 * base:.3f}); "
              f"PR-AUC={pr_auc:.3f} vs 2 x positive rate {2 * pos:.3f}")
    return not reasons, reasons, detail, p


def output_gate(test, eta, p, threshold):
    reasons = []
    labels = (p >= threshold).astype(int)
    if set(np.unique(labels)) - {0, 1}:
        reasons.append("cancel labels not only 0/1")
    e = eta.predict(test)
    if (e <= 0).any():
        reasons.append(f"{int((e <= 0).sum())} ETA predictions not positive")
    return not reasons, reasons, f"labels={sorted(map(int, np.unique(labels)))}, min ETA={e.min():.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    # Configurable: cancellation is naturally rare, so the 5% floor can be relaxed
    ap.add_argument("--min-minority", type=float, default=0.05)
    args = ap.parse_args()

    train = pd.read_csv(ROOT / args.train)
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    thr = float(json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"])

    results = []
    ok1, r1, d1 = data_quality_gate(train, cancel, args.min_minority)
    results.append(("data_quality", ok1, r1, d1))
    ok2, r2, d2, p = model_gate(train, test, eta, cancel)
    results.append(("model", ok2, r2, d2))
    ok3, r3, d3 = output_gate(test, eta, p, thr)
    results.append(("output", ok3, r3, d3))

    print(f"train file: {args.train}")
    for name, ok, reasons, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        for r in reasons:
            print(f"       reason: {r}")
    passed = all(ok for _, ok, _, _ in results)
    print("RELEASE", "ALLOWED" if passed else "BLOCKED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
