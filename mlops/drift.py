"""Drift detection: KS test and PSI for six numeric inputs plus a four-category weather PSI.
Reference = data/train.csv. Compared with (a) data/test.csv and (b) a shifted copy of the test set."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
# Columns your Part B leakage register excluded from the model. Edit this to match your register.
NOT_MODEL_FEATURES = {"prep_time_min", "rider_load"}
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4
SEED = 42


def flag(psi):
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def psi_from_shares(expected, actual):
    expected = np.where(expected == 0, EPS, expected)
    actual = np.where(actual == 0, EPS, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(ref, cur):
    """10 quantile bins from the reference; duplicate edges dropped; outer edges are open."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    interior = edges[1:-1]                     # outer bins run to -inf and +inf
    n_bins = len(interior) + 1
    if n_bins == 1:
        return 0.0, 1                          # one bin means PSI is 0 by definition
    exp = np.bincount(np.searchsorted(interior, ref, side="right"), minlength=n_bins) / len(ref)
    act = np.bincount(np.searchsorted(interior, cur, side="right"), minlength=n_bins) / len(cur)
    return psi_from_shares(exp, act), n_bins


def weather_shares(series):
    s = series.fillna("missing")
    return np.array([(s == c).mean() for c in WEATHER_CATS])


def shift_test(test):
    """distance_km + 4, and random non-heavy_rain rows (missing included) relabelled until heavy_rain = 25%."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = int(round(0.25 * len(shifted)))
    is_heavy = shifted["weather"] == "heavy_rain"
    need = target - int(is_heavy.sum())
    rng = np.random.default_rng(SEED)
    pick = rng.choice(shifted.index[~is_heavy].to_numpy(), size=need, replace=False)
    shifted.loc[pick, "weather"] = "heavy_rain"
    print(f"Shift: heavy_rain {int(is_heavy.sum())} -> {target} rows ({need} relabelled)")
    return shifted


def drift_table(ref, cur, title):
    lines = [f"### {title}", "",
             "| Feature | Model feature? | Bins | KS stat | KS p-value | PSI | Flag |",
             "|---|---|---|---|---|---|---|"]
    for col in NUMERIC:
        r, c = ref[col].dropna().to_numpy(), cur[col].dropna().to_numpy()
        ks = ks_2samp(r, c)
        psi, bins = numeric_psi(r, c)
        model = "not a model feature" if col in NOT_MODEL_FEATURES else "yes"
        lines.append(f"| {col} | {model} | {bins} | {ks.statistic:.4f} | {ks.pvalue:.4g} | {psi:.4f} | {flag(psi)} |")
    w_psi = psi_from_shares(weather_shares(ref["weather"]), weather_shares(cur["weather"]))
    lines.append(f"| weather (4 categories) | yes | 4 | - | - | {w_psi:.4f} | {flag(w_psi)} |")
    return "\n".join(lines)


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    print(f"Missing weather: train {train['weather'].isna().sum()}/{len(train)}, "
          f"test {test['weather'].isna().sum()}/{len(test)}")
    report = "\n\n".join([
        drift_table(train, test, "(a) Reference train.csv vs test.csv"),
        drift_table(train, shift_test(test), "(b) Reference train.csv vs shifted test"),
    ])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift_tables.md").write_text(report, encoding="utf-8")
    print(report)
    print("Saved reports/drift_tables.md")


if __name__ == "__main__":
    main()
