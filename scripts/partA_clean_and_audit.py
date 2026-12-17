"""Part A: clean, split, flag outliers, impute, merge, NumPy check, EDA, hypothesis tests.
Run from repo root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/orders_clean.csv, data/train.csv, data/test.csv, data/train_imputed.csv,
data/test_imputed.csv and reports/partA_data_audit.md.
All statistics are learned on the TRAINING set only; the test set is never used for them.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (check_clean, clean_orders, flag_outliers,
                          impute_train_test, load_raw, missing_count)

SEED, ALPHA = 42, 0.05


def md(df, index=True, digits=3):
    """DataFrame -> Markdown table (no extra packages)."""
    d = df.reset_index() if index else df.copy()
    d = d.round(digits)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep] + rows)


def decide(p, reject_msg, keep_msg):
    return (f"p = {p:.4g} lt 0.05, reject H0. " + reject_msg) if p < ALPHA \
        else (f"p = {p:.4g} gte 0.05, fail to reject H0. " + keep_msg)


# ---------- Tasks 2-3: clean + assertions ----------
raw = load_raw()
clean, log, dq = clean_orders(raw)
check_clean(clean)
print("cleaning log (rows, missing):", [(r[1], r[2]) for r in log])
print(f"cleaned rows: {len(clean)}")
clean.to_csv("data/orders_clean.csv", index=False)

# ---------- Task 4: split BEFORE any statistics ----------
train, test = train_test_split(clean, test_size=0.2, random_state=SEED,
                               stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
log.append(["Split: train (80%, seed 42, stratified on cancelled)", len(train), missing_count(train)])
log.append(["Split: test (20%)", len(test), missing_count(test)])

train, test, (lo, hi) = flag_outliers(train, test)
n_out_tr, n_out_te = int(train["is_value_outlier"].sum()), int(test["is_value_outlier"].sum())
log.append([f"Outlier flag train: {n_out_tr} flagged, kept (fences {lo:.1f} to {hi:.1f}, from train)",
            len(train), missing_count(train)])
log.append([f"Outlier flag test: {n_out_te} flagged, kept (train fences)", len(test), missing_count(test)])
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

tr_imp, te_imp, fill = impute_train_test(train, test)
log.append(["Imputation train (train medians + mode)", len(tr_imp), missing_count(tr_imp)])
log.append(["Imputation test (same train values)", len(te_imp), missing_count(te_imp)])
tr_imp.to_csv("data/train_imputed.csv", index=False)
te_imp.to_csv("data/test_imputed.csv", index=False)
print(f"train {len(train)} / test {len(test)}; outliers flagged train {n_out_tr}, test {n_out_te}")
print(f"missing after imputation: train {missing_count(tr_imp)}, test {missing_count(te_imp)}")

# ---------- Task 5: merge with named indicators ----------
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv")
rest = rest.drop(columns=[c for c in ["city"] if c in rest.columns])
cust = cust.drop(columns=[c for c in ["city"] if c in cust.columns])
m = tr_imp.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant",
                 suffixes=("", "_rest"))
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer",
            suffixes=("", "_cust"))
assert (m["_merge_restaurant"] == "left_only").sum() == 0, "unmatched restaurants"
assert (m["_merge_customer"] == "left_only").sum() == 0, "unmatched customers"
print(f"merge: {len(m)} rows, 0 left_only in both indicators")

cw = m.groupby(["city", "weather"]).agg(
    mean_delivery_min=("delivery_time_min", "mean"),
    orders=("delivery_time_min", "size"),
    cancel_rate=("cancelled", "mean"),
)
pct60 = m.groupby("city")["delivery_time_min"].agg(lambda s: (s > 60).mean() * 100)
pct60.name = "pct_over_60_min"

# ---------- Task 6: NumPy recomputation, no row loops ----------
d = m["delivery_time_min"].to_numpy(dtype=float)
c = m["city"].to_numpy().astype(str)
w = m["weather"].to_numpy().astype(str)
cities, weathers = np.unique(c), np.unique(w)
C = c[:, None] == cities[None, :]            # n x 5 city mask
W = w[:, None] == weathers[None, :]          # n x 3 weather mask
assert C.shape[1] == 5 and W.shape[1] == 3
valid = ~np.isnan(d)
pct_np = 100 * (C & (d > 60)[:, None]).sum(axis=0) / C.sum(axis=0)
sums = (C * np.where(valid, d, 0.0)[:, None]).T @ W
counts = (C * valid[:, None]).astype(float).T @ W
mat_np = sums / counts
pct_pd = pct60.reindex(cities).to_numpy()
mat_pd = cw["mean_delivery_min"].unstack().reindex(index=cities, columns=weathers).to_numpy()
diff_pct = float(np.abs(pct_np - pct_pd).max())
diff_mat = float(np.abs(mat_np - mat_pd).max())
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs diff: pct {diff_pct:.2e}, matrix {diff_mat:.2e}")

# ---------- Task 7: EDA on training set ----------
skew = pd.DataFrame({
    "skew_before": [tr_imp["delivery_time_min"].skew(), tr_imp["order_value_inr"].skew()],
    "skew_after_log1p": [np.log1p(tr_imp["delivery_time_min"]).skew(),
                         np.log1p(tr_imp["order_value_inr"]).skew()],
}, index=pd.Index(["delivery_time_min", "order_value_inr"], name="column"))

exclude = {"delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"}
num = m.select_dtypes("number")
num = num[[col for col in num.columns if col not in exclude and not col.endswith("_id")]]
corr = num.corrwith(m["delivery_time_min"]).dropna()
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index[:3]).rename("pearson_r")
top3.index.name = "feature"

dq_table = pd.DataFrame([
    ["Accuracy", f"items = 0 ({dq['items_zero']}) and negative distance_km ({dq['negative_distance']})",
     dq["items_zero"] + dq["negative_distance"], "Step 4"],
    ["Completeness", f"exact duplicates ({dq['duplicates']}); text NA in weather ({dq['weather_text_na']}); "
     f"missing cells before imputation ({log[-7][2]})", dq["duplicates"] + dq["weather_text_na"],
     "Steps 1-2, then train-only imputation"],
    ["Consistency", f"{dq['dayfirst_dates']} day-first dates; {dq['city_variants']} city spellings "
     f"({dq['city_rows_fixed']} rows changed); {dq['value_as_text']} order values as text",
     dq["dayfirst_dates"] + dq["city_rows_fixed"] + dq["value_as_text"], "Steps 2-3"],
    ["Timeliness", "timestamps outside 2026-01-01 to 2026-04-30 or in the future"
     + (" (none found)" if dq["timestamps_outside_window"] == 0 else ""),
     dq["timestamps_outside_window"], "Step 3 parse + assertion"],
], columns=["dimension", "defect found", "rows affected", "fixed by"])

# ---------- Task 8: hypothesis tests on imputed training set ----------
rain_label = next(x for x in weathers if "rain" in x.lower())
clear = tr_imp.loc[tr_imp["weather"] == "clear", "delivery_time_min"].dropna()
rain = tr_imp.loc[tr_imp["weather"] == rain_label, "delivery_time_min"].dropna()
sw_c = stats.shapiro(clear.sample(500, random_state=SEED))
sw_r = stats.shapiro(rain.sample(500, random_state=SEED))
normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
if normal:
    t1_name, t1 = "Independent two-sample t-test (Welch)", stats.ttest_ind(clear, rain, equal_var=False)
else:
    t1_name, t1 = "Mann-Whitney U test", stats.mannwhitneyu(clear, rain, alternative="two-sided")
t1_why = ("Both Shapiro-Wilk p-values are above 0.05, so normality is plausible and a t-test is used."
          if normal else "At least one Shapiro-Wilk p-value is below 0.05, so normality is rejected "
          "and the non-parametric Mann-Whitney U test is used.")

groups = [g.dropna().to_numpy() for _, g in tr_imp.groupby("city")["delivery_time_min"]]
t2_name, t2 = ("One-way ANOVA", stats.f_oneway(*groups)) if normal \
    else ("Kruskal-Wallis test", stats.kruskal(*groups))

obs = pd.crosstab(tr_imp["payment_mode"], tr_imp["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns)

x = tr_imp["delivery_time_min"].dropna()
xbar, s, n = x.mean(), x.std(ddof=1), len(x)
ci_lo, ci_hi = xbar - 1.96 * s / np.sqrt(n), xbar + 1.96 * s / np.sqrt(n)
print(f"Test 1 {t1_name}: p={t1.pvalue:.4g} | Test 2 {t2_name}: p={t2.pvalue:.4g} | "
      f"Test 3 chi2={chi2:.2f}, p={p3:.4g} | 95% CI {ci_lo:.2f} to {ci_hi:.2f}")

# ---------- Write report ----------
log_df = pd.DataFrame(log, columns=["step", "rows", "missing cells"])
report = f"""# Part A: Data foundation and statistical audit

Generated by `scripts/partA_clean_and_audit.py` using `src/cleaning.py`.
Raw file loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`.
Missing cells = total missing across `distance_km`, `prep_time_min`, `rider_load`, `weather`.

**Training-only rule:** the split happens before any statistic. Outlier fences, medians, the mode,
skewness, correlations and all hypothesis tests use the training set only. The test set only
receives values learned on train.

## 1. Cleaning-step log

{md(log_df, index=False)}

**Cleaned row count: {len(clean):,}.** All assertions passed: no duplicates; exactly five cities;
items gte 1; distance_km positive where present; every order_ts parsed and inside
2026-01-01 00:00 to 2026-04-30 23:59; order_value_inr numeric.

## 2. Split, outliers and imputation

- Split: {len(train):,} train / {len(test):,} test (80/20, seed 42, stratified on `cancelled`).
  Cancel rate: train {train['cancelled'].mean():.3%}, test {test['cancelled'].mean():.3%}.
- IQR fences on `order_value_inr` (train): {lo:.2f} to {hi:.2f}.
  Flagged `is_value_outlier = 1`: **{n_out_tr} train, {n_out_te} test**. Rows are kept for Part C.
- Imputation values (train only): {", ".join(f"`{k}` = {v}" for k, v in fill.items())}.
  Missing cells after imputation: train {missing_count(tr_imp)}, test {missing_count(te_imp)}.
- `data/train.csv` and `data/test.csv` keep their missing values (Part B imputes inside CV).

## 3. Merge (imputed train + restaurants + customers)

Left joins on `restaurant_id` (indicator `_merge_restaurant`) and `customer_id`
(indicator `_merge_customer`); `city` dropped from the lookup tables to avoid duplicates.
Rows: {len(m):,}. `left_only` rows: 0 in both indicators.

Mean delivery time, order count and cancellation rate by city and weather:

{md(cw)}

Percentage of orders with delivery time above 60 min:

{md(pct60.to_frame())}

## 4. NumPy vs pandas check

Recomputed with Boolean masks and matrix operations (no row loops).
Maximum absolute difference: per-city percentage **{diff_pct:.2e}**, 5 x 3 matrix **{diff_mat:.2e}**
(both lt 1e-6).

## 5. Exploratory analysis (training set)

Skewness before and after `log1p`:

{md(skew)}

Top 3 features most correlated with `delivery_time_min`:

{md(top3.to_frame())}

Data quality:

{md(dq_table, index=False)}

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: delivery time, clear vs {rain_label}
- Normality (Shapiro-Wilk, 500-row samples): clear W = {sw_c.statistic:.4f}, p = {sw_c.pvalue:.4g};
  {rain_label} W = {sw_r.statistic:.4f}, p = {sw_r.pvalue:.4g}. {t1_why}
- H0: delivery time is the same in clear and {rain_label} weather. H1: it differs.
- Test: {t1_name}. Statistic = {t1.statistic:.4f}, p-value = {t1.pvalue:.4g}, alpha = 0.05.
- Decision: {decide(t1.pvalue, f"{rain_label.title()} weather changes delivery time, so the ETA must account for weather.",
                    "There is no evidence that weather changes delivery time.")}

### Test 2: delivery time across the five cities
- H0: mean delivery time is equal in all five cities. H1: at least one city differs.
- Test: {t2_name}. Statistic = {t2.statistic:.4f}, p-value = {t2.pvalue:.4g}, alpha = 0.05.
- Decision: {decide(t2.pvalue, "At least one city delivers at a different speed, so city belongs in the ETA model and in city-level targets.",
                    "Cities deliver at similar speeds, so one national delivery promise is defensible.")}

### Test 3: payment_mode vs cancelled
- H0: payment mode and cancellation are independent. H1: they are associated.
- Test: chi-square test of independence. Chi2 = {chi2:.4f}, dof = {dof}, p-value = {p3:.4g}, alpha = 0.05.

Observed:

{md(obs)}

Expected under H0:

{md(exp_df, digits=1)}

- Decision: {decide(p3, "Cancellation rates differ by payment mode, so payment mode is a useful risk signal.",
                    "Cancellation rates do not differ meaningfully by payment mode.")}
- An association does not prove causation: customers who choose a payment mode may differ in
  other ways (city, basket, habits) that drive cancellation.

### Test 4: 95% confidence interval for mean delivery time
- x-bar = {xbar:.3f}, s = {s:.3f}, n = {n}. CI = x-bar +/- 1.96 * s / sqrt(n) = **{ci_lo:.3f} to {ci_hi:.3f} min**.
- Interpretation: if we repeated this sampling many times, about 95% of intervals built this way
  would contain the true mean delivery time.
- Type I error (Test 1): concluding weather changes delivery time when it really does not.
  Type II error (Test 1): missing a real weather effect, so ETAs stay wrong in bad weather.
"""
with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
    f.write(report)
print("Wrote reports/partA_data_audit.md")
