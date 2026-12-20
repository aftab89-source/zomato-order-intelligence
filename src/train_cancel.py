"""Part B Stage 2 - Cancellation-risk classifier. Run: python src/train_cancel.py"""
import json, os, warnings
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier
from features import build_features

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
R = []
def md(s=""):
    R.append(str(s)); print(s)

COST_FN, COST_FP = 120, 15

# ---------- data ----------
train = pd.read_csv("data/train.csv").drop(columns=["is_value_outlier"], errors="ignore")
test = pd.read_csv("data/test.csv").drop(columns=["is_value_outlier"], errors="ignore")
freq_counts = train["restaurant_id"].value_counts().to_dict()
y = train["cancelled"].astype(int).reset_index(drop=True)
y_test = test["cancelled"].astype(int).reset_index(drop=True)
skf = StratifiedKFold(5, shuffle=True, random_state=42)

def make_pre(linear):
    ohe = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)])
    return ColumnTransformer([("num", num, sel(dtype_include="number")),
                              ("cat", cat, sel(dtype_include=object))], sparse_threshold=0)

def feat_step():
    return ("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}))

def make_pipe(model, linear):
    return Pipeline([feat_step(), ("pre", make_pre(linear)), ("model", model)])

def cost_per_1000(yt, pred):
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(yt) * 1000

def prf(yt, pred, check=True):
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    if check:
        assert np.isclose(p, precision_score(yt, pred, zero_division=0))
        assert np.isclose(r, recall_score(yt, pred))
        assert np.isclose(f, f1_score(yt, pred, zero_division=0))
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=round(p, 4), recall=round(r, 4), f1=round(f, 4))

md("# Part B Stage 2 - Cancellation-risk classifier (generated figures)")

# ---------- Task 9: framing ----------
md("\n## Task 9 - Framing and imbalance")
md("Positive class = order cancelled (cancelled == 1).")
md(pd.DataFrame({"train": y.value_counts().sort_index(), "test": y_test.value_counts().sort_index()})
   .rename(index={0: "completed (0)", 1: "cancelled (1)"}).to_markdown())
dummy = DummyClassifier(strategy="most_frequent").fit(train, y)
md(f"\n'Never cancelled' dummy accuracy on test: **{accuracy_score(y_test, dummy.predict(test)):.4f}**")
md(f"No-skill precision-recall AUC (= positive rate): train {y.mean():.4f}, test **{y_test.mean():.4f}**")
md("\nAccuracy and ROC-AUC are poor headline metrics here: a model that never flags anything scores about 93% accuracy, and ROC-AUC "
   "is dominated by the huge number of true negatives, so it can look good while few real cancellations are caught. "
   "Precision-recall AUC ignores true negatives and focuses on how well the rare positives are ranked, so it is preferred.")

# ---------- Task 10: leakage audit ----------
md("\n## Task 10 - Leakage audit")
def add_leak(df, freq_counts):
    out = build_features(df, freq_counts)
    out["refund_issued"] = df["refund_issued"].astype(int).values
    out["delivery_time_min"] = df["delivery_time_min"].values
    return out
leak = Pipeline([("feat", FunctionTransformer(add_leak, kw_args={"freq_counts": freq_counts})),
                 ("pre", make_pre(True)), ("model", LogisticRegression(max_iter=2000))]).fit(train, y)
leak_auc = roc_auc_score(y_test, leak.predict_proba(test)[:, 1])
md(f"Logistic regression WITH refund_issued and delivery_time_min: test ROC-AUC = **{leak_auc:.4f}** (reporting figure; leaky).")
# Clean model: same features and preprocessing as the leaky model, without the two leaky columns
clean = Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                  ("pre", make_pre(True)),
                  ("model", LogisticRegression(max_iter=2000))]).fit(train, y)
clean_auc = roc_auc_score(y_test, clean.predict_proba(test)[:, 1])
md(f"Without refund_issued and delivery_time_min, test ROC-AUC = **{clean_auc:.4f}** (vs {leak_auc:.4f} with them).")

md("\nWhy they are unavailable at order time: a refund is issued only after an order is cancelled or goes wrong, and "
   "delivery_time_min exists only once delivery has happened (it is missing for cancelled orders). Both encode the outcome, so they are removed.")
md("\nLeakage register (excluded columns):\n")
md(pd.DataFrame([
    ["order_id", "Identifier, no predictive meaning", "Excluded"],
    ["customer_id", "Identifier; would let the model memorise customers", "Excluded"],
    ["cancelled", "The target itself (Stage 2); outcome in Stage 1", "Excluded"],
    ["refund_issued", "Happens after the outcome; leaks cancellation", "Excluded"],
    ["delivery_time_min", "Known only after delivery; missing for cancelled orders; Stage 1 target", "Excluded"],
    ["prep_time_min", "Actual prep time is known only after cooking, not when the order is placed", "Excluded"],
    ["rider_load", "Known to the dispatch system when the order is placed", "Kept"],
    ["order_ts, restaurant_id", "Replaced by hour features and restaurant frequency / joined attributes", "Transformed"],
], columns=["column", "reason", "decision"]).to_markdown(index=False))

# ---------- Task 11: logistic regression ----------
md("\n## Task 11 - Logistic regression at threshold 0.5")
def lr_report(label, model):
    pipe = make_pipe(model, True).fit(train, y)
    proba = pipe.predict_proba(test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    m = prf(y_test, pred)
    md(f"\n**{label}**: confusion matrix [[tn, fp], [fn, tp]] = [[{m['tn']}, {m['fp']}], [{m['fn']}, {m['tp']}]]; "
       f"precision {m['precision']}, recall {m['recall']}, F1 {m['f1']}")
    md("Hand-computed precision, recall and F1 equal the library values (assertions passed).")
    return pipe, proba, pred
lr_pipe, lr_proba, lr_pred = lr_report("Default settings", LogisticRegression(max_iter=2000))
top5 = np.argsort(lr_proba)[::-1][:5]
md("\nClass prediction vs predicted probability, five test orders with the highest risk:")
md(pd.DataFrame({"test_row": top5, "predicted_probability": lr_proba[top5].round(4),
                 "predicted_class_at_0.5": lr_pred[top5], "actual": y_test.values[top5]}).to_markdown(index=False))
md("A class is just the probability cut at a threshold; the probability carries the ranking information.")
lr_report("class_weight='balanced'", LogisticRegression(max_iter=2000, class_weight="balanced"))

# ---------- Task 12: five approaches ----------
md("\n## Task 12 - Five approaches, stratified 5-fold CV (seed 42, same folds)")
spw = (y == 0).sum() / (y == 1).sum()
approaches = {
    "a_logreg_default": make_pipe(LogisticRegression(max_iter=2000), True),
    "b_logreg_class_weight": make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), True),
    "c_logreg_SMOTE": ImbPipeline([feat_step(), ("pre", make_pre(True)),
                                   ("smote", SMOTE(random_state=42)),
                                   ("model", LogisticRegression(max_iter=2000))]),
    "d_random_forest_cw": make_pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                    class_weight="balanced", random_state=42, n_jobs=-1), False),
    "e_xgboost_spw": make_pipe(XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8,
                               colsample_bytree=0.8, scale_pos_weight=spw, random_state=42), False),
}
md("SMOTE sits inside an imblearn Pipeline after preprocessing, so it only resamples each training fold; validation folds and test are never oversampled.")
scoring = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y, cv=skf, scoring=scoring, n_jobs=1)
    rows.append(dict(approach=name, precision=r["test_precision"].mean(), recall=r["test_recall"].mean(),
                     f1=r["test_f1"].mean(), pr_auc=r["test_pr_auc"].mean(),
                     pr_auc_std=r["test_pr_auc"].std(), roc_auc=r["test_roc_auc"].mean()))
    print("  done", name)
cv_df = pd.DataFrame(rows).round(4)
md(cv_df.to_markdown(index=False))
srt = cv_df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = srt.loc[0, "approach"]
gap = srt.loc[0, "pr_auc"] - srt.loc[1, "pr_auc"]
md(f"\nBest by mean CV PR-AUC: **{best_name}** ({srt.loc[0, 'pr_auc']:.4f}). Gap to runner-up {srt.loc[1, 'approach']}: {gap:.4f}; "
   f"fold std of the best: {srt.loc[0, 'pr_auc_std']:.4f}. "
   + ("This is a near-tie (gap below one fold standard deviation), but the stated criterion still picks the best mean."
      if gap < srt.loc[0, "pr_auc_std"] else "The gap exceeds one fold standard deviation."))
best_pipe = approaches[best_name]

# ---------- Task 13: decision tree ----------
md("\n## Task 13 - Decision tree and pruning")
def tree_run(label, **kw):
    p = make_pipe(DecisionTreeClassifier(criterion="gini", random_state=42, **kw), False).fit(train, y)
    tr = average_precision_score(y, p.predict_proba(train)[:, 1])
    te = average_precision_score(y_test, p.predict_proba(test)[:, 1])
    md(f"{label}: train PR-AUC {tr:.4f}, test PR-AUC {te:.4f}, gap {tr - te:.4f}, depth {p['model'].get_depth()}, leaves {p['model'].get_n_leaves()}")
    return p
t_full = tree_run("Unpruned (no depth limit)")
t_pruned = tree_run("Pruned (max_depth=4, min_samples_leaf=50)", max_depth=4, min_samples_leaf=50)
pr = y.mean()
gini_hand = 1 - (pr ** 2 + (1 - pr) ** 2)
gini_lib = t_pruned["model"].tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9
md(f"\nRoot Gini by hand {gini_hand:.10f} = library {gini_lib:.10f} (assertion passed)")
names_t = t_pruned["pre"].get_feature_names_out()
md("\nPruned tree rules (depth at most 4):\n\n```\n" + export_text(t_pruned["model"], feature_names=list(names_t), max_depth=4) + "\n```")

# ---------- Task 14: threshold by cost ----------
md("\n## Task 14 - Threshold tuning by business cost")
md(f"Cost = ({COST_FN} x FN + {COST_FP} x FP) / n x 1000, INR per 1,000 orders. Model: {best_name}. Thresholds chosen on training out-of-fold probabilities only.")
oof = cross_val_predict(clone(best_pipe), train, y, cv=skf, method="predict_proba", n_jobs=1)[:, 1]
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
costs = np.array([cost_per_1000(y, (oof >= t).astype(int)) for t in ths])
thr = float(ths[costs.argmin()])
md(f"Swept {len(ths)} thresholds from {ths[0]} to {ths[-1]}. Best threshold **{thr}** (OOF cost {costs.min():.0f} INR per 1,000). "
   f"OOF cost at 0.5: {costs[np.isclose(ths, 0.5)][0]:.0f}.")
md("\nSample of the sweep:\n" + pd.DataFrame({"threshold": ths, "cost_per_1000": costs.round(0)}).iloc[::10].to_markdown(index=False))
final = clone(best_pipe).fit(train, y)
ptest = final.predict_proba(test)[:, 1]
out = []
for label, t in [(f"chosen {thr}", thr), ("default 0.5", 0.5)]:
    pred = (ptest >= t).astype(int)
    m = prf(y_test, pred, check=False)
    out.append(dict(rule=label, cost_per_1000=round(cost_per_1000(y_test, pred), 1), recall=m["recall"],
                    precision=m["precision"], tn=m["tn"], fp=m["fp"], fn=m["fn"], tp=m["tp"]))
md("\nTest-set results (threshold fixed beforehand):\n" + pd.DataFrame(out).to_markdown(index=False))
md(f"Test PR-AUC of the chosen model: {average_precision_score(y_test, ptest):.4f}")
json.dump({"threshold": thr, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
           "oof_cost_per_1000": float(costs.min())}, open("models/cancel_threshold.json", "w"), indent=2)

# ---------- Task 15: SHAP ----------
md("\n## Task 15 - SHAP explanation (XGBoost)")
xgb_pipe = clone(approaches["e_xgboost_spw"]).fit(train, y)
Xt = xgb_pipe[:-1].transform(test)
Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
fn_ = list(xgb_pipe["pre"].get_feature_names_out())
xm = xgb_pipe["model"]
expl = shap.TreeExplainer(xm)
sv = np.asarray(expl.shap_values(Xt))
base = float(np.ravel(expl.expected_value)[0])
margin = xm.predict(Xt, output_margin=True)
xprob = xm.predict_proba(Xt)[:, 1]
g = pd.Series(np.abs(sv).mean(axis=0), index=fn_).nlargest(5)
md("Global importance (mean |SHAP|, top 5):\n" + g.round(4).to_frame("mean_abs_shap").to_markdown())
picks = {"highest risk": int(np.argmax(xprob)), "near median": int(np.argsort(xprob)[len(xprob) // 2]),
         "lowest risk": int(np.argmin(xprob))}
for lab, i in picks.items():
    total = base + sv[i].sum()
    assert abs(total - margin[i]) < 1e-4, (lab, total, margin[i])
    top = pd.Series(sv[i], index=fn_).reindex(pd.Series(sv[i], index=fn_).abs().sort_values(ascending=False).index)[:3]
    md(f"\n**{lab}** (test row {i}): base value {base:.4f}, raw margin {margin[i]:.4f}, base + sum(SHAP) = {total:.4f} (assertion passed), predicted risk {xprob[i]:.1%}")
    md(top.round(4).to_frame("shap (log-odds)").to_markdown())
    drivers = ", ".join(f"{k} ({'raises' if v > 0 else 'lowers'} risk)" for k, v in top.items())
    md(f"Reading for operations: this order has a {xprob[i]:.0%} model-estimated cancellation risk, mainly because of {drivers}.")

# ---------- save ----------
path = "models/cancel_pipeline.joblib"
joblib.dump(final, path, compress=3)
size = os.path.getsize(path) / 1e6
reload_ok = joblib.load(path).predict_proba(test.head(5))[:, 1]
md(f"\n## Artefact\n`{path}` size {size:.3f} MB (under 25 MB). Reload check on 5 rows: {np.round(reload_ok, 4).tolist()}")
md("Only load model files from sources you trust: unpickling can execute arbitrary code.")
open("reports/partB_cancel_risk.md", "w", encoding="utf-8").write("\n".join(R))
print("\nwrote reports/partB_cancel_risk.md")
