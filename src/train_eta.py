"""Part B Stage 1 - ETA model. Run: python src/train_eta.py"""
import hashlib, json, os
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
from features import DIST_BINS, TARGET, build_features, eta_val_split

os.makedirs("models", exist_ok=True); os.makedirs("experiments", exist_ok=True); os.makedirs("reports", exist_ok=True)
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
R = []
def md(s=""):
    R.append(str(s)); print(s)

# ---------- data ----------
train_all = pd.read_csv("data/train.csv")
test_all = pd.read_csv("data/test.csv")
data_version = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
freq_counts = train_all["restaurant_id"].value_counts().to_dict()   # once, training set only
keep = lambda d: d[d[TARGET].notna() & (d["cancelled"] == 0)].drop(columns=["is_value_outlier"], errors="ignore").reset_index(drop=True)
train, test = keep(train_all), keep(test_all)
y, y_test = train[TARGET], test[TARGET]
tr80, val20 = eta_val_split(train)
kf = KFold(5, shuffle=True, random_state=42)
md(f"# Part B Stage 1 - ETA model (generated figures)\n\ntrain rows {len(train)}, test rows {len(test)} (completed orders with a delivery time)")
md(f"data_version (SHA-256 of data/train.csv): `{data_version}`")

def make_pipe(model, linear):
    ohe = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", ohe)])
    pre = ColumnTransformer([("num", num, sel(dtype_include="number")),
                             ("cat", cat, sel(dtype_include=object))], sparse_threshold=0)
    return Pipeline([("feat", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
                     ("pre", pre), ("model", model)])

log, pipes = [], {}
def run(run_id, name, pipe, params, notes=""):
    r = cross_validate(pipe, train, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
    s = -r["test_score"]
    v = rmse(val20[TARGET], clone(pipe).fit(tr80, tr80[TARGET]).predict(val20))
    log.append(dict(run_id=run_id, model=name, data_version=data_version, params_json=json.dumps(params),
                    cv_rmse_mean=s.mean(), cv_rmse_std=s.std(), val_rmse=v,
                    test_rmse=None, test_mae=None, test_r2=None, notes=notes))
    pipes[run_id] = pipe
    print(f"  {run_id:14s} cv {s.mean():.3f} ± {s.std():.3f}  val {v:.3f}")
    return s.mean()

# ---------- Task 1: baseline ----------
base = make_pipe(DummyRegressor(strategy="mean"), True).fit(train, y)
base_rmse = rmse(y_test, base.predict(test))
md(f"\n## Task 1 - Baseline\nBaseline (train mean) test RMSE: **{base_rmse:.3f} min**; target (−30%): **{0.7*base_rmse:.3f} min**")
run("R01", "baseline_mean", base, {"strategy": "mean"})

# ---------- Task 2: rank check ----------
lin = make_pipe(LinearRegression(), True).fit(train, y)
X = lin[:-1].transform(train); X = X.toarray() if hasattr(X, "toarray") else X
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
md(f"\n## Task 2 - Design-matrix rank\nrank = {rank}, columns incl. intercept = {X.shape[1] + 1}")
assert rank == X.shape[1] + 1

# ---------- Task 3: linear + kNN ----------
names = lin["pre"].get_feature_names_out()
ohe = lin["pre"].named_transformers_["cat"]["ohe"]
cat_cols = lin["pre"].named_transformers_["cat"]["imp"].feature_names_in_
baselines = {c: cats[i] for c, cats, i in zip(cat_cols, ohe.categories_, ohe.drop_idx_)}
coef = pd.Series(lin["model"].coef_, index=names)
top = coef.reindex(coef.abs().sort_values(ascending=False).index)[:3]
md(f"\n## Task 3 - Linear regression\nDropped (baseline) categories: {baselines}\n\nTop 3 coefficients (numeric ones are per 1 SD, because features are scaled):")
md(top.round(3).to_frame("minutes").to_markdown())
run("R02", "linear_regression", make_pipe(LinearRegression(), True), {})
knn_rows = []
for k in range(3, 32, 2):
    m = run(f"R_knn{k}", "knn", make_pipe(KNeighborsRegressor(n_neighbors=k), True), {"n_neighbors": k})
    knn_rows.append((k, m))
knn_df = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean"])
md("\nkNN 5-fold CV RMSE per k:\n" + knn_df.round(3).to_markdown(index=False))
md(f"Chosen k = {int(knn_df.loc[knn_df.cv_rmse_mean.idxmin(), 'k'])}")

# ---------- Task 4: regularisation (Ridge = exhaustive grid search) ----------
md("\n## Task 4 - Regularisation")
grids = {"ridge": (Ridge(), {"model__alpha": np.logspace(-3, 3, 13)}),
         "lasso": (Lasso(max_iter=20000), {"model__alpha": np.logspace(-4, 0, 10)}),
         "elasticnet": (ElasticNet(max_iter=20000), {"model__alpha": np.logspace(-4, 0, 10),
                                                     "model__l1_ratio": [0.2, 0.5, 0.8]})}
best = {}
for i, (nm, (est, grid)) in enumerate(grids.items()):
    gs = GridSearchCV(make_pipe(est, True), grid, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1).fit(train, y)
    res = pd.DataFrame(gs.cv_results_)[[c for c in gs.cv_results_ if c.startswith("param_")] + ["mean_test_score"]]
    res["cv_rmse"] = -res.pop("mean_test_score")
    md(f"\n{nm} grid:\n" + res.round(4).to_markdown(index=False) + f"\nbest: {gs.best_params_}")
    params = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    run(f"R0{3+i}", nm, make_pipe(clone(est).set_params(**params), True), params, "GridSearchCV" if nm == "ridge" else "")
    best[nm] = gs.best_estimator_
lc = pd.Series(best["lasso"]["model"].coef_, index=best["lasso"]["pre"].get_feature_names_out())
zero = list(lc[lc == 0].index)
md(f"\nLasso zeroed {len(zero)} coefficients: {zero}")

# ---------- Task 5: tree ensembles ----------
md("\n## Task 5 - Tree ensembles")
rf_params = dict(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=-1)
rf = make_pipe(RandomForestRegressor(oob_score=True, **rf_params), False).fit(tr80, tr80[TARGET])
md(f"RF OOB R² {rf['model'].oob_score_:.3f} | ETA-validation R² {r2_score(val20[TARGET], rf.predict(val20)):.3f}"
   f" | test R² (reporting only) {r2_score(y_test, rf.predict(test)):.3f}")
imp = pd.Series(rf["model"].feature_importances_, index=rf["pre"].get_feature_names_out()).nlargest(5)
perm = permutation_importance(rf, val20, val20[TARGET], n_repeats=5, random_state=42, n_jobs=-1,
                              scoring="neg_root_mean_squared_error")
pimp = pd.Series(perm.importances_mean, index=val20.columns).nlargest(5)
md("\nImpurity importance (top 5):\n" + imp.round(4).to_frame("importance").to_markdown())
md("\nPermutation importance on ETA validation (top 5, RMSE increase):\n" + pimp.round(4).to_frame("importance").to_markdown())
run("R06", "random_forest", make_pipe(RandomForestRegressor(**rf_params), False), rf_params)

prep = Pipeline(make_pipe(None, False).steps[:-1]).fit(tr80)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=50, eval_metric="rmse", random_state=42)
xgb_es.fit(prep.transform(tr80), tr80[TARGET], eval_set=[(prep.transform(val20), val20[TARGET])], verbose=False)
md(f"\nXGBoost early stopping best iteration: {xgb_es.best_iteration}")
xp = dict(n_estimators=int(xgb_es.best_iteration + 1), learning_rate=0.05, max_depth=6,
          subsample=0.8, colsample_bytree=0.8, random_state=42)
run("R07", "xgboost", make_pipe(XGBRegressor(**xp), False), xp, "n_estimators from early stopping; no ES inside CV")

# ---------- Task 6: randomised search (XGBoost, 25 configs) ----------
dist = {"model__n_estimators": randint(200, 800), "model__max_depth": randint(3, 9),
        "model__learning_rate": loguniform(0.01, 0.2), "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10)}
rs = RandomizedSearchCV(make_pipe(XGBRegressor(random_state=42), False), dist, n_iter=25, cv=kf,
                        scoring="neg_root_mean_squared_error", random_state=42, n_jobs=-1).fit(train, y)
rp = {k.replace("model__", ""): (float(v) if isinstance(v, float) else int(v)) for k, v in rs.best_params_.items()}
run("R08", "xgboost_random_search", make_pipe(XGBRegressor(random_state=42, **rp), False), rp, "RandomizedSearchCV n_iter=25")

# ---------- choose by CV only, then test ONCE ----------
logdf = pd.DataFrame(log)
chosen = logdf.loc[logdf.cv_rmse_mean.idxmin()]
final = clone(pipes[chosen.run_id]).fit(train, y)
pred = final.predict(test)
t_rmse, t_mae, t_r2 = rmse(y_test, pred), mean_absolute_error(y_test, pred), r2_score(y_test, pred)
logdf = pd.concat([logdf, pd.DataFrame([dict(run_id="FINAL", model=chosen.model, data_version=data_version,
        params_json=chosen.params_json, cv_rmse_mean=chosen.cv_rmse_mean, cv_rmse_std=chosen.cv_rmse_std,
        val_rmse=chosen.val_rmse, test_rmse=t_rmse, test_mae=t_mae, test_r2=t_r2,
        notes=f"chosen by lowest CV RMSE ({chosen.run_id}); refit on full train")])], ignore_index=True)
logdf.to_csv("experiments/experiment_log.csv", index=False)
md(f"\n## Task 6 - Final model\nChosen: {chosen.model} ({chosen.run_id}) params {chosen.params_json}")
md(f"Test RMSE {t_rmse:.3f} | MAE {t_mae:.3f} | R² {t_r2:.3f} | reduction vs baseline "
   f"{(1 - t_rmse / base_rmse) * 100:.1f}% → target met: {t_rmse <= 0.7 * base_rmse}")
md(f"Experiment log runs: {len(logdf)}")

# ---------- Task 7: residuals & segments ----------
res = y_test - pred
md(f"\n## Task 7 - Residuals\nmean {res.mean():.3f}, std {res.std():.3f}")
seg = lambda g: pd.DataFrame({"n": res.groupby(g).size(),
                             "rmse": res.groupby(g).apply(lambda r: np.sqrt((r ** 2).mean())),
                             "resid_std": res.groupby(g).std()}).round(3)
md("\nBy city:\n" + seg(test["city"]).to_markdown())
band = pd.cut(test["distance_km"], DIST_BINS, labels=["short (≤3 km)", "medium (3–7 km)", "long (>7 km)"])
md("\nBy distance band:\n" + seg(band).to_markdown())
miss = test["distance_km"].isna()
md(f"\nDistance missing: n {miss.sum()}, RMSE {np.sqrt((res[miss] ** 2).mean()):.3f}, resid std {res[miss].std():.3f}")

# ---------- Task 8: artefact ----------
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size = os.path.getsize(path) / 1e6
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
print(joblib.load(path).predict(pd.read_csv("data/test.csv").head(5)))
md(f"\n## Task 8 - Artefact\n`{path}` size {size:.2f} MB, SHA-256 `{sha}`")
open("reports/partB_eta_model.md", "w", encoding="utf-8").write("\n".join(R))
print("\nwrote reports/partB_eta_model.md and experiments/experiment_log.csv")
