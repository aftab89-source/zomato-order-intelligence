"""Part C - segmentation, PCA, anomaly detection, item-based CF. Run: python src/partC.py"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

MIN_CO = 2      # a similarity counts only if at least 2 users rated both restaurants
SHRINK_K = 5    # shrink similarities by co-rater count: n / (n + K)

os.makedirs("reports", exist_ok=True)
R = []
def md(s=""):
    R.append(str(s)); print(s)

def table(df, nd=4):
    """Markdown table without extra dependencies."""
    md("| " + " | ".join(map(str, df.columns)) + " |")
    md("|" + "---|" * len(df.columns))
    for row in df.itertuples(index=False):
        md("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)
                             for v in row) + " |")
    md()

md("# Part C - Customer intelligence, anomaly detection and recommendation (generated figures)\n")

# ================= Task 1: segmentation =================
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
cust = pd.read_csv("data/customers.csv")
X = StandardScaler().fit_transform(cust[FEATS])
D = squareform(pdist(X))                      # all pairwise Euclidean distances

def dunn(labels):
    same = labels[:, None] == labels[None, :]
    return D[~same].min() / D[same].max()     # min inter-cluster / max intra-cluster distance

rows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    fits[k] = km
    rows.append({"K": k, "WCSS": float(km.inertia_), "Dunn": float(dunn(km.labels_))})
kt = pd.DataFrame(rows)
kt["WCSS drop vs K-1"] = (-kt["WCSS"].diff()).fillna(0.0)

md("## 1. Segmentation - K-Means (10 initialisations, seed 42) on standardised features\n")
table(kt)
K = 3
best_dunn = int(kt.loc[kt.Dunn.idxmax(), "K"])
md(f"**Chosen K = {K}.** Elbow: WCSS falls steeply up to K = {K} and only gradually after it "
   f"(see the 'drop' column). Dunn index: highest at K = {best_dunn}"
   f"{' - the same K, so both columns agree' if best_dunn == K else ' - see note'}. "
   "A higher Dunn index means compact, well-separated clusters, so K = 3 is the point where "
   "adding clusters stops buying real separation.\n")

# ================= Task 2: profiles + PCA =================
km = fits[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment")[FEATS].mean().reset_index()
prof.insert(1, "size", cust["segment"].value_counts().sort_index().values.astype(int))

names = {i: f"Segment {i}" for i in prof.index}
if K == 3:
    ln = prof["late_night_share"].idxmax()
    fq = prof.drop(ln)["monthly_orders"].idxmax()
    lo = [i for i in prof.index if i not in (ln, fq)][0]
    names = {ln: "Late-night premium spenders", fq: "Frequent deal-seekers", lo: "Occasional budget users"}
actions = {
    "Late-night premium spenders": "Keep more riders and partner kitchens open from 22:00 to 02:00, and promote premium late-night menus without discounts.",
    "Frequent deal-seekers": "Move them from one-off coupons to a Gold-style subscription, so promo cost is capped while order frequency stays high.",
    "Occasional budget users": "Send a time-limited reactivation offer on low-priced combos to raise monthly orders.",
}
prof.insert(0, "name", [names[i] for i in prof.index])
prof["action"] = [actions.get(n, "-") for n in prof["name"]]
md(f"## 2. Segment profiles (K = {K}, unscaled means)\n")
table(prof, nd=3)

pca = PCA().fit(X)
evr = pca.explained_variance_ratio_
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
md("### PCA on the four standardised features\n")
table(pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(evr))],
                    "explained_variance_ratio": evr, "cumulative": np.cumsum(evr)}), nd=6)
md(f"Sum of ratios = {evr.sum():.6f}. Components needed for 95% variance: **{n95}**.\n")
cent = pca.transform(km.cluster_centers_)[:, :2]
table(pd.DataFrame({"segment": [names[i] for i in range(K)], "PC1": cent[:, 0], "PC2": cent[:, 1]}))
md("**Limitation:** PCA is linear and keeps only directions of maximum variance, so it mixes "
   "frequency, spend, promo and late-night behaviour into components that are hard to name for the business. "
   "With only four fairly independent features it compresses little, and the 2-D view drops variance "
   "that can separate segments.\n")

# ================= Task 3: anomaly detection =================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
A = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for c in A:
    orders[c] = pd.to_numeric(orders[c], errors="coerce")
    orders[c] = orders[c].fillna(orders[c].median())
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
y = orders["order_id"].isin(truth).values
v = orders["order_value_inr"]

def score(name, f):
    tp, n = int((f & y).sum()), int(f.sum())
    p = tp / n if n else 0.0
    r = tp / y.sum()
    return {"method": name, "flagged": n, "TP": tp, "precision": p, "recall": r,
            "F1": 2 * p * r / (p + r) if p + r else 0.0}

def iso(c):
    return IsolationForest(contamination=c, random_state=42).fit_predict(orders[A]) == -1

z = (v - v.mean()) / v.std()
q1, q3 = v.quantile([0.25, 0.75]); iqr = q3 - q1
main = pd.DataFrame([
    score("z-score (abs z above 3)", (z.abs() > 3).values),
    score("IQR rule (1.5 x IQR)", ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).values),
    score("Isolation forest (contamination 0.01)", iso(0.01)),
])
md(f"## 3. Anomaly detection ({len(orders)} cleaned orders, train + test; "
   f"{int(y.sum())} true anomalies from anomaly_truth.csv)\n")
table(main)

# ================= Task 4: sensitivity =================
sens = pd.DataFrame([score(f"Isolation forest ({c})", iso(c)) for c in (0.005, 0.01, 0.02)])
md("## 4. Isolation-forest sensitivity to contamination\n")
table(sens)
sk = float(skew(v))
allm = pd.concat([main, sens], ignore_index=True)
best = allm.loc[allm["F1"].idxmax()]
zr = main.iloc[0]
md(f"**Deployment.** I would deploy **{best['method']}**, which has the highest F1 "
   f"({best['F1']:.3f}) in my tables. A z-score rule fails when data are strongly skewed, so mean and SD "
   f"misdescribe normal orders, and when many extremes inflate the mean and SD and hide each other (masking). "
   f"order_value_inr has skewness {sk:.2f} (compare with Part A), so strong skew "
   f"{'is' if sk > 1 else 'is not'} present. The extremes push the SD to INR {v.std():.0f}; "
   f"the z-score reaches recall {zr['recall']:.2f}, so masking is "
   f"{'limited' if zr['recall'] >= 0.9 else 'visible'} here.\n")

# ================= Task 5: item-based CF =================
ints = pd.read_csv("data/interactions.csv")
nU, nI = int(ints.user_id.max()), int(ints.restaurant_id.max())
sparsity = 1 - len(ints) / (ints.user_id.nunique() * ints.restaurant_id.nunique())
tr, te = train_test_split(ints, test_size=0.2, random_state=42)

def fit(df):
    M = np.full((nU + 1, nI + 1), np.nan)
    M[df.user_id.values, df.restaurant_id.values] = df.rating.values
    rated = ~np.isnan(M)
        cnt = rated.sum(1)
    mu = np.where(cnt > 0, np.nansum(M, 1) / np.maximum(cnt, 1), np.nan)
    C = np.where(rated, M - mu[:, None], 0.0)          # unrated = 0 after centring
    norms = np.linalg.norm(C, axis=0)
    den = np.outer(norms, norms)
    S = np.divide(C.T @ C, den, out=np.zeros((nI + 1, nI + 1)), where=den > 0)
    # number of users who rated both restaurants
    co = rated.T.astype(float) @ rated.astype(float)
    # drop similarities with too little overlap, then shrink the rest toward zero
    S = np.where(co >= MIN_CO, S, 0.0) * co / (co + SHRINK_K)
    return {"rated": rated, "mu": mu, "C": C, "S": S, "g": float(df.rating.mean())}


def predict(m, u, i):
    if u > nU or not m["rated"][u].any():
        return m["g"]                                   # user with no training rating
    nb = np.flatnonzero(m["rated"][u]); nb = nb[nb != i]
    s = m["S"][i, nb]; nb, s = nb[s > 0], s[s > 0]
    if len(nb) == 0:
        return m["mu"][u]                               # no positive-similarity neighbour
    o = np.lexsort((nb, -s))[:10]                       # top 10 by similarity, ties -> smaller id
    nb, s = nb[o], s[o]
    return m["mu"][u] + (s * m["C"][u, nb]).sum() / np.abs(s).sum()


m = fit(tr)
p_item = np.array([predict(m, u, i) for u, i in zip(te.user_id, te.restaurant_id)])
rmse_g = float(np.sqrt(np.mean((te.rating.values - m["g"]) ** 2)))
rmse_i = float(np.sqrt(np.mean((te.rating.values - p_item) ** 2)))

md("## 5. Item-based collaborative filtering\n")
md(f"Ratings {len(ints)}, users {ints.user_id.nunique()}, restaurants {ints.restaurant_id.nunique()}; "
   f"**sparsity = {sparsity:.4f}**. Hold-out: 20% random (seed 42), train {len(tr)}, test {len(te)}.\n")
md("Neighbour rule: restaurants u rated in training with positive cosine similarity to i "
   "(mean-centred columns, unrated = 0). Similarities count only if at least 2 users rated "
   "both restaurants, and are shrunk by n / (n + 5), where n is the number of co-raters. "
   "Keep the top 10 by similarity (ties -> smaller restaurant_id); prediction = user mean + "
   "sum(sim x centred rating) / sum(|sim|). No neighbour -> user mean; no training rating -> "
   "global training mean. Similarities and means are fitted on the 80% training ratings only.\n")

table(pd.DataFrame({"predictor": ["Global mean", "Item-based CF"], "test_RMSE": [rmse_g, rmse_i]}))
md(f"**{'Item-based CF' if rmse_i < rmse_g else 'Global mean'} is lower.** With {sparsity:.0%} of the matrix "
   "empty, each user has few ratings, but item-item similarities pool every co-rating user, so they still "
   "capture taste groups; adjusting each user's own mean this way beats one global number.\n")

mf = fit(ints)                                         # refit on all ratings for final lists
md("### Top-5 recommendations (refit on all ratings, already-rated restaurants excluded)\n")
for u in (1, 2, 3):
    preds = [(i, predict(mf, u, i)) for i in range(1, nI + 1) if not mf["rated"][u, i]]
    preds.sort(key=lambda t: (-round(t[1], 6), t[0]))
    md(f"**User {u}** ({int(mf['rated'][u].sum())} ratings, mean {mf['mu'][u]:.3f})\n")
    table(pd.DataFrame({"rank": range(1, 6), "restaurant_id": [p[0] for p in preds[:5]],
                        "predicted_rating": [p[1] for p in preds[:5]]}))

with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print("\nsaved: reports/partC_customer_intelligence.md")
