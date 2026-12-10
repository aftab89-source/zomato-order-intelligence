"""Part B Stage 3 - Neural-network challenger (PyTorch). Run: python src/train_neural.py"""
import json, os, random, warnings
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from features import build_features  # needed so joblib can unpickle the Stage 2 pipeline

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
COST_FN, COST_FP = 120, 15
R = []
def md(s=""):
    R.append(str(s)); print(s)

def cost_per_1000(yt, pred):
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(yt) * 1000

def metrics_at(yt, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return dict(pr_auc=average_precision_score(yt, proba),
                recall=tp / (tp + fn) if tp + fn else 0.0,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                cost=cost_per_1000(yt, pred), tn=tn, fp=fp, fn=fn, tp=tp)

md("# Part B Stage 3 - Neural-network challenger (generated figures)")

# ---------- data and Stage 2 fitted preprocessing ----------
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_all = train["cancelled"].astype(int).values
y_test = test["cancelled"].astype(int).values

stage2 = joblib.load("models/cancel_pipeline.joblib")      # fitted on training data only
thr_info = json.load(open("models/cancel_threshold.json"))
prep = stage2[:-1]                                          # build_features + fitted ColumnTransformer
def dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)
X_all = dense(prep.transform(train)).astype(np.float32)
X_test = dense(prep.transform(test)).astype(np.float32)
n_in = X_all.shape[1]

idx_tr, idx_val = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_all, random_state=SEED)
X_tr, y_tr = X_all[idx_tr], y_all[idx_tr]
X_val, y_val = X_all[idx_val], y_all[idx_val]
md(f"\nInput features after Stage 2 preprocessing: {n_in}. Train part {len(idx_tr)} rows, validation part {len(idx_val)} rows "
   f"(stratified 80/20, seed {SEED}). Positive rate: train part {y_tr.mean():.4f}, validation {y_val.mean():.4f}.")

# ---------- Task 17: model ----------
class MLP(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.fc1 = nn.Linear(n_inputs, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)          # no batch norm and no ReLU after the output layer
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")   # He initialisation
            nn.init.zeros_(layer.bias)
    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))  # linear -> batch norm -> ReLU
        x = self.act(self.bn2(self.fc2(x)))  # linear -> batch norm -> ReLU
        return self.out(x).squeeze(1)        # raw logits

model = MLP(n_in)
formula_linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
formula_bn = 2 * 64 + 2 * 32
formula_total = formula_linear + formula_bn
actual_total = sum(p.numel() for p in model.parameters())
assert formula_total == actual_total, (formula_total, actual_total)
md("\n## Task 17 - Architecture and parameter count")
md("```\n" + str(model) + "\n```")
md(f"Formula: linear layers ({n_in}x64+64) + (64x32+32) + (32x1+1) = {formula_linear}; "
   f"batch-norm scale and shift 2x64 + 2x32 = {formula_bn}; total = **{formula_total}**.")
md(f"sum(p.numel() for p in model.parameters()) = **{actual_total}**. The two counts are equal (assertion passed).")
md("Hidden layers use linear, then batch normalisation, then ReLU. The output layer has neither. Linear weights use He (Kaiming normal) initialisation.")

# ---------- Task 18: loss and optimiser ----------
pos_weight = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)   # sigmoid + BCE, positive class up-weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
md("\n## Task 18 - Loss and optimiser")
md(f"BCEWithLogitsLoss with pos_weight = {pos_weight.item():.3f} (negatives / positives in the training part); "
   "Adam, initial learning rate 0.001, weight decay 1e-5; ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3).")

# ---------- Task 19: training loop ----------
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
                    batch_size=256, shuffle=True)
Xv = torch.from_numpy(X_val)

def predict_logits(m, X):
    m.eval()
    with torch.no_grad():                  # evaluation without gradient tracking
        return m(X)

MAX_EPOCHS, PATIENCE = 60, 8
best_pr, best_epoch, wait, best_state = -1.0, 0, 0, None
history, stopped_at = [], None
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()              # 1. zero the gradients
        logits = model(xb)                 # 2. forward pass
        loss = criterion(logits, yb)       # 3. loss
        loss.backward()                    # 4. backward pass
        optimizer.step()                   # 5. optimiser step
        total += loss.item() * len(xb); count += len(xb)
    train_loss = total / count
    val_pr = average_precision_score(y_val, torch.sigmoid(predict_logits(model, Xv)).numpy())
    lr_now = optimizer.param_groups[0]["lr"]          # learning rate used during this epoch
    scheduler.step(val_pr)
    improved = val_pr > best_pr + 1e-6
    if improved:
        best_pr, best_epoch, wait = val_pr, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        wait += 1
    history.append(dict(epoch=epoch, train_loss=round(train_loss, 4), val_pr_auc=round(val_pr, 4),
                        lr=lr_now, best_so_far="yes" if improved else ""))
    if wait >= PATIENCE:
        stopped_at = epoch
        break

md("\n## Task 19 - Training log (per epoch)")
md(pd.DataFrame(history).to_markdown(index=False))
if stopped_at:
    md(f"\nEarly stopping triggered at epoch **{stopped_at}** (no improvement in validation PR-AUC for {PATIENCE} epochs). "
       f"Best epoch {best_epoch}, validation PR-AUC {best_pr:.4f}.")
else:
    md(f"\nEarly stopping did not trigger; the {MAX_EPOCHS}-epoch cap was reached. Best epoch {best_epoch}, validation PR-AUC {best_pr:.4f}.")
lrs = sorted({h["lr"] for h in history}, reverse=True)
md(f"Learning rates seen: {lrs}. The scheduler halves the rate when validation PR-AUC stops improving for 3 epochs.")

# ---------- Task 20: checkpoint ----------
model.load_state_dict(best_state)
torch.save(model.state_dict(), "models/cancel_mlp.pt")
fresh = MLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = (predict_logits(model, Xv) - predict_logits(fresh, Xv)).abs().max().item()
assert diff < 1e-6, diff
md("\n## Task 20 - Checkpoint reload")
md(f"Best weights saved to models/cancel_mlp.pt ({os.path.getsize('models/cancel_mlp.pt') / 1e3:.1f} KB). "
   f"Reloaded into a freshly constructed model: max absolute logit difference on the validation set = {diff:.2e} (assertion lt 1e-6 passed).")
md("Only load model files from sources you trust: loading can execute arbitrary code.")

# ---------- Task 21: comparison on the test set ----------
md("\n## Task 21 - Neural network vs best Stage 2 model (test set)")
val_proba = torch.sigmoid(predict_logits(model, Xv)).numpy()
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
val_costs = np.array([cost_per_1000(y_val, (val_proba >= t).astype(int)) for t in ths])
nn_thr = float(ths[val_costs.argmin()])
s2_thr = float(thr_info["threshold"])
md(f"Threshold rule: lowest expected cost (120 x FN + 15 x FP, per 1,000 orders) over 0.05 to 0.95 in steps of 0.01. "
   f"Network threshold **{nn_thr}** (chosen on validation predictions); Stage 2 model ({thr_info['model']}) threshold **{s2_thr}** "
   f"(chosen on training out-of-fold predictions). The test set chose neither.")
nn_test = torch.sigmoid(predict_logits(model, torch.from_numpy(X_test))).numpy()
s2_test = stage2.predict_proba(test)[:, 1]
a = metrics_at(y_test, nn_test, nn_thr)
b = metrics_at(y_test, s2_test, s2_thr)
cmp_df = pd.DataFrame([
    dict(model="PyTorch MLP (64-32)", threshold=nn_thr, pr_auc=round(a["pr_auc"], 4), recall=round(a["recall"], 4),
         precision=round(a["precision"], 4), cost_per_1000_inr=round(a["cost"], 1), tn=a["tn"], fp=a["fp"], fn=a["fn"], tp=a["tp"]),
    dict(model=f"Stage 2: {thr_info['model']}", threshold=s2_thr, pr_auc=round(b["pr_auc"], 4), recall=round(b["recall"], 4),
         precision=round(b["precision"], 4), cost_per_1000_inr=round(b["cost"], 1), tn=b["tn"], fp=b["fp"], fn=b["fn"], tp=b["tp"]),
])
md(cmp_df.to_markdown(index=False))
md(f"No-skill PR-AUC on the test set = {y_test.mean():.4f}.")

nn_wins = (a["cost"] < 0.95 * b["cost"]) and (a["pr_auc"] > b["pr_auc"])
if nn_wins:
    rec = (f"Serve the neural network. It lowers cost to {a['cost']:.0f} INR per 1,000 orders from {b['cost']:.0f} and raises PR-AUC "
           f"to {a['pr_auc']:.3f} from {b['pr_auc']:.3f}, a gain big enough to justify extra complexity. Its drawbacks are lower "
           "interpretability (no simple coefficients, SHAP needed) and more upkeep: a PyTorch dependency, retraining, and batch-norm "
           "behaviour to monitor. Keep the Stage 2 model as a fallback and for explanations.")
else:
    rec = (f"Serve the Stage 2 {thr_info['model']} model. Its test cost is {b['cost']:.0f} INR per 1,000 orders against "
           f"{a['cost']:.0f} for the network, and its PR-AUC is {b['pr_auc']:.3f} against {a['pr_auc']:.3f}, so the network does not "
           "earn a clear accuracy gain. The linear model is easier to interpret (coefficients, SHAP), "
           "cheaper to run and maintain (scikit-learn only, a tiny file, no GPU or PyTorch), and easier to audit. "
           "Revisit the network if more data or features are added.")
assert len(rec.split()) <= 150, len(rec.split())
md(f"\n**Recommendation ({len(rec.split())} words):** {rec}")

open("reports/partB_neural_challenger.md", "w", encoding="utf-8").write("\n".join(R))
print("\nwrote reports/partB_neural_challenger.md")
