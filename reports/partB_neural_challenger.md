# Part B Stage 3 - Neural-network challenger (generated figures)

Input features after Stage 2 preprocessing: 31. Train part 7654 rows, validation part 1914 rows (stratified 80/20, seed 42). Positive rate: train part 0.0655, validation 0.0653.

## Task 17 - Architecture and parameter count
```
MLP(
  (fc1): Linear(in_features=31, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
  (act): ReLU()
)
```
Formula: linear layers (31x64+64) + (64x32+32) + (32x1+1) = 4161; batch-norm scale and shift 2x64 + 2x32 = 192; total = **4353**.
sum(p.numel() for p in model.parameters()) = **4353**. The two counts are equal (assertion passed).
Hidden layers use linear, then batch normalisation, then ReLU. The output layer has neither. Linear weights use He (Kaiming normal) initialisation.

## Task 18 - Loss and optimiser
BCEWithLogitsLoss with pos_weight = 14.277 (negatives / positives in the training part); Adam, initial learning rate 0.001, weight decay 1e-5; ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3).

## Task 19 - Training log (per epoch)
|   epoch |   train_loss |   val_pr_auc |     lr | best_so_far   |
|--------:|-------------:|-------------:|-------:|:--------------|
|       1 |       1.3416 |       0.1845 | 0.001  | yes           |
|       2 |       1.1676 |       0.2238 | 0.001  | yes           |
|       3 |       1.1078 |       0.2443 | 0.001  | yes           |
|       4 |       1.0703 |       0.2564 | 0.001  | yes           |
|       5 |       1.0444 |       0.2585 | 0.001  | yes           |
|       6 |       1.0226 |       0.2574 | 0.001  |               |
|       7 |       1.0033 |       0.2584 | 0.001  |               |
|       8 |       0.9869 |       0.2637 | 0.001  | yes           |
|       9 |       0.9698 |       0.2599 | 0.001  |               |
|      10 |       0.9597 |       0.2608 | 0.001  |               |
|      11 |       0.9495 |       0.2628 | 0.001  |               |
|      12 |       0.9352 |       0.2528 | 0.001  |               |
|      13 |       0.9129 |       0.2591 | 0.0005 |               |
|      14 |       0.9084 |       0.2616 | 0.0005 |               |
|      15 |       0.9021 |       0.2547 | 0.0005 |               |
|      16 |       0.8971 |       0.2609 | 0.0005 |               |

Early stopping triggered at epoch **16** (no improvement in validation PR-AUC for 8 epochs). Best epoch 8, validation PR-AUC 0.2637.
Learning rates seen: [0.001, 0.0005]. The scheduler halves the rate when validation PR-AUC stops improving for 3 epochs.

## Task 20 - Checkpoint reload
Best weights saved to models/cancel_mlp.pt (23.9 KB). Reloaded into a freshly constructed model: max absolute logit difference on the validation set = 0.00e+00 (assertion lt 1e-6 passed).
Only load model files from sources you trust: loading can execute arbitrary code.

## Task 21 - Neural network vs best Stage 2 model (test set)
Threshold rule: lowest expected cost (120 x FN + 15 x FP, per 1,000 orders) over 0.05 to 0.95 in steps of 0.01. Network threshold **0.67** (chosen on validation predictions); Stage 2 model (a_logreg_default) threshold **0.10** (chosen on training out-of-fold predictions). The test set chose neither.
| model                     |   threshold |   pr_auc |   recall |   precision |   cost_per_1000_inr |   tn |   fp |   fn |   tp |
|:--------------------------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|-----:|-----:|
| PyTorch MLP (64-32)       |        0.67 |   0.2769 |   0.4586 |      0.2338 |              5744.1 | 1999 |  236 |   85 |   72 |
| Stage 2: a_logreg_default |        0.10 |   0.3367 |   0.6051 |      0.2194 |              5229.9 | 1897 |  338 |   62 |   95 |
No-skill PR-AUC on the test set = 0.0656.

**Recommendation (74 words):** Serve the Stage 2 a_logreg_default model. Its test cost is 5230 INR per 1,000 orders against 5744 for the network, and its PR-AUC is 0.337 against 0.277, so the network does not earn a clear accuracy gain. The linear model is easier to interpret (coefficients, SHAP), cheaper to run and maintain (scikit-learn only, a tiny file, no GPU or PyTorch), and easier to audit. Revisit the network if more data or features are added.
