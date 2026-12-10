# Part B Stage 3 - Neural-network challenger (generated figures)

Input features after Stage 2 preprocessing: 30. Train part 7664 rows, validation part 1916 rows (stratified 80/20, seed 42). Positive rate: train part 0.0655, validation 0.0652.

## Task 17 - Architecture and parameter count
```
MLP(
  (fc1): Linear(in_features=30, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
  (act): ReLU()
)
```
Formula: linear layers (30x64+64) + (64x32+32) + (32x1+1) = 4097; batch-norm scale and shift 2x64 + 2x32 = 192; total = **4289**.
sum(p.numel() for p in model.parameters()) = **4289**. The two counts are equal (assertion passed).
Hidden layers use linear, then batch normalisation, then ReLU. The output layer has neither. Linear weights use He (Kaiming normal) initialisation.

## Task 18 - Loss and optimiser
BCEWithLogitsLoss with pos_weight = 14.267 (negatives / positives in the training part); Adam, initial learning rate 0.001, weight decay 1e-5; ReduceLROnPlateau on validation PR-AUC (factor 0.5, patience 3).

## Task 19 - Training log (per epoch)
|   epoch |   train_loss |   val_pr_auc |     lr | best_so_far   |
|--------:|-------------:|-------------:|-------:|:--------------|
|       1 |       1.3354 |       0.1095 | 0.001  | yes           |
|       2 |       1.1623 |       0.1726 | 0.001  | yes           |
|       3 |       1.0942 |       0.2051 | 0.001  | yes           |
|       4 |       1.0521 |       0.2164 | 0.001  | yes           |
|       5 |       1.0185 |       0.2354 | 0.001  | yes           |
|       6 |       0.9966 |       0.2454 | 0.001  | yes           |
|       7 |       0.975  |       0.2496 | 0.001  | yes           |
|       8 |       0.9555 |       0.2581 | 0.001  | yes           |
|       9 |       0.9434 |       0.2564 | 0.001  |               |
|      10 |       0.9287 |       0.2681 | 0.001  | yes           |
|      11 |       0.9117 |       0.2615 | 0.001  |               |
|      12 |       0.9017 |       0.2668 | 0.001  |               |
|      13 |       0.8898 |       0.274  | 0.001  | yes           |
|      14 |       0.8774 |       0.267  | 0.001  |               |
|      15 |       0.8619 |       0.261  | 0.001  |               |
|      16 |       0.8557 |       0.2673 | 0.001  |               |
|      17 |       0.8381 |       0.2583 | 0.001  |               |
|      18 |       0.8196 |       0.264  | 0.0005 |               |
|      19 |       0.8185 |       0.2593 | 0.0005 |               |
|      20 |       0.8068 |       0.2595 | 0.0005 |               |
|      21 |       0.7995 |       0.2559 | 0.0005 |               |

Early stopping triggered at epoch **21** (no improvement in validation PR-AUC for 8 epochs). Best epoch 13, validation PR-AUC 0.2740.
Learning rates seen: [0.001, 0.0005]. The scheduler halves the rate when validation PR-AUC stops improving for 3 epochs.

## Task 20 - Checkpoint reload
Best weights saved to models/cancel_mlp.pt (23.6 KB). Reloaded into a freshly constructed model: max absolute logit difference on the validation set = 0.00e+00 (assertion lt 1e-6 passed).
Only load model files from sources you trust: loading can execute arbitrary code.

## Task 21 - Neural network vs best Stage 2 model (test set)
Threshold rule: lowest expected cost (120 x FN + 15 x FP, per 1,000 orders) over 0.05 to 0.95 in steps of 0.01. Network threshold **0.55** (chosen on validation predictions); Stage 2 model (a_logreg_default) threshold **0.12** (chosen on training out-of-fold predictions). The test set chose neither.
| model                     |   threshold |   pr_auc |   recall |   precision |   cost_per_1000_inr |   tn |   fp |   fn |   tp |
|:--------------------------|------------:|---------:|---------:|------------:|--------------------:|-----:|-----:|-----:|-----:|
| PyTorch MLP (64-32)       |        0.55 |   0.2096 |   0.586  |      0.1697 |              6075.2 | 1788 |  450 |   65 |   92 |
| Stage 2: a_logreg_default |        0.12 |   0.2309 |   0.4777 |      0.2149 |              5824.6 | 1964 |  274 |   82 |   75 |
No-skill PR-AUC on the test set = 0.0656.

**Recommendation (74 words):** Serve the Stage 2 a_logreg_default model. Its test cost is 5825 INR per 1,000 orders against 6075 for the network, and its PR-AUC is 0.231 against 0.210, so the network does not earn a clear accuracy gain. The linear model is easier to interpret (coefficients, SHAP), cheaper to run and maintain (scikit-learn only, a tiny file, no GPU or PyTorch), and easier to audit. Revisit the network if more data or features are added.