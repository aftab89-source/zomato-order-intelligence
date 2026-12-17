# Part B Stage 2 - Cancellation-risk classifier (generated figures)

## Task 9 - Framing and imbalance
Positive class = order cancelled (cancelled == 1).
| cancelled     |   train |   test |
|:--------------|--------:|-------:|
| completed (0) |    8942 |   2235 |
| cancelled (1) |     626 |    157 |

'Never cancelled' dummy accuracy on test: **0.9344**
No-skill precision-recall AUC (= positive rate): train 0.0654, test **0.0656**

Accuracy and ROC-AUC are poor headline metrics here: a model that never flags anything scores about 93% accuracy, and ROC-AUC is dominated by the huge number of true negatives, so it can look good while few real cancellations are caught. Precision-recall AUC ignores true negatives and focuses on how well the rare positives are ranked, so it is preferred.

## Task 10 - Leakage audit
Logistic regression WITH refund_issued and delivery_time_min: test ROC-AUC = **0.9979** (reporting figure; leaky).
Without refund_issued and delivery_time_min, test ROC-AUC = **0.8050** (vs 0.9979 with them).

Why they are unavailable at order time: a refund is issued only after an order is cancelled or goes wrong, and delivery_time_min exists only once delivery has happened (it is missing for cancelled orders). Both encode the outcome, so they are removed.

Leakage register (excluded columns):

| column                  | reason                                                                     | decision    |
|:------------------------|:---------------------------------------------------------------------------|:------------|
| order_id                | Identifier, no predictive meaning                                          | Excluded    |
| customer_id             | Identifier; would let the model memorise customers                         | Excluded    |
| cancelled               | The target itself (Stage 2); outcome in Stage 1                            | Excluded    |
| refund_issued           | Happens after the outcome; leaks cancellation                              | Excluded    |
| delivery_time_min       | Known only after delivery; missing for cancelled orders; Stage 1 target    | Excluded    |
| prep_time_min           | Actual prep time is known only after cooking, not when the order is placed | Excluded    |
| rider_load              | Known to the dispatch system when the order is placed                      | Kept        |
| order_ts, restaurant_id | Replaced by hour features and restaurant frequency / joined attributes     | Transformed |

## Task 11 - Logistic regression at threshold 0.5

**Default settings**: confusion matrix [[tn, fp], [fn, tp]] = [[2228, 7], [144, 13]]; precision 0.65, recall 0.0828, F1 0.1469
Hand-computed precision, recall and F1 equal the library values (assertions passed).

Class prediction vs predicted probability, five test orders with the highest risk:
|   test_row |   predicted_probability |   predicted_class_at_0.5 |   actual |
|-----------:|------------------------:|-------------------------:|---------:|
|        373 |                  0.819  |                        1 |        1 |
|        911 |                  0.7599 |                        1 |        1 |
|       2138 |                  0.7433 |                        1 |        1 |
|       2315 |                  0.7364 |                        1 |        1 |
|       2348 |                  0.692  |                        1 |        1 |
A class is just the probability cut at a threshold; the probability carries the ranking information.

**class_weight='balanced'**: confusion matrix [[tn, fp], [fn, tp]] = [[1655, 580], [41, 116]]; precision 0.1667, recall 0.7389, F1 0.272
Hand-computed precision, recall and F1 equal the library values (assertions passed).

## Task 12 - Five approaches, stratified 5-fold CV (seed 42, same folds)
SMOTE sits inside an imblearn Pipeline after preprocessing, so it only resamples each training fold; validation folds and test are never oversampled.
| approach              |   precision |   recall |     f1 |   pr_auc |   pr_auc_std |   roc_auc |
|:----------------------|------------:|---------:|-------:|---------:|-------------:|----------:|
| a_logreg_default      |      0.4946 |   0.0495 | 0.0896 |   0.2616 |       0.035  |    0.778  |
| b_logreg_class_weight |      0.1528 |   0.6854 | 0.2498 |   0.2485 |       0.0315 |    0.7767 |
| c_logreg_SMOTE        |      0.1551 |   0.6918 | 0.2533 |   0.2493 |       0.0318 |    0.7746 |
| d_random_forest_cw    |      0.2005 |   0.5224 | 0.2895 |   0.255  |       0.0382 |    0.7747 |
| e_xgboost_spw         |      0.1775 |   0.5687 | 0.2703 |   0.2545 |       0.0222 |    0.7695 |

Best by mean CV PR-AUC: **a_logreg_default** (0.2616). Gap to runner-up d_random_forest_cw: 0.0066; fold std of the best: 0.0350. This is a near-tie (gap below one fold standard deviation), but the stated criterion still picks the best mean.

## Task 13 - Decision tree and pruning
Unpruned (no depth limit): train PR-AUC 1.0000, test PR-AUC 0.0855, gap 0.9145, depth 21, leaves 747
Pruned (max_depth=4, min_samples_leaf=50): train PR-AUC 0.2033, test PR-AUC 0.2071, gap -0.0038, depth 4, leaves 14

Root Gini by hand 0.1222916096 = library 0.1222916096 (assertion passed)

Pruned tree rules (depth at most 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  -0.76
|   |   |   |   |--- class: 0

```

## Task 14 - Threshold tuning by business cost
Cost = (120 x FN + 15 x FP) / n x 1000, INR per 1,000 orders. Model: a_logreg_default. Thresholds chosen on training out-of-fold probabilities only.
Swept 91 thresholds from 0.05 to 0.95. Best threshold **0.12** (OOF cost 5700 INR per 1,000). OOF cost at 0.5: 7517.

Sample of the sweep:
|   threshold |   cost_per_1000 |
|------------:|----------------:|
|        0.05 |            6853 |
|        0.15 |            5832 |
|        0.25 |            6517 |
|        0.35 |            6973 |
|        0.45 |            7310 |
|        0.55 |            7625 |
|        0.65 |            7774 |
|        0.75 |            7806 |
|        0.85 |            7814 |
|        0.95 |            7851 |

Test-set results (threshold fixed beforehand):
| rule        |   cost_per_1000 |   recall |   precision |   tn |   fp |   fn |   tp |
|:------------|----------------:|---------:|------------:|-----:|-----:|-----:|-----:|
| chosen 0.12 |          5248.7 |   0.5414 |      0.2457 | 1974 |  261 |   72 |   85 |
| default 0.5 |          7268   |   0.0828 |      0.65   | 2228 |    7 |  144 |   13 |
Test PR-AUC of the chosen model: 0.3367

## Task 15 - SHAP explanation (XGBoost)
Global importance (mean |SHAP|, top 5):
|                       |   mean_abs_shap |
|:----------------------|----------------:|
| num__rider_load       |          0.4982 |
| num__order_value_inr  |          0.4587 |
| num__distance_km      |          0.4474 |
| cat__payment_mode_cod |          0.4198 |
| num__promo_used       |          0.2426 |

**highest risk** (test row 2138): base value 0.1297, raw margin 3.1110, base + sum(SHAP) = 3.1110 (assertion passed), predicted risk 95.7%
|                       |   shap (log-odds) |
|:----------------------|------------------:|
| num__distance_km      |            0.8914 |
| cat__payment_mode_cod |            0.6909 |
| num__rider_load       |            0.5008 |
Reading for operations: this order has a 96% model-estimated cancellation risk, mainly because of num__distance_km (raises risk), cat__payment_mode_cod (raises risk), num__rider_load (raises risk).

**near median** (test row 1341): base value 0.1297, raw margin -1.1126, base + sum(SHAP) = -1.1126 (assertion passed), predicted risk 24.7%
|                  |   shap (log-odds) |
|:-----------------|------------------:|
| num__rider_load  |           -0.8794 |
| num__distance_km |            0.3632 |
| num__promo_used  |           -0.3596 |
Reading for operations: this order has a 25% model-estimated cancellation risk, mainly because of num__rider_load (lowers risk), num__distance_km (raises risk), num__promo_used (lowers risk).

**lowest risk** (test row 412): base value 0.1297, raw margin -4.7805, base + sum(SHAP) = -4.7805 (assertion passed), predicted risk 0.8%
|                      |   shap (log-odds) |
|:---------------------|------------------:|
| num__order_value_inr |           -1.4659 |
| num__distance_km     |           -0.9316 |
| num__rider_load      |           -0.8119 |
Reading for operations: this order has a 1% model-estimated cancellation risk, mainly because of num__order_value_inr (lowers risk), num__distance_km (lowers risk), num__rider_load (lowers risk).

## Artefact
`models/cancel_pipeline.joblib` size 0.004 MB (under 25 MB). Reload check on 5 rows: [0.0193, 0.2049, 0.0112, 0.0075, 0.53]
Only load model files from sources you trust: unpickling can execute arbitrary code.