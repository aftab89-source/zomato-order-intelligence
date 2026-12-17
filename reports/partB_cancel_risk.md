# Part B Stage 2 - Cancellation-risk classifier (generated figures)

## Task 9 - Framing and imbalance
Positive class = order cancelled (cancelled == 1).
| cancelled     |   train |   test |
|:--------------|--------:|-------:|
| completed (0) |    8953 |   2238 |
| cancelled (1) |     627 |    157 |

'Never cancelled' dummy accuracy on test: **0.9344**
No-skill precision-recall AUC (= positive rate): train 0.0654, test **0.0656**

Accuracy and ROC-AUC are poor headline metrics here: a model that never flags anything scores about 93% accuracy, and ROC-AUC is dominated by the huge number of true negatives, so it can look good while few real cancellations are caught. Precision-recall AUC ignores true negatives and focuses on how well the rare positives are ranked, so it is preferred.

## Task 10 - Leakage audit
Logistic regression WITH refund_issued and delivery_time_min: test ROC-AUC = **0.9969** (reporting figure; leaky).
Without refund_issued and delivery_time_min, test ROC-AUC = **0.7787** (vs 0.9969 with them).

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

**Default settings**: confusion matrix [[tn, fp], [fn, tp]] = [[2230, 8], [147, 10]]; precision 0.5556, recall 0.0637, F1 0.1143
Hand-computed precision, recall and F1 equal the library values (assertions passed).

Class prediction vs predicted probability, five test orders with the highest risk:
|   test_row |   predicted_probability |   predicted_class_at_0.5 |   actual |
|-----------:|------------------------:|-------------------------:|---------:|
|       1667 |                  0.7077 |                        1 |        0 |
|       1726 |                  0.6795 |                        1 |        1 |
|        393 |                  0.6697 |                        1 |        0 |
|        532 |                  0.6504 |                        1 |        0 |
|        103 |                  0.6493 |                        1 |        0 |
A class is just the probability cut at a threshold; the probability carries the ranking information.

**class_weight='balanced'**: confusion matrix [[tn, fp], [fn, tp]] = [[1650, 588], [48, 109]]; precision 0.1564, recall 0.6943, F1 0.2553
Hand-computed precision, recall and F1 equal the library values (assertions passed).

## Task 12 - Five approaches, stratified 5-fold CV (seed 42, same folds)
SMOTE sits inside an imblearn Pipeline after preprocessing, so it only resamples each training fold; validation folds and test are never oversampled.
| approach              |   precision |   recall |     f1 |   pr_auc |   pr_auc_std |   roc_auc |
|:----------------------|------------:|---------:|-------:|---------:|-------------:|----------:|
| a_logreg_default      |      0.5365 |   0.0686 | 0.1214 |   0.284  |       0.0238 |    0.792  |
| b_logreg_class_weight |      0.1574 |   0.7048 | 0.2573 |   0.278  |       0.026  |    0.7926 |
| c_logreg_SMOTE        |      0.1535 |   0.684  | 0.2507 |   0.2744 |       0.0299 |    0.7883 |
| d_random_forest_cw    |      0.1926 |   0.515  | 0.2801 |   0.2622 |       0.0265 |    0.7779 |
| e_xgboost_spw         |      0.18   |   0.5532 | 0.2715 |   0.2689 |       0.0342 |    0.7764 |

Best by mean CV PR-AUC: **a_logreg_default** (0.2840). Gap to runner-up b_logreg_class_weight: 0.0060; fold std of the best: 0.0238. This is a near-tie (gap below one fold standard deviation), but the stated criterion still picks the best mean.

## Task 13 - Decision tree and pruning
Unpruned (no depth limit): train PR-AUC 1.0000, test PR-AUC 0.0793, gap 0.9207, depth 26, leaves 766
Pruned (max_depth=4, min_samples_leaf=50): train PR-AUC 0.2237, test PR-AUC 0.1736, gap 0.0500, depth 4, leaves 15

Root Gini by hand 0.1223305992 = library 0.1223305992 (assertion passed)

Pruned tree rules (depth at most 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.03
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.03
|   |   |   |--- num__rider_load <= 1.77
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.77
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.06
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.06
|   |   |   |--- num__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.10
|   |   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- num__order_value_inr <= 0.07
|   |   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.07
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.15
|   |   |   |--- num__distance_km <= 2.24
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.24
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.15
|   |   |   |--- num__hour_sin <= -0.47
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_sin >  -0.47
|   |   |   |   |--- class: 0

```

## Task 14 - Threshold tuning by business cost
Cost = (120 x FN + 15 x FP) / n x 1000, INR per 1,000 orders. Model: a_logreg_default. Thresholds chosen on training out-of-fold probabilities only.
Swept 91 thresholds from 0.05 to 0.95. Best threshold **0.12** (OOF cost 5510 INR per 1,000). OOF cost at 0.5: 7376.

Sample of the sweep:
|   threshold |   cost_per_1000 |
|------------:|----------------:|
|        0.05 |            6673 |
|        0.15 |            5688 |
|        0.25 |            6243 |
|        0.35 |            6878 |
|        0.45 |            7217 |
|        0.55 |            7517 |
|        0.65 |            7700 |
|        0.75 |            7755 |
|        0.85 |            7829 |
|        0.95 |            7854 |

Test-set results (threshold fixed beforehand):
| rule        |   cost_per_1000 |   recall |   precision |   tn |   fp |   fn |   tp |
|:------------|----------------:|---------:|------------:|-----:|-----:|-----:|-----:|
| chosen 0.12 |          5824.6 |   0.4777 |      0.2149 | 1964 |  274 |   82 |   75 |
| default 0.5 |          7415.4 |   0.0637 |      0.5556 | 2230 |    8 |  147 |   10 |
Test PR-AUC of the chosen model: 0.2309

## Task 15 - SHAP explanation (XGBoost)
Global importance (mean |SHAP|, top 5):
|                       |   mean_abs_shap |
|:----------------------|----------------:|
| num__distance_km      |          0.5179 |
| num__order_value_inr  |          0.4662 |
| num__rider_load       |          0.4607 |
| cat__payment_mode_cod |          0.3877 |
| num__promo_used       |          0.2345 |

**highest risk** (test row 2343): base value 0.1333, raw margin 2.8707, base + sum(SHAP) = 2.8707 (assertion passed), predicted risk 94.6%
|                       |   shap (log-odds) |
|:----------------------|------------------:|
| num__rider_load       |            2.0504 |
| cat__payment_mode_cod |            0.8236 |
| num__distance_km      |           -0.5064 |
Reading for operations: this order has a 95% model-estimated cancellation risk, mainly because of num__rider_load (raises risk), cat__payment_mode_cod (raises risk), num__distance_km (lowers risk).

**near median** (test row 1845): base value 0.1333, raw margin -1.1128, base + sum(SHAP) = -1.1128 (assertion passed), predicted risk 24.7%
|                       |   shap (log-odds) |
|:----------------------|------------------:|
| num__order_value_inr  |           -0.5741 |
| num__rider_load       |           -0.5124 |
| cat__payment_mode_cod |           -0.2959 |
Reading for operations: this order has a 25% model-estimated cancellation risk, mainly because of num__order_value_inr (lowers risk), num__rider_load (lowers risk), cat__payment_mode_cod (lowers risk).

**lowest risk** (test row 1286): base value 0.1333, raw margin -4.3306, base + sum(SHAP) = -4.3306 (assertion passed), predicted risk 1.3%
|                   |   shap (log-odds) |
|:------------------|------------------:|
| num__rider_load   |           -1.2042 |
| num__avg_prep_min |           -1.0157 |
| num__distance_km  |           -0.7776 |
Reading for operations: this order has a 1% model-estimated cancellation risk, mainly because of num__rider_load (lowers risk), num__avg_prep_min (lowers risk), num__distance_km (lowers risk).

## Artefact
`models/cancel_pipeline.joblib` size 0.004 MB (under 25 MB). Reload check on 5 rows: [0.0488, 0.103, 0.2258, 0.1709, 0.0516]
Only load model files from sources you trust: unpickling can execute arbitrary code.