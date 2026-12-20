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
Without refund_issued and delivery_time_min, test ROC-AUC = **0.8054** (vs 0.9979 with them).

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

**Default settings**: confusion matrix [[tn, fp], [fn, tp]] = [[2229, 6], [144, 13]]; precision 0.6842, recall 0.0828, F1 0.1477
Hand-computed precision, recall and F1 equal the library values (assertions passed).

Class prediction vs predicted probability, five test orders with the highest risk:
|   test_row |   predicted_probability |   predicted_class_at_0.5 |   actual |
|-----------:|------------------------:|-------------------------:|---------:|
|        373 |                  0.817  |                        1 |        1 |
|        911 |                  0.7578 |                        1 |        1 |
|       2138 |                  0.7459 |                        1 |        1 |
|       2315 |                  0.7376 |                        1 |        1 |
|       2348 |                  0.6916 |                        1 |        1 |
A class is just the probability cut at a threshold; the probability carries the ranking information.

**class_weight='balanced'**: confusion matrix [[tn, fp], [fn, tp]] = [[1656, 579], [41, 116]]; precision 0.1669, recall 0.7389, F1 0.2723
Hand-computed precision, recall and F1 equal the library values (assertions passed).

## Task 12 - Five approaches, stratified 5-fold CV (seed 42, same folds)
SMOTE sits inside an imblearn Pipeline after preprocessing, so it only resamples each training fold; validation folds and test are never oversampled.
| approach              |   precision |   recall |     f1 |   pr_auc |   pr_auc_std |   roc_auc |
|:----------------------|------------:|---------:|-------:|---------:|-------------:|----------:|
| a_logreg_default      |      0.4996 |   0.0479 | 0.0869 |   0.2635 |       0.0344 |    0.7799 |
| b_logreg_class_weight |      0.1531 |   0.687  | 0.2503 |   0.2497 |       0.0299 |    0.7775 |
| c_logreg_SMOTE        |      0.1558 |   0.6982 | 0.2547 |   0.2501 |       0.03   |    0.7755 |
| d_random_forest_cw    |      0.2004 |   0.5303 | 0.2906 |   0.255  |       0.0363 |    0.7755 |
| e_xgboost_spw         |      0.181  |   0.5768 | 0.2754 |   0.2527 |       0.0238 |    0.7697 |

Best by mean CV PR-AUC: **a_logreg_default** (0.2635). Gap to runner-up d_random_forest_cw: 0.0085; fold std of the best: 0.0344. This is a near-tie (gap below one fold standard deviation), but the stated criterion still picks the best mean.

## Task 13 - Decision tree and pruning
Unpruned (no depth limit): train PR-AUC 1.0000, test PR-AUC 0.0804, gap 0.9196, depth 21, leaves 751
Pruned (max_depth=4, min_samples_leaf=50): train PR-AUC 0.2033, test PR-AUC 0.2041, gap -0.0008, depth 4, leaves 14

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
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  -0.76
|   |   |   |   |--- class: 0

```

## Task 14 - Threshold tuning by business cost
Cost = (120 x FN + 15 x FP) / n x 1000, INR per 1,000 orders. Model: a_logreg_default. Thresholds chosen on training out-of-fold probabilities only.
Swept 91 thresholds from 0.05 to 0.95. Best threshold **0.1** (OOF cost 5641 INR per 1,000). OOF cost at 0.5: 7528.

Sample of the sweep:
|   threshold |   cost_per_1000 |
|------------:|----------------:|
|        0.05 |            6874 |
|        0.15 |            5902 |
|        0.25 |            6508 |
|        0.35 |            6973 |
|        0.45 |            7309 |
|        0.55 |            7640 |
|        0.65 |            7773 |
|        0.75 |            7807 |
|        0.85 |            7815 |
|        0.95 |            7851 |

Test-set results (threshold fixed beforehand):
| rule        |   cost_per_1000 |   recall |   precision |   tn |   fp |   fn |   tp |
|:------------|----------------:|---------:|------------:|-----:|-----:|-----:|-----:|
| chosen 0.1  |          5229.9 |   0.6051 |      0.2194 | 1897 |  338 |   62 |   95 |
| default 0.5 |          7261.7 |   0.0828 |      0.6842 | 2229 |    6 |  144 |   13 |
Test PR-AUC of the chosen model: 0.3374

## Task 15 - SHAP explanation (XGBoost)
Global importance (mean |SHAP|, top 5):
|                       |   mean_abs_shap |
|:----------------------|----------------:|
| num__rider_load       |          0.515  |
| num__distance_km      |          0.4655 |
| num__order_value_inr  |          0.4376 |
| cat__payment_mode_cod |          0.4061 |
| num__promo_used       |          0.2411 |

**highest risk** (test row 2138): base value 0.1322, raw margin 3.2568, base + sum(SHAP) = 3.2568 (assertion passed), predicted risk 96.3%
|                       |   shap (log-odds) |
|:----------------------|------------------:|
| num__distance_km      |            0.9078 |
| cat__payment_mode_cod |            0.6811 |
| num__rider_load       |            0.4831 |
Reading for operations: this order has a 96% model-estimated cancellation risk, mainly because of num__distance_km (raises risk), cat__payment_mode_cod (raises risk), num__rider_load (raises risk).

**near median** (test row 2112): base value 0.1322, raw margin -1.1351, base + sum(SHAP) = -1.1351 (assertion passed), predicted risk 24.3%
|                       |   shap (log-odds) |
|:----------------------|------------------:|
| num__rider_load       |           -0.6609 |
| cat__payment_mode_cod |           -0.3411 |
| num__restaurant_freq  |           -0.3007 |
Reading for operations: this order has a 24% model-estimated cancellation risk, mainly because of num__rider_load (lowers risk), cat__payment_mode_cod (lowers risk), num__restaurant_freq (lowers risk).

**lowest risk** (test row 1431): base value 0.1322, raw margin -4.7708, base + sum(SHAP) = -4.7708 (assertion passed), predicted risk 0.8%
|                   |   shap (log-odds) |
|:------------------|------------------:|
| num__rider_load   |           -1.2366 |
| num__avg_prep_min |           -1.0404 |
| num__promo_used   |           -0.6395 |
Reading for operations: this order has a 1% model-estimated cancellation risk, mainly because of num__rider_load (lowers risk), num__avg_prep_min (lowers risk), num__promo_used (lowers risk).

## Artefact
`models/cancel_pipeline.joblib` size 0.004 MB (under 25 MB). Reload check on 5 rows: [0.0193, 0.2063, 0.0111, 0.0075, 0.5299]
Only load model files from sources you trust: unpickling can execute arbitrary code.