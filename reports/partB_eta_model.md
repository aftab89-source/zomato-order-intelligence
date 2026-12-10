# Part B Stage 1 - ETA model (generated figures)

train rows 8953, test rows 2238 (completed orders with a delivery time)
data_version (SHA-256 of data/train.csv): `ae6dd63e2a6eefe5a1053eea96d82640bee6e1622b90deaafde7a36e33e9a542`

## Task 1 - Baseline
Baseline (train mean) test RMSE: **14.213 min**; target (−30%): **9.949 min**

## Task 2 - Design-matrix rank
rank = 31, columns incl. intercept = 31

## Task 3 - Linear regression
Dropped (baseline) categories: {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_band': 'long'}

Top 3 coefficients (numeric ones are per 1 SD, because features are scaled):
|                         |   minutes |
|:------------------------|----------:|
| cat__weather_heavy_rain |    13.638 |
| num__distance_km        |    10.553 |
| cat__weather_rain       |     5.707 |

kNN 5-fold CV RMSE per k:
|   k |   cv_rmse_mean |
|----:|---------------:|
|   3 |          8.028 |
|   5 |          7.638 |
|   7 |          7.471 |
|   9 |          7.411 |
|  11 |          7.358 |
|  13 |          7.358 |
|  15 |          7.353 |
|  17 |          7.37  |
|  19 |          7.382 |
|  21 |          7.396 |
|  23 |          7.428 |
|  25 |          7.453 |
|  27 |          7.47  |
|  29 |          7.493 |
|  31 |          7.512 |
Chosen k = 15

## Task 4 - Regularisation

ridge grid:
|   param_model__alpha |   cv_rmse |
|---------------------:|----------:|
|               0.001  |    5.4362 |
|               0.0032 |    5.4362 |
|               0.01   |    5.4362 |
|               0.0316 |    5.4362 |
|               0.1    |    5.4362 |
|               0.3162 |    5.4362 |
|               1      |    5.4361 |
|               3.1623 |    5.4361 |
|              10      |    5.4369 |
|              31.6228 |    5.4457 |
|             100      |    5.4994 |
|             316.228  |    5.6635 |
|            1000      |    5.9911 |
best: {'model__alpha': np.float64(3.1622776601683795)}

lasso grid:
|   param_model__alpha |   cv_rmse |
|---------------------:|----------:|
|               0.0001 |    5.4361 |
|               0.0003 |    5.4359 |
|               0.0008 |    5.4355 |
|               0.0022 |    5.4344 |
|               0.006  |    5.4324 |
|               0.0167 |    5.4315 |
|               0.0464 |    5.4373 |
|               0.1292 |    5.5123 |
|               0.3594 |    5.8102 |
|               1      |    6.4055 |
best: {'model__alpha': np.float64(0.016681005372000592)}

elasticnet grid:
|   param_model__alpha |   param_model__l1_ratio |   cv_rmse |
|---------------------:|------------------------:|----------:|
|               0.0001 |                     0.2 |    5.4361 |
|               0.0001 |                     0.5 |    5.4361 |
|               0.0001 |                     0.8 |    5.4361 |
|               0.0003 |                     0.2 |    5.4361 |
|               0.0003 |                     0.5 |    5.436  |
|               0.0003 |                     0.8 |    5.436  |
|               0.0008 |                     0.2 |    5.436  |
|               0.0008 |                     0.5 |    5.4358 |
|               0.0008 |                     0.8 |    5.4356 |
|               0.0022 |                     0.2 |    5.4371 |
|               0.0022 |                     0.5 |    5.4357 |
|               0.0022 |                     0.8 |    5.4347 |
|               0.006  |                     0.2 |    5.447  |
|               0.006  |                     0.5 |    5.4395 |
|               0.006  |                     0.8 |    5.4342 |
|               0.0167 |                     0.2 |    5.496  |
|               0.0167 |                     0.5 |    5.4665 |
|               0.0167 |                     0.8 |    5.4414 |
|               0.0464 |                     0.2 |    5.6354 |
|               0.0464 |                     0.5 |    5.5706 |
|               0.0464 |                     0.8 |    5.491  |
|               0.1292 |                     0.2 |    5.896  |
|               0.1292 |                     0.5 |    5.7964 |
|               0.1292 |                     0.8 |    5.6659 |
|               0.3594 |                     0.2 |    6.4831 |
|               0.3594 |                     0.5 |    6.2398 |
|               0.3594 |                     0.8 |    5.9986 |
|               1      |                     0.2 |    7.9917 |
|               1      |                     0.5 |    7.4764 |
|               1      |                     0.8 |    6.8415 |
best: {'model__alpha': np.float64(0.005994842503189409), 'model__l1_ratio': 0.8}

Lasso zeroed 12 coefficients: ['num__order_value_inr', 'num__promo_used', 'num__rating', 'num__price_tier', 'num__hour', 'cat__city_Delhi', 'cat__city_Hyderabad', 'cat__city_Mumbai', 'cat__city_Pune', 'cat__payment_mode_cod', 'cat__cuisine_Pizza', 'cat__distance_band_medium']

## Task 5 - Tree ensembles
RF OOB R² 0.825 | ETA-validation R² 0.846 | test R² (reporting only) 0.833

Impurity importance (top 5):
|                          |   importance |
|:-------------------------|-------------:|
| num__distance_km         |       0.4108 |
| num__avg_prep_min        |       0.1323 |
| cat__distance_band_long  |       0.1321 |
| num__distance_x_rain     |       0.0719 |
| cat__distance_band_short |       0.0606 |

Permutation importance on ETA validation (top 5, RMSE increase):
|               |   importance |
|:--------------|-------------:|
| distance_km   |      11.1622 |
| restaurant_id |       2.7465 |
| weather       |       2.1954 |
| order_ts      |       0.8237 |
| rider_load    |       0.5689 |

XGBoost early stopping best iteration: 124

## Task 6 - Final model
Chosen: lasso (R04) params {"alpha": 0.016681005372000592}
Test RMSE 5.344 | MAE 4.070 | R² 0.858 | reduction vs baseline 62.4% → target met: True
Experiment log runs: 24

## Task 7 - Residuals
mean 0.042, std 5.345

By city:
| city      |   n |   rmse |   resid_std |
|:----------|----:|-------:|------------:|
| Bengaluru | 455 |  5.441 |       5.445 |
| Delhi     | 419 |  5.37  |       5.375 |
| Hyderabad | 404 |  5.392 |       5.372 |
| Mumbai    | 527 |  5.327 |       5.332 |
| Pune      | 433 |  5.191 |       5.19  |

By distance band:
| distance_km     |    n |   rmse |   resid_std |
|:----------------|-----:|-------:|------------:|
| short (≤3 km)   |  842 |  4.279 |       4.279 |
| medium (3–7 km) | 1089 |  5.84  |       5.843 |
| long (>7 km)    |  307 |  6.082 |       6.092 |

Distance missing: n 0, RMSE nan, resid std nan

## Task 8 - Artefact
`models/eta_pipeline.joblib` size 0.00 MB, SHA-256 `0605e001de88c5682a3a136c353257ea0d61a6e0a2071d95f462bc8cf00261cc`