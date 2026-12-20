# Part B Stage 1 - ETA model (generated figures)

train rows 8942, test rows 2235 (completed orders with a delivery time)
data_version (SHA-256 of data/train.csv): `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`

## Task 1 - Baseline
Baseline (train mean) test RMSE: **14.123 min**; target (−30%): **9.886 min**

## Task 2 - Design-matrix rank
rank = 31, columns incl. intercept = 31

## Task 3 - Linear regression
Dropped (baseline) categories: {'city': 'Bengaluru', 'weather': 'clear', 'payment_mode': 'card', 'cuisine': 'Biryani', 'distance_band': 'long'}

Top 3 coefficients (numeric ones are per 1 SD, because features are scaled):
|                         |   minutes |
|:------------------------|----------:|
| cat__weather_heavy_rain |    13.917 |
| num__distance_km        |    10.593 |
| cat__weather_rain       |     5.866 |

kNN 5-fold CV RMSE per k:
|   k |   cv_rmse_mean |
|----:|---------------:|
|   3 |          8.116 |
|   5 |          7.676 |
|   7 |          7.519 |
|   9 |          7.448 |
|  11 |          7.415 |
|  13 |          7.395 |
|  15 |          7.397 |
|  17 |          7.41  |
|  19 |          7.421 |
|  21 |          7.431 |
|  23 |          7.452 |
|  25 |          7.469 |
|  27 |          7.491 |
|  29 |          7.511 |
|  31 |          7.527 |
Chosen k = 13

## Task 4 - Regularisation

ridge grid:
|   param_model__alpha |   cv_rmse |
|---------------------:|----------:|
|               0.001  |    5.395  |
|               0.0032 |    5.395  |
|               0.01   |    5.395  |
|               0.0316 |    5.395  |
|               0.1    |    5.395  |
|               0.3162 |    5.395  |
|               1      |    5.3949 |
|               3.1623 |    5.395  |
|              10      |    5.3959 |
|              31.6228 |    5.405  |
|             100      |    5.4614 |
|             316.228  |    5.6421 |
|            1000      |    5.9954 |
best: {'model__alpha': np.float64(1.0)}

lasso grid:
|   param_model__alpha |   cv_rmse |
|---------------------:|----------:|
|               0.0001 |    5.3949 |
|               0.0003 |    5.3948 |
|               0.0008 |    5.3945 |
|               0.0022 |    5.3938 |
|               0.006  |    5.393  |
|               0.0167 |    5.3925 |
|               0.0464 |    5.3985 |
|               0.1292 |    5.4694 |
|               0.3594 |    5.8055 |
|               1      |    6.4345 |
best: {'model__alpha': np.float64(0.016681005372000592)}

elasticnet grid:
|   param_model__alpha |   param_model__l1_ratio |   cv_rmse |
|---------------------:|------------------------:|----------:|
|               0.0001 |                     0.2 |    5.3949 |
|               0.0001 |                     0.5 |    5.3949 |
|               0.0001 |                     0.8 |    5.3949 |
|               0.0003 |                     0.2 |    5.3949 |
|               0.0003 |                     0.5 |    5.3948 |
|               0.0003 |                     0.8 |    5.3948 |
|               0.0008 |                     0.2 |    5.3949 |
|               0.0008 |                     0.5 |    5.3947 |
|               0.0008 |                     0.8 |    5.3946 |
|               0.0022 |                     0.2 |    5.3963 |
|               0.0022 |                     0.5 |    5.395  |
|               0.0022 |                     0.8 |    5.3941 |
|               0.006  |                     0.2 |    5.4066 |
|               0.006  |                     0.5 |    5.3993 |
|               0.006  |                     0.8 |    5.3946 |
|               0.0167 |                     0.2 |    5.4583 |
|               0.0167 |                     0.5 |    5.4276 |
|               0.0167 |                     0.8 |    5.4024 |
|               0.0464 |                     0.2 |    5.6111 |
|               0.0464 |                     0.5 |    5.5389 |
|               0.0464 |                     0.8 |    5.4527 |
|               0.1292 |                     0.2 |    5.896  |
|               0.1292 |                     0.5 |    5.7888 |
|               0.1292 |                     0.8 |    5.6397 |
|               0.3594 |                     0.2 |    6.4948 |
|               0.3594 |                     0.5 |    6.2527 |
|               0.3594 |                     0.8 |    6.0079 |
|               1      |                     0.2 |    8.0042 |
|               1      |                     0.5 |    7.49   |
|               1      |                     0.8 |    6.865  |
best: {'model__alpha': np.float64(0.002154434690031882), 'model__l1_ratio': 0.8}

Lasso zeroed 11 coefficients: ['num__items', 'num__rating', 'num__hour_sin', 'num__hour_cos', 'cat__city_Mumbai', 'cat__city_Pune', 'cat__payment_mode_cod', 'cat__payment_mode_wallet', 'cat__cuisine_Pizza', 'cat__cuisine_South Indian', 'cat__distance_band_medium']

## Task 5 - Tree ensembles
RF OOB R² 0.831 | ETA-validation R² 0.825 | test R² (reporting only) 0.830

Impurity importance (top 5):
|                          |   importance |
|:-------------------------|-------------:|
| num__distance_km         |       0.415  |
| num__avg_prep_min        |       0.135  |
| cat__distance_band_long  |       0.1344 |
| num__distance_x_rain     |       0.0645 |
| cat__distance_band_short |       0.0552 |

Permutation importance on ETA validation (top 5, RMSE increase):
|               |   importance |
|:--------------|-------------:|
| distance_km   |      10.6264 |
| restaurant_id |       2.843  |
| weather       |       2.0904 |
| order_ts      |       0.79   |
| rider_load    |       0.5812 |

XGBoost early stopping best iteration: 125

## Task 6 - Final model
Chosen: lasso (R04) params {"alpha": 0.016681005372000592}
Test RMSE 5.434 | MAE 4.095 | R² 0.852 | reduction vs baseline 61.5% → target met: True
Experiment log runs: 24

## Task 7 - Residuals
mean -0.036, std 5.435

By city:
| city      |   n |   rmse |   resid_std |
|:----------|----:|-------:|------------:|
| Bengaluru | 485 |  5.353 |       5.359 |
| Delhi     | 425 |  5.452 |       5.454 |
| Hyderabad | 397 |  5.489 |       5.495 |
| Mumbai    | 496 |  5.329 |       5.331 |
| Pune      | 432 |  5.571 |       5.55  |

By distance band:
| distance_km     |   n |   rmse |   resid_std |
|:----------------|----:|-------:|------------:|
| short (≤3 km)   | 920 |  4.385 |       4.386 |
| medium (3–7 km) | 960 |  4.919 |       4.91  |
| long (>7 km)    | 270 |  6.237 |       6.24  |

Distance missing: n 85, RMSE 13.092, resid std 13.142

## Task 8 - Artefact
`models/eta_pipeline.joblib` size 0.00 MB, SHA-256 `2df85f07bc365af74f1c7bd2447790ffbdf5b7176eb8b3e6439983795dfb9284`