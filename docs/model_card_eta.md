# Model card: delivery-time (ETA) regression

## Intended use
Shows customers an estimated delivery time in minutes when they place an order. It is not used to dispatch riders or to make decisions about individual customers.

## Training data
- Source: data/train.csv, produced by data/generate_data.py and cleaned in Part A.
- Training rows: 9,580. Test rows: 2,395. The test set was used only for the final report, never for choices.
- Target: delivery_time_min (cancelled orders have no delivery time and are excluded).
- Features: build_features in src/features.py (restaurant join, hour, peak-hour flag 19 to 21, sine/cosine hour, frequency-encoded restaurant, plus raw order inputs).
- Model chosen by lowest cross-validated RMSE; details in experiments/experiment_log.csv (FINAL row).

## Metrics (test set)
- Baseline RMSE (predict training mean): [FILL IN] minutes
- Final model RMSE: [FILL IN] minutes
- Final model MAE: [FILL IN] minutes
- Final model R-squared: [FILL IN]
- Reduction versus baseline: [FILL IN] percent (target: at least 30 percent)
- Per-city and per-distance-band RMSE: see reports/partB_eta_model.md, Task 7.

## Limitations
- The model cannot see live traffic, rider location or restaurant queues, so sudden delays are not predicted.
- Orders with a missing distance_km and long-distance orders have less reliable estimates.
- The data is synthetic, so real-world accuracy is unknown until it is checked on live orders.

## Ethical considerations
- Customers plan around the estimate, so a city with consistently late estimates would be treated unfairly. Error is monitored by city (see the Part E report).
- No personal identifiers (customer_id, order_id) are used as features.
- The model file must never be loaded from an untrusted source, because joblib files can run code when loaded.
