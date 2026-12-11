# Zomato Orders – Capstone Project

Cleaning, delivery-time prediction, cancellation prediction and anomaly detection on ~12,000 food-delivery orders.

## Project structure
```
data/            raw + cleaned data, flagged orders
src/             all scripts
models/          saved models (.joblib)
reports/figures/ charts
```

## How to run
```
pip install pandas scikit-learn joblib matplotlib
python src/clean_orders.py
python src/explore.py
python src/train_delivery_model.py
python src/train_cancel_model.py
python src/detect_anomalies.py
python src/make_charts.py
python src/partC.py
```

## 1. Data cleaning
- 12,400 rows → 12,000 after removing 400 duplicates
- Two date formats parsed (0 failures), city names standardised to 5 cities
- Dropped rows with `items = 0` → **11,975 clean rows**, 0 missing values

## 2. Delivery-time model
Gradient boosting regressor, time-based split (oldest 80% train / newest 20% test).
Leaky columns (`cancelled`, `refund_issued`) and IDs excluded.

| Metric | Value |
|---|---|
| Baseline MAE (predict mean) | 11.17 min |
| **Model MAE** | **3.61 min** |
| R² | 0.883 |

The model cuts error by ~68% compared with the baseline.

![Predicted vs actual](reports/figures/delivery_pred_vs_actual.png)
![Delivery by weather](reports/figures/delivery_by_weather.png)

## 3. Cancellation model
Gradient boosting classifier with `class_weight="balanced"` (only 6.6% of orders are cancelled).
`refund_issued` and `delivery_time_min` excluded as leakage.

| Metric | Value |
|---|---|
| ROC-AUC | 0.736 |
| PR-AUC | 0.199 (baseline 0.066) |
| Recall (cancelled) | 0.43 |
| Precision (cancelled) | 0.22 |

The model catches 43% of cancellations, and its flags are ~3× more precise than random.
Accuracy (0.86) is not used as the main metric, because always predicting "not cancelled" would score ~0.93.

![Cancel by weather](reports/figures/cancel_by_weather.png)

## 4. Anomaly detection
Compared an Isolation Forest with a robust z-score rule (order value vs the city median).

| Method | Flagged | Precision | Recall | F1 |
|---|---|---|---|---|
| Robust z-score rule | 120 | 1.00 | 1.00 | 1.00 |

The rule finds all 120 known anomalies perfectly, because the anomalies in this dataset were created by inflating order value.
Real-world fraud would be more varied and harder to detect.

![Anomalies](reports/figures/anomalies.png)

## 5. Customer intelligence (Part C)
PCA on customer behaviour, plus item-based collaborative filtering that recommends the top 5 restaurants for Users 1, 2 and 3.

- Code: `src/partC.py`
- Full report: [reports/partC_customer_intelligence.md](reports/partC_customer_intelligence.md)

Users with few ratings (e.g. User 3, 3 ratings) get less varied recommendations, because predictions rely on only a few similar restaurants.



## Limitations & next steps
- Synthetic data: results, especially the anomaly results, are likely to be better than on real data
- Cancellation model could improve with customer history features (past cancel rate)
- Tune the decision threshold to match business cost of false alarms vs missed cancellations