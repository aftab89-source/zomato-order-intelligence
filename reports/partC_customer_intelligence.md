# Part C - Customer intelligence, anomaly detection and recommendation (generated figures)

## 1. Segmentation - K-Means (10 initialisations, seed 42) on standardised features

| K | WCSS | Dunn | WCSS drop vs K-1 |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 | 0.0000 |
| 3 | 900.6426 | 0.3342 | 2686.3999 |
| 4 | 811.7905 | 0.0108 | 88.8521 |
| 5 | 741.7513 | 0.0138 | 70.0392 |
| 6 | 702.1487 | 0.0282 | 39.6027 |
| 7 | 667.2131 | 0.0282 | 34.9356 |

**Chosen K = 3.** Elbow: WCSS falls steeply up to K = 3 and only gradually after it (see the 'drop' column). Dunn index: highest at K = 3 - the same K, so both columns agree. A higher Dunn index means compact, well-separated clusters, so K = 3 is the point where adding clusters stops buying real separation.

## 2. Segment profiles (K = 3, unscaled means)

| name | segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|
| Late-night premium spenders | 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Keep more riders and partner kitchens open from 22:00 to 02:00, and promote premium late-night menus without discounts. |
| Occasional budget users | 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Send a time-limited reactivation offer on low-priced combos to raise monthly orders. |
| Frequent deal-seekers | 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Move them from one-off coupons to a Gold-style subscription, so promo cost is capped while order frequency stays high. |

### PCA on the four standardised features

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Sum of ratios = 1.000000. Components needed for 95% variance: **3**.

| segment | PC1 | PC2 |
|---|---|---|
| Late-night premium spenders | 1.4340 | 2.2305 |
| Occasional budget users | -1.5106 | 0.0398 |
| Frequent deal-seekers | 1.2697 | -1.2700 |

**Limitation:** PCA is linear and keeps only directions of maximum variance, so its components mix frequency, spend, promo and late-night behaviour and are hard to name for the business. The 2-D view keeps about 94% of the variance, so the remaining 6% (needed to reach 95% with 3 components) is lost, along with any non-linear structure that could separate customers.

## 3. Anomaly detection (11975 cleaned orders, train + test; 120 true anomalies from anomaly_truth.csv)

| method | flagged | TP | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score (abs z above 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5 x IQR) | 157 | 120 | 0.7643 | 1.0000 | 0.8664 |
| Isolation forest (contamination 0.01) | 120 | 119 | 0.9917 | 0.9917 | 0.9917 |

## 4. Isolation-forest sensitivity to contamination

| method | flagged | TP | precision | recall | F1 |
|---|---|---|---|---|---|
| Isolation forest (0.005) | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest (0.01) | 120 | 119 | 0.9917 | 0.9917 | 0.9917 |
| Isolation forest (0.02) | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment.** I would deploy **z-score (abs z above 3)**, which has the highest F1 (1.000) in my tables. A z-score rule fails when data are strongly skewed, so mean and SD misdescribe normal orders, and when many extremes inflate the mean and SD and hide each other (masking). order_value_inr has skewness 10.46 (compare with Part A), so strong skew is present. The extremes push the SD to INR 2720; the z-score reaches recall 1.00, so masking is limited here.

## 5. Item-based collaborative filtering

Ratings 19694, users 2996, restaurants 80; **sparsity = 0.9178**. Hold-out: 20% random (seed 42), train 15755, test 3939.

Neighbour rule: restaurants u rated in training with positive cosine similarity to i (mean-centred columns, unrated = 0), keep the top 10 by similarity (ties -> smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|). No neighbour -> user mean; no training rating -> global training mean. Similarities and means are fitted on the 80% training ratings only.

| predictor | test_RMSE |
|---|---|
| Global mean | 1.1751 |
| Item-based CF | 1.0055 |

**Item-based CF is lower.** With 92% of the matrix empty, each user has few ratings, but item-item similarities pool every co-rating user, so they still capture taste groups; adjusting each user's own mean this way beats one global number.

### Top-5 recommendations (refit on all ratings, already-rated restaurants excluded)

Lists are ordered by predicted rating (rounded to 6 decimals), ties -> smaller restaurant_id. A user with very few ratings has very few neighbours, so many predictions tie and the tie-break decides the list. User 3 (3 ratings) shows this: with a single positive-similarity neighbour the similarity cancels, so each prediction equals that neighbour's rating (4.0), not the mean of 2.667.

**User 1** (7 ratings, mean 2.143)

| rank | restaurant_id | predicted_rating |
|---|---|---|
| 1 | 71 | 2.4691 |
| 2 | 58 | 2.3439 |
| 3 | 56 | 2.2886 |
| 4 | 46 | 2.2824 |
| 5 | 6 | 2.2787 |

**User 2** (6 ratings, mean 3.000)

| rank | restaurant_id | predicted_rating |
|---|---|---|
| 1 | 42 | 4.7815 |
| 2 | 68 | 4.7236 |
| 3 | 10 | 4.6988 |
| 4 | 8 | 4.6801 |
| 5 | 59 | 4.6446 |

**User 3** (3 ratings, mean 2.667)

| rank | restaurant_id | predicted_rating |
|---|---|---|
| 1 | 1 | 4.0000 |
| 2 | 11 | 4.0000 |
| 3 | 12 | 4.0000 |
| 4 | 13 | 4.0000 |
| 5 | 14 | 4.0000 |
