# Model card: cancellation-risk classifier

## Intended use
Estimates the probability that an order will be cancelled, so operations staff can proactively confirm risky orders. It must not be used to refuse service, charge extra or penalise customers.

## Training data
- Source: data/train.csv and data/test.csv from Part A.
- Target: cancelled (1 = cancelled). Training: 627 cancelled of 9,580 (6.54 percent). Test: 157 of 2,395 (6.56 percent).
- Leaky columns removed: refund_issued and delivery_time_min (with them, test ROC-AUC was 0.9969, which shows leakage). Identifiers order_id and customer_id are excluded.
- Features: the same build_features pipeline as the ETA model.

## Model choice
- Five approaches compared with stratified 5-fold CV (seed 42).
- Chosen: logistic regression, default (mean CV PR-AUC 0.2840, fold std 0.0238).
- Runner-up: logistic regression with class weights (0.2780). The gap of 0.0060 is a near-tie (less than one fold std), but the stated criterion picks the best mean.

## Metrics (test set)
- Dummy "never cancelled" accuracy: 0.9344
- No-skill PR-AUC: 0.0656
- Model PR-AUC: 0.2309
- Threshold: 0.12 (chosen on training out-of-fold probabilities only)
- At 0.12: recall 0.4777, precision 0.2149, cost 5,824.6 INR per 1,000 orders (TN 1964, FP 274, FN 82, TP 75)
- At 0.5 for comparison: recall 0.0637, precision 0.5556, cost 7,415.4 INR per 1,000 orders

## Limitations
- Cancellations are rare, so per-city figures rest on few positive cases and can be noisy.
- The model catches about half of cancellations, and about 4 in 5 flagged orders are not cancelled.
- The 0.12 threshold assumes a missed cancellation costs 120 INR and a wasted intervention costs 15 INR. If these costs change, the threshold must be re-derived.
- The data is synthetic.

## Ethical considerations
- Some cities or payment modes (for example cash on delivery) may be flagged more often, which could lead to unequal treatment. Fairness results are in the Part E report.
- A flag triggers only a confirmation or a human check, never an automatic cancellation.
- Logs must not store raw personal data.
