# Decision log

## D1: Never use the test set for choices
- Context: Selection, tuning, early stopping or threshold choice on test data would inflate the reported results.
- Decision: All choices use training data, cross-validation or the 80/20 validation split (seed 42). The test set is evaluated once per stage, at the end.
- Consequence: Reported test figures are honest estimates of performance on new orders.

## D2: Remove leaky columns from the cancellation model
- Context: refund_issued and delivery_time_min are known only after the outcome. With them, test ROC-AUC was 0.9969.
- Decision: Both are excluded, together with the identifiers order_id and customer_id.
- Consequence: Performance is lower (PR-AUC 0.337) but achievable at order time.

## D3: Pick the cancellation model by mean CV PR-AUC
- Context: Only 6.5 percent of orders are cancelled, so accuracy and ROC-AUC are misleading.
-  Decision: Default logistic regression was chosen (CV PR-AUC 0.2616) over class-weighted random forest (0.2550). The gap (0.0066) is smaller than one fold standard deviation (0.0350), and this near-tie is reported openly.
- Consequence: The model is simple and explainable. Because the ranking is close, alternatives can be revisited later.

## D4: Use a cost-based threshold of 0.12
- Context: The default 0.5 threshold caught only 6 percent of cancellations.
- Decision: Thresholds from 0.05 to 0.95 were swept on training out-of-fold probabilities with cost = 120 x FN + 15 x FP. The lowest-cost threshold is 0.12, saved in models/cancel_threshold.json.
- Consequence: Test cost fell from 7,415.4 to 5,824.6 INR per 1,000 orders, and recall rose from 0.0637 to 0.4777.

## D5: Gate model releases in the pipeline
- Context: A worse model should never reach customers automatically.
- Decision: mlops/pipeline_gates.py blocks a release that fails its quality checks. A failing run is recorded in docs/verification_log.md.
- Consequence: Some retrains are blocked and need human review.

## Risk register

| ID | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Model is less accurate for some cities | Medium | Medium | Per-city fairness checks in the Part E report | ML team |
| R2 | Input data drifts (for example distance or rider load) | Medium | High | Drift checks in mlops/drift.py, monitoring in mlops/monitoring.py | ML team |
| R3 | Business costs change, so 0.12 is no longer optimal | Low | High | Re-run the cost sweep when costs change | Operations |
| R4 | Personal data appears in logs | Low | High | No raw identifiers in logs; input and output guardrails | Engineering |
| R5 | A model file is tampered with | Low | High | Load only from the repo; check the SHA-256 hash | Engineering |
| R6 | Too many false flags annoy customers | Medium | Medium | Flags trigger a confirmation only; human review band | Operations |
