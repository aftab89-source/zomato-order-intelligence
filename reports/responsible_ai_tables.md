### Fairness by city (test set, threshold 0.100)

| City | Orders | Actual cancel rate | Flag rate | Precision | Recall |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.064 | 0.187 | 0.196 | 0.576 |
| Delhi | 450 | 0.056 | 0.151 | 0.206 | 0.560 |
| Hyderabad | 426 | 0.068 | 0.176 | 0.267 | 0.690 |
| Mumbai | 525 | 0.055 | 0.217 | 0.167 | 0.655 |
| Pune | 473 | 0.087 | 0.167 | 0.291 | 0.561 |

| Fairness measure | Value | Rule of thumb |
|---|---|---|
| Flag-rate ratio (min / max city) | 0.696 | 0.8 or more is acceptable |
| Recall gap (max - min city) | 0.130 | 0.10 or less is acceptable |
| Precision gap (max - min city) | 0.124 | 0.10 or less is acceptable |

### Human oversight bands (medium starts at 0.100, high at 0.235)

| Band | Action | Orders per 1,000 | Actual cancel rate in band |
|---|---|---|---|
| Low | No action; order proceeds normally | 819 | 0.032 |
| Medium | Automatic check-in message to the customer; rider assignment unchanged | 131 | 0.157 |
| High | Human agent reviews before rider dispatch | 50 | 0.383 |