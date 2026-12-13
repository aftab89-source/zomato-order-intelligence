### Fairness by city (test set, threshold 0.120)

| City | Orders | Actual cancel rate | Flag rate | Precision | Recall |
|---|---|---|---|---|---|
| Bengaluru | 486 | 0.064 | 0.138 | 0.194 | 0.419 |
| Delhi | 446 | 0.061 | 0.103 | 0.152 | 0.259 |
| Hyderabad | 438 | 0.078 | 0.130 | 0.281 | 0.471 |
| Mumbai | 556 | 0.052 | 0.194 | 0.185 | 0.690 |
| Pune | 469 | 0.077 | 0.151 | 0.268 | 0.528 |

| Fairness measure | Value | Rule of thumb |
|---|---|---|
| Flag-rate ratio (min / max city) | 0.531 | 0.8 or more is acceptable |
| Recall gap (max - min city) | 0.430 | 0.10 or less is acceptable |
| Precision gap (max - min city) | 0.129 | 0.10 or less is acceptable |

### Human oversight bands (medium starts at 0.120, high at 0.242)

| Band | Action | Orders per 1,000 | Actual cancel rate in band |
|---|---|---|---|
| Low | No action; order proceeds normally | 854 | 0.040 |
| Medium | Automatic check-in message to the customer; rider assignment unchanged | 96 | 0.170 |
| High | Human agent reviews before rider dispatch | 50 | 0.300 |