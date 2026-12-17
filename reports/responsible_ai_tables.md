### Fairness by city (test set, threshold 0.120)

| City | Orders | Actual cancel rate | Flag rate | Precision | Recall |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.064 | 0.141 | 0.205 | 0.455 |
| Delhi | 450 | 0.056 | 0.122 | 0.218 | 0.480 |
| Hyderabad | 426 | 0.068 | 0.136 | 0.328 | 0.655 |
| Mumbai | 525 | 0.055 | 0.190 | 0.180 | 0.621 |
| Pune | 473 | 0.087 | 0.127 | 0.350 | 0.512 |

| Fairness measure | Value | Rule of thumb |
|---|---|---|
| Flag-rate ratio (min / max city) | 0.642 | 0.8 or more is acceptable |
| Recall gap (max - min city) | 0.201 | 0.10 or less is acceptable |
| Precision gap (max - min city) | 0.170 | 0.10 or less is acceptable |

### Human oversight bands (medium starts at 0.120, high at 0.237)

| Band | Action | Orders per 1,000 | Actual cancel rate in band |
|---|---|---|---|
| Low | No action; order proceeds normally | 855 | 0.035 |
| Medium | Automatic check-in message to the customer; rider assignment unchanged | 94 | 0.173 |
| High | Human agent reviews before rider dispatch | 50 | 0.383 |