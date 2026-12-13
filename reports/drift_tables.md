### (a) Reference train.csv vs test.csv

| Feature | Model feature? | Bins | KS stat | KS p-value | PSI | Flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0231 | 0.2573 | 0.0036 | no drift |
| order_value_inr | yes | 10 | 0.0141 | 0.8381 | 0.0024 | no drift |
| distance_km | yes | 10 | 0.0328 | 0.03216 | 0.0043 | no drift |
| prep_time_min | not a model feature | 10 | 0.0238 | 0.2258 | 0.0085 | no drift |
| rider_load | not a model feature | 5 | 0.0144 | 0.8181 | 0.0015 | no drift |
| promo_used | yes | 1 | 0.0028 | 1 | 0.0000 | no drift |
| weather (4 categories) | yes | 4 | - | - | 0.0006 | no drift |

### (b) Reference train.csv vs shifted test

| Feature | Model feature? | Bins | KS stat | KS p-value | PSI | Flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0231 | 0.2573 | 0.0036 | no drift |
| order_value_inr | yes | 10 | 0.0141 | 0.8381 | 0.0024 | no drift |
| distance_km | yes | 10 | 0.6473 | 3.063e-321 | 5.0204 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0238 | 0.2258 | 0.0085 | no drift |
| rider_load | not a model feature | 5 | 0.0144 | 0.8181 | 0.0015 | no drift |
| promo_used | yes | 1 | 0.0028 | 1 | 0.0000 | no drift |
| weather (4 categories) | yes | 4 | - | - | 0.2309 | significant drift |