## zero_shot
accuracy=0.780 invalid_rate=0.00
delivery_delay: precision=0.78 recall=1.00
refund: precision=1.00 recall=0.38
wrong_item: precision=0.58 recall=1.00
payment_failure: precision=0.85 recall=1.00
food_quality: precision=1.00 recall=0.13
account: precision=1.00 recall=0.92
| true            |   delivery_delay |   refund |   wrong_item |   payment_failure |   food_quality |   account |
|:----------------|-----------------:|---------:|-------------:|------------------:|---------------:|----------:|
| delivery_delay  |               18 |        0 |            0 |                 0 |              0 |         0 |
| refund          |                5 |        5 |            0 |                 3 |              0 |         0 |
| wrong_item      |                0 |        0 |           18 |                 0 |              0 |         0 |
| payment_failure |                0 |        0 |            0 |                23 |              0 |         0 |
| food_quality    |                0 |        0 |           13 |                 0 |              2 |         0 |
| account         |                0 |        0 |            0 |                 1 |              0 |        12 |

## few_shot
accuracy=0.940 invalid_rate=0.00
delivery_delay: precision=1.00 recall=1.00
refund: precision=1.00 recall=0.77
wrong_item: precision=1.00 recall=1.00
payment_failure: precision=0.79 recall=1.00
food_quality: precision=1.00 recall=1.00
account: precision=1.00 recall=0.77
| true            |   delivery_delay |   refund |   wrong_item |   payment_failure |   food_quality |   account |
|:----------------|-----------------:|---------:|-------------:|------------------:|---------------:|----------:|
| delivery_delay  |               18 |        0 |            0 |                 0 |              0 |         0 |
| refund          |                0 |       10 |            0 |                 3 |              0 |         0 |
| wrong_item      |                0 |        0 |           18 |                 0 |              0 |         0 |
| payment_failure |                0 |        0 |            0 |                23 |              0 |         0 |
| food_quality    |                0 |        0 |            0 |                 0 |             15 |         0 |
| account         |                0 |        0 |            0 |                 3 |              0 |        10 |
