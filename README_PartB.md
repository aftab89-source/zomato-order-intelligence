\# Zomato Orders: Part B (Delivery Time and Cancellation Risk)



Part B predicts how long a delivery will take and whether an order will be cancelled, using the cleaned orders from Part A. It also tests a neural network as a challenger to the gradient-boosting model.



\## Folders

\- `src/`: the Part B scripts

\- `models/`: the saved models

\- `reports/figures/`: the Part B charts



\## How to run

Run the scripts in `src/` in order, starting with the cleaning script from Part A. Later scripts load models saved by earlier ones.



\## Leakage

`refund\_issued` is not used in the cancellation model, because it is only known after an order is cancelled. `delivery\_time\_min` is not used there either.



\## Limitations

\- The data is synthetic, so real-world results may be different.

\- Adding customer history, such as past cancellation rate, could improve the cancellation model.



