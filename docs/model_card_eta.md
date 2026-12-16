# Model card — Delivery ETA

## Intended use

The Lasso model in `models/eta_pipeline.joblib` estimates delivery time in
minutes when a customer places an order. Use it to set an expectation for
delivery and communicate more uncertainty on longer routes.

## Training and evaluation data

The model was fitted on 9,568 cleaned synthetic orders and evaluated on
2,392 held-out orders across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
The target was `delivery_time_min`. Model selection used an 80/20 split of
the training data. The selected pipeline was refitted on all training orders.

## Overall test metrics

| Metric | Result |
| --- | ---: |
| Constant baseline RMSE | 14.7496 min |
| Model RMSE | 6.1099 min |
| Mean absolute error | 4.6520 min |
| R² | 0.8284 |
| RMSE reduction versus baseline | 58.58% |

## Test RMSE by segment

| Segment | Orders | RMSE (min) |
| --- | ---: | ---: |
| Bengaluru | 518 | 5.86 |
| Delhi | 450 | 5.96 |
| Hyderabad | 426 | 5.89 |
| Mumbai | 525 | 6.10 |
| Pune | 473 | 6.69 |
| Short, up to 3 km | 950 | 5.07 |
| Medium, over 3 km through 7 km | 1,021 | 5.50 |
| Long, over 7 km | 330 | 6.84 |
| Distance missing | 91 | 14.27 |

## Limitations and ethical considerations

Error rises with distance and is highest when distance is missing. Verify
distance before displaying an ETA and use a wider delivery window on
longer routes. The monitoring reference of 91.68% within 10 minutes
describes the test set as a whole. Treat the ETA as an estimate and validate
performance on real orders before customer use. Monitor errors by city
and distance so differences in reliability stay visible.