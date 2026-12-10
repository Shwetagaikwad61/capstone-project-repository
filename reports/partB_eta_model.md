# Part B, Stage 1 — Delivery-time prediction

## Problem framing

Estimate how many minutes an order will take to arrive so customers can plan around the expected delivery time.

This is a regression problem because `delivery_time_min` is a numeric target. We measure error with root mean squared error (RMSE), in minutes. RMSE gives more weight to large prediction errors.

The baseline predicts the training-set mean for every test order. Its test result is a reporting benchmark. Model choices will use training data and validation only.

| Metric | Minutes |
| --- | ---: |
| Training mean used as the baseline prediction | 53.92 |
| Baseline test RMSE | 14.7496 |
| Maximum final test RMSE for a 30% reduction | 10.3247 |

## Feature availability and leakage register

The ETA is shown when the customer places the order. Restaurant frequencies are computed once from the training set using order counts only. The pipeline carries those counts into validation and prediction.

| Raw column | How the ETA model handles it |
| --- | --- |
| `order_id` | Excluded. It identifies an order. |
| `customer_id` | Excluded. It identifies a customer. |
| `restaurant_id` | Used for the restaurant join and training frequency. The raw ID is excluded. |
| `order_ts` | Used to derive hour, peak-hour flag, sine, and cosine. The raw timestamp is excluded. |
| `prep_time_min` | Excluded. The order's actual prep time is unknown at checkout. The restaurant's historical `avg_prep_min` is available. |
| `rider_load` | Excluded. We assume a rider has yet to be assigned at checkout. |
| `delivery_time_min` | Excluded from the inputs. This is the value the model predicts. |
| `cancelled` | Excluded. Cancellation is an outcome recorded after checkout. |
| `refund_issued` | Excluded. Refunds are recorded after the order outcome. |

The training design matrix has rank **30** across **30** columns, including the intercept.

## K-nearest neighbours cross-validation

| Neighbours (k) | Mean CV RMSE (min) |
| ---: | ---: |
| 3 | 8.4376 |
| 5 | 7.9595 |
| 7 | 7.7978 |
| 9 | 7.7295 |
| 11 | 7.6840 |
| 13 | 7.6794 |
| 15 | 7.6770 |
| 17 | 7.6798 |
| 19 | 7.6955 |
| 21 | 7.7002 |
| 23 | 7.7166 |
| 25 | 7.7312 |
| 27 | 7.7436 |
| 29 | 7.7675 |
| 31 | 7.7783 |

The lowest mean cross-validation RMSE was **7.6770 minutes** at **k = 15**.

## Three largest linear coefficients

Coefficients are ranked by absolute size in the fitted feature matrix.

| Feature | Fitted coefficient (min) | Interpretation |
| --- | ---: | --- |
| `weather_heavy_rain` | +14.0068 | +14.01 minutes versus `clear`. |
| `distance_km` | +11.0980 | +4.09 minutes per one-unit increase. |
| `weather_rain` | +5.9079 | +5.91 minutes versus `clear`. |

## Regularization grid search

We tuned `alpha` using five-fold cross-validation on the training set. ElasticNet used a fixed `l1_ratio` of 0.5.

| Model | Alpha | Mean CV RMSE (min) | Selected |
| --- | ---: | ---: | --- |
| Ridge | 0.0001 | 5.9965 |  |
| Ridge | 0.000562341 | 5.9965 |  |
| Ridge | 0.00316228 | 5.9965 |  |
| Ridge | 0.0177828 | 5.9965 |  |
| Ridge | 0.1 | 5.9965 |  |
| Ridge | 0.562341 | 5.9965 |  |
| Ridge | 3.16228 | 5.9964 | Yes |
| Ridge | 17.7828 | 5.9988 |  |
| Ridge | 100 | 6.0510 |  |
| Lasso | 0.0001 | 5.9964 |  |
| Lasso | 0.000562341 | 5.9961 |  |
| Lasso | 0.00316228 | 5.9943 |  |
| Lasso | 0.0177828 | 5.9915 | Yes |
| Lasso | 0.1 | 6.0333 |  |
| Lasso | 0.562341 | 6.6019 |  |
| Lasso | 3.16228 | 8.6740 |  |
| Lasso | 17.7828 | 14.5551 |  |
| Lasso | 100 | 14.5551 |  |
| ElasticNet | 0.0001 | 5.9964 |  |
| ElasticNet | 0.000562341 | 5.9962 | Yes |
| ElasticNet | 0.00316228 | 5.9968 |  |
| ElasticNet | 0.0177828 | 6.0287 |  |
| ElasticNet | 0.1 | 6.2890 |  |
| ElasticNet | 0.562341 | 7.1494 |  |
| ElasticNet | 3.16228 | 10.7367 |  |
| ElasticNet | 17.7828 | 14.3592 |  |
| ElasticNet | 100 | 14.5551 |  |

Lasso set **11** coefficients to exactly zero.

Zeroed features: `numeric__items`, `numeric__hour_sin`, `numeric__hour_cos`, `categorical__city_Delhi`, `categorical__city_Mumbai`, `categorical__city_Pune`, `categorical__payment_mode_cod`, `categorical__payment_mode_wallet`, `categorical__cuisine_North Indian`, `categorical__cuisine_Pizza`, `categorical__distance_band_medium`.

Lasso's L1 penalty can bring coefficients exactly to zero. Ridge's L2 penalty generally shrinks coefficients toward zero without setting them to zero. A zeroed category coefficient contributes the same amount as its reference category, holding other inputs fixed.

## Random forest and shared ETA validation split

The training set was split into 7654 fitting orders and 1914 validation orders using seed 42.

| Out-of-bag R² | Validation R² | Validation RMSE (min) |
| ---: | ---: | ---: |
| 0.8142 | 0.8097 | 6.2409 |

| Method | Rank | Feature | Importance |
| --- | ---: | --- | ---: |
| Impurity decrease | 1 | `numeric__distance_km` | 0.7071 |
| Impurity decrease | 2 | `numeric__avg_prep_min` | 0.1327 |
| Impurity decrease | 3 | `numeric__distance_in_rain` | 0.0600 |
| Impurity decrease | 4 | `numeric__peak_hour` | 0.0264 |
| Impurity decrease | 5 | `categorical__weather_clear` | 0.0173 |
| Permutation (increase in validation RMSE) | 1 | `numeric__distance_km` | 9.6644 |
| Permutation (increase in validation RMSE) | 2 | `numeric__avg_prep_min` | 2.7920 |
| Permutation (increase in validation RMSE) | 3 | `numeric__distance_in_rain` | 1.3476 |
| Permutation (increase in validation RMSE) | 4 | `numeric__peak_hour` | 0.7520 |
| Permutation (increase in validation RMSE) | 5 | `categorical__weather_clear` | 0.3616 |

The rankings can differ because impurity importance rewards useful training splits, while permutation importance measures how much validation error changes when a feature is shuffled.

## XGBoost early stopping

The preprocessor was fitted on the 80% fitting set and applied to the same 20% validation set used for the random forest.

| Best iteration (zero-based) | Trees used for prediction | Validation RMSE (min) |
| ---: | ---: | ---: |
| 205 | 206 | 6.0468 |

## XGBoost randomized search

We sampled 20 configurations with seed 42 and scored each on the same five training folds. Each configuration used a fixed number of boosting rounds.

Best mean CV RMSE: **6.0587 minutes**.

| Parameter | Selected value |
| --- | ---: |
| `colsample_bytree` | 0.8 |
| `learning_rate` | 0.05 |
| `max_depth` | 2 |
| `min_child_weight` | 10 |
| `n_estimators` | 400 |
| `subsample` | 0.8 |

## Final configuration selection

Each tuned family advanced its lowest-CV-RMSE configuration. We compared those candidates with linear regression and random forest on the shared 80/20 validation split.

| Candidate | Mean CV RMSE (min) | Validation RMSE (min) |
| --- | ---: | ---: |
| Linear regression | 5.9965 | 6.0240 |
| Random forest | 6.2748 | 6.2409 |
| KNN | 7.6770 | 7.6213 |
| Ridge | 5.9964 | 6.0225 |
| Lasso | 5.9915 | 6.0112 |
| ElasticNet | 5.9962 | 6.0225 |
| XGBoost | 6.0587 | 6.0596 |

Selected model: **Lasso**.

## Final test results

These metrics come from the `FINAL` row of `experiments/experiment_log.csv`.

| Model | Test RMSE (min) | Test MAE (min) | Test R² |
| --- | ---: | ---: | ---: |
| Lasso | 6.1099 | 4.6520 | 0.8284 |

Test RMSE fell by **58.58%** versus the baseline. 30% reduction target met: **Yes**.

## Saved ETA pipeline

- File: `models/eta_pipeline.joblib`
- Size: 3,616 bytes
- SHA-256: `831244eee591a516b18fe0d14839de2bed313c3ab47e5ccf367a5a30dd6c077f`
- The reloaded pipeline reproduced five predictions.
- Only load joblib files from trusted sources. Loading them can execute code.

## Residual and segment analysis

Residuals are actual minus predicted delivery minutes.
The overall residual mean was **0.01 minutes** and its sample standard deviation was **6.11 minutes**.
An estimate was off by **4.65 minutes on average**.

### By city

| City | Orders | RMSE (min) | Residual standard deviation (min) |
| --- | ---: | ---: | ---: |
| Bengaluru | 518 | 5.86 | 5.87 |
| Delhi | 450 | 5.96 | 5.97 |
| Hyderabad | 426 | 5.89 | 5.89 |
| Mumbai | 525 | 6.10 | 6.11 |
| Pune | 473 | 6.69 | 6.68 |

### By delivery distance

Short is up to 3 km, medium is over 3 through 7 km, and long is over 7 km. Orders with missing distances have their own row.

| Distance band | Orders | RMSE (min) | Residual standard deviation (min) |
| --- | ---: | ---: | ---: |
| short | 950 | 5.07 | 5.07 |
| medium | 1021 | 5.50 | 5.49 |
| long | 330 | 6.84 | 6.84 |
| distance missing | 91 | 14.27 | 14.28 |

Residual spread was 5.07, 5.49, and 6.84 minutes across the short, medium, and long bands. Error spread grew across the three distance bands. Customers on longer routes could benefit from a wider delivery window.

The least reliable distance segment was **distance missing**, with an RMSE of **14.27 minutes**. These results describe synthetic orders, so performance on live orders would need to be measured separately.

### Why missing distance increases error

Distance helps the model tell short trips from long ones. When an order is missing its distance, the pipeline fills it with the median distance from the training set. Two otherwise similar orders, one 2 km away and one 10 km away, could then receive the same estimate. This helps explain why the missing-distance group had a higher RMSE.
