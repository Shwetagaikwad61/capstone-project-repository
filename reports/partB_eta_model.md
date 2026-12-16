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

The ETA is shown when the customer places the order. During tuning and validation, restaurant frequencies use order counts from the 80% fitting subset. After model selection, the saved pipeline uses counts recalculated from all training orders.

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
| 3 | 8.5210 |
| 5 | 8.1153 |
| 7 | 7.9307 |
| 9 | 7.8567 |
| 11 | 7.8244 |
| 13 | 7.8098 |
| 15 | 7.8103 |
| 17 | 7.8101 |
| 19 | 7.8223 |
| 21 | 7.8323 |
| 23 | 7.8560 |
| 25 | 7.8725 |
| 27 | 7.8859 |
| 29 | 7.8948 |
| 31 | 7.9230 |

The lowest mean cross-validation RMSE was **7.8098 minutes** at **k = 13**.

## Three largest linear coefficients

Coefficients are ranked by absolute size in the fitted feature matrix.

| Feature | Fitted coefficient (min) | Interpretation |
| --- | ---: | --- |
| `weather_heavy_rain` | +14.2467 | +14.25 minutes versus `clear`. |
| `distance_km` | +11.1572 | +4.07 minutes per one-unit increase. |
| `weather_rain` | +6.0898 | +6.09 minutes versus `clear`. |

## Regularization grid search

We tuned `alpha` using five-fold cross-validation within the 80% fitting subset. ElasticNet used a fixed `l1_ratio` of 0.5.

| Model | Alpha | Mean CV RMSE (min) | Selected |
| --- | ---: | ---: | --- |
| Ridge | 0.0001 | 5.9955 |  |
| Ridge | 0.000562341 | 5.9955 |  |
| Ridge | 0.00316228 | 5.9955 |  |
| Ridge | 0.0177828 | 5.9955 |  |
| Ridge | 0.1 | 5.9955 |  |
| Ridge | 0.562341 | 5.9955 | Yes |
| Ridge | 3.16228 | 5.9956 |  |
| Ridge | 17.7828 | 5.9998 |  |
| Ridge | 100 | 6.0734 |  |
| Lasso | 0.0001 | 5.9955 |  |
| Lasso | 0.000562341 | 5.9952 |  |
| Lasso | 0.00316228 | 5.9941 |  |
| Lasso | 0.0177828 | 5.9935 | Yes |
| Lasso | 0.1 | 6.0295 |  |
| Lasso | 0.562341 | 6.6176 |  |
| Lasso | 3.16228 | 8.6888 |  |
| Lasso | 17.7828 | 14.6192 |  |
| Lasso | 100 | 14.6192 |  |
| ElasticNet | 0.0001 | 5.9955 |  |
| ElasticNet | 0.000562341 | 5.9953 | Yes |
| ElasticNet | 0.00316228 | 5.9961 |  |
| ElasticNet | 0.0177828 | 6.0300 |  |
| ElasticNet | 0.1 | 6.2948 |  |
| ElasticNet | 0.562341 | 7.1701 |  |
| ElasticNet | 3.16228 | 10.7901 |  |
| ElasticNet | 17.7828 | 14.4161 |  |
| ElasticNet | 100 | 14.6192 |  |

Lasso set **10** coefficients to exactly zero.

Zeroed features: `numeric__items`, `numeric__hour_sin`, `numeric__hour_cos`, `numeric__rating`, `categorical__city_Mumbai`, `categorical__city_Pune`, `categorical__payment_mode_cod`, `categorical__cuisine_North Indian`, `categorical__cuisine_Pizza`, `categorical__distance_band_medium`.

Lasso's L1 penalty can bring coefficients exactly to zero. Ridge's L2 penalty generally shrinks coefficients toward zero without setting them to zero. A zeroed category coefficient contributes the same amount as its reference category, holding other inputs fixed.

## Random forest and shared ETA validation split

The training set was split into 7654 fitting orders and 1914 validation orders using seed 42.

| Out-of-bag R² | Validation R² | Validation RMSE (min) |
| ---: | ---: | ---: |
| 0.8139 | 0.8101 | 6.2354 |

| Method | Rank | Feature | Importance |
| --- | ---: | --- | ---: |
| Impurity decrease | 1 | `numeric__distance_km` | 0.7062 |
| Impurity decrease | 2 | `numeric__avg_prep_min` | 0.1328 |
| Impurity decrease | 3 | `numeric__distance_in_rain` | 0.0600 |
| Impurity decrease | 4 | `numeric__peak_hour` | 0.0264 |
| Impurity decrease | 5 | `categorical__weather_clear` | 0.0174 |
| Permutation (increase in validation RMSE) | 1 | `numeric__distance_km` | 9.6447 |
| Permutation (increase in validation RMSE) | 2 | `numeric__avg_prep_min` | 2.7926 |
| Permutation (increase in validation RMSE) | 3 | `numeric__distance_in_rain` | 1.3366 |
| Permutation (increase in validation RMSE) | 4 | `numeric__peak_hour` | 0.7563 |
| Permutation (increase in validation RMSE) | 5 | `categorical__weather_clear` | 0.3727 |

The rankings can differ because impurity importance rewards useful training splits, while permutation importance measures how much validation error changes when a feature is shuffled.

## XGBoost early stopping

The preprocessor was fitted on the 80% fitting set and applied to the same 20% validation set used for the random forest.

| Best iteration (zero-based) | Trees used for prediction | Validation RMSE (min) |
| ---: | ---: | ---: |
| 206 | 207 | 6.0395 |

## XGBoost randomized search

We sampled 20 configurations with seed 42 and scored each on the same five training folds. Each configuration used a fixed number of boosting rounds.

Best mean CV RMSE: **6.0758 minutes**.

| Parameter | Selected value |
| --- | ---: |
| `colsample_bytree` | 0.8 |
| `learning_rate` | 0.05 |
| `max_depth` | 2 |
| `min_child_weight` | 10 |
| `n_estimators` | 400 |
| `subsample` | 0.8 |

## Final configuration selection

Five-fold cross-validation ran within the 80% fitting subset. Each tuned family advanced its lowest-CV-RMSE configuration. We compared the finalists with linear regression and random forest on the held-out 20%. We refitted the winner on all training orders.

| Candidate | Mean CV RMSE (min) | Validation RMSE (min) |
| --- | ---: | ---: |
| Linear regression | 5.9955 | 6.0243 |
| Random forest | 6.3451 | 6.2354 |
| KNN | 7.8098 | 7.6189 |
| Ridge | 5.9955 | 6.0240 |
| Lasso | 5.9935 | 6.0114 |
| ElasticNet | 5.9953 | 6.0229 |
| XGBoost | 6.0758 | 6.0579 |

Selected model: **Lasso**.

## Final test results

These metrics come from the `FINAL` row of `experiments/experiment_log.csv`.

| Model | Test RMSE (min) | Test MAE (min) | Test R² |
| --- | ---: | ---: | ---: |
| Lasso | 6.1099 | 4.6520 | 0.8284 |

Test RMSE fell by **58.58%** versus the baseline. 30% reduction target met: **Yes**.

## Saved ETA pipeline

- File: `models/eta_pipeline.joblib`
- Size: 3,408 bytes
- SHA-256: `072affe8d3e412234304bd6e3184cca0ffcfcce7eb4c94ddddac221158e2a9e3`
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
