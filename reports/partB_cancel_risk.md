# Part B, Stage 2 — Cancellation risk

## Problem framing and class imbalance

At order time, estimate the risk of cancellation so the operations team can follow up on orders at higher risk.

The positive class is a cancelled order (`cancelled = 1`).

| Split | Completed | Cancelled | Cancellation rate |
| --- | ---: | ---: | ---: |
| Training | 8942 | 626 | 6.54% |
| Test | 2235 | 157 | 6.56% |

- Never-cancelled dummy test accuracy: **93.44%**.
- No-skill test average precision: **0.0656**.

Accuracy can look high even when the model misses every cancellation, and ROC-AUC can obscure how many false alarms appear among flagged orders. We use average precision to summarize the precision-recall trade-off for the rare cancellation class.

## Leakage demonstration

Logistic regression using refund status and actual delivery time scored **0.9975 test ROC-AUC**. A refund can reveal what already happened to an order. We exclude both inputs from all cancellation models that follow.

| Column | Decision at order time |
| --- | --- |
| `refund_issued` | Exclude. Refund status is recorded after the order outcome. |
| `delivery_time_min` | Exclude. The actual delivery duration is unknown at checkout. |
| `cancelled` | Exclude from inputs. This is the target. |
| `prep_time_min` | Exclude. Actual prep time is unknown. The restaurant's historical `avg_prep_min` is available. |
| `rider_load` | Exclude. We assume a rider has yet to be assigned at checkout. |
| `order_id`, `customer_id` | Exclude. They identify individual orders and customers. |
| `restaurant_id` | Use for the restaurant join and training frequency. Exclude the raw ID. |
| `order_ts` | Use to derive time features. Exclude the raw timestamp. |

## Logistic regression at a 0.50 threshold

TN and TP are correct predictions. FP is a completed order that was flagged. FN is a cancelled order that was missed.

| Model | TN | FP | FN | TP | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default logistic regression | 2232 | 3 | 150 | 7 | 0.7000 | 0.0446 | 0.0838 |
| Class-weighted logistic regression | 1596 | 639 | 48 | 109 | 0.1457 | 0.6943 | 0.2409 |

The hand-calculated precision, recall, and F1 matched scikit-learn.

### Probabilities and flags for the first five test orders

| Model | Order ID | Cancellation probability | Flag at 0.50 |
| --- | ---: | ---: | ---: |
| Default logistic regression | 100376 | 0.0345 | 0 |
| Default logistic regression | 105045 | 0.0373 | 0 |
| Default logistic regression | 105272 | 0.0209 | 0 |
| Default logistic regression | 104708 | 0.0206 | 0 |
| Default logistic regression | 101619 | 0.1414 | 0 |
| Class-weighted logistic regression | 100376 | 0.2993 | 0 |
| Class-weighted logistic regression | 105045 | 0.3554 | 0 |
| Class-weighted logistic regression | 105272 | 0.2046 | 0 |
| Class-weighted logistic regression | 104708 | 0.2299 | 0 |
| Class-weighted logistic regression | 101619 | 0.6927 | 1 |

## Stratified five-fold comparison

We ranked the models by mean average precision (AP), which summarizes performance across the precision-recall curve. SMOTE ran only inside the training folds through the imbalanced-learn pipeline.

| Model | Precision | Recall | F1 | Mean AP | AP fold SD | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default logistic regression | 0.3267 | 0.0144 | 0.0274 | 0.2055 | 0.0202 | 0.7412 |
| Class-weighted logistic regression | 0.1364 | 0.6486 | 0.2253 | 0.1982 | 0.0188 | 0.7384 |
| Logistic regression with SMOTE | 0.1346 | 0.6374 | 0.2223 | 0.1996 | 0.0165 | 0.7368 |
| Class-weighted random forest | 0.2380 | 0.3530 | 0.2834 | 0.2038 | 0.0168 | 0.7430 |
| Weighted XGBoost | 0.1491 | 0.6102 | 0.2395 | 0.2101 | 0.0291 | 0.7427 |

Selected **Weighted XGBoost** by mean AP (0.2101). The runner-up was Default logistic regression (0.2055), a gap of 0.0046.
The gap was smaller than one fold standard deviation for the winning model, so these results are a near-tie.

## Threshold selection by business cost

Cost per 1,000 orders is `1000 * (120 * FN + 15 * FP) / number of orders`.
We swept 91 thresholds from 0.05 to 0.95 in steps of 0.01 on out-of-fold training predictions. For equal costs, we chose the lower threshold.

The chosen threshold was **0.63**, with an out-of-fold cost of **INR 6120.40 per 1,000 orders**.

The selected model's test average precision was **0.2421**.

| Test threshold | TN | FP | FN | TP | Precision | Recall | Cost (INR per 1,000) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.63 | 1951 | 284 | 85 | 72 | 0.2022 | 0.4586 | 6045.15 |
| 0.50 | 1695 | 540 | 59 | 98 | 0.1536 | 0.6242 | 6346.15 |

## Decision tree and pruning

The pruned tree was limited to depth 4 and at least 30 training orders per leaf before either tree was evaluated on test data.

| Tree | Training AP | Test AP | Train minus test AP |
| --- | ---: | ---: | ---: |
| Unpruned | 1.0000 | 0.0749 | 0.9251 |
| Pruned | 0.1924 | 0.1855 | 0.0069 |

The train-test AP gap went from **0.9251** to **0.0069** with pruning.

Manual root Gini = **0.12229161**. It matched scikit-learn.

### Pruned tree rules

Numeric split thresholds are expressed in the scaled feature units.

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__distance_km <= 0.27
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  0.27
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |--- numeric__order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.10
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.05
|   |   |   |--- numeric__distance_km <= 0.72
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__distance_km >  0.72
|   |   |   |   |--- class: 0
|--- numeric__distance_km >  1.52
|   |--- categorical__weather_heavy_rain <= 0.50
|   |   |--- numeric__order_value_inr <= -0.15
|   |   |   |--- numeric__order_value_inr <= -0.30
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.30
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.15
|   |   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |--- categorical__weather_heavy_rain >  0.50
|   |   |--- numeric__avg_prep_min <= 0.03
|   |   |   |--- class: 0
|   |   |--- numeric__avg_prep_min >  0.03
|   |   |   |--- class: 0
```

## SHAP explanations for XGBoost

Positive contributions raise the cancellation score and negative contributions lower it. The values are in log-odds units.

| Feature | Mean absolute SHAP value |
| --- | ---: |
| `distance_km` | 0.4419 |
| `payment_mode_cod` | 0.4266 |
| `order_value_inr` | 0.4086 |
| `promo_used` | 0.2492 |
| `weather_heavy_rain` | 0.1356 |

| Example | Order ID | Base value | Three largest signed contributions | Raw score |
| --- | ---: | ---: | --- | ---: |
| Highest risk | 107570 | -0.0002 | `distance_km` (+0.7662), `weather_heavy_rain` (+0.7467), `payment_mode_cod` (+0.5498) | 2.6352 |
| Near median | 111674 | -0.0002 | `distance_km` (-0.4254), `payment_mode_cod` (-0.3724), `promo_used` (+0.1515) | -0.7666 |
| Lowest risk | 104266 | -0.0002 | `avg_prep_min` (-1.4579), `promo_used` (-0.8740), `distance_km` (-0.5927) | -4.0945 |

- **Highest risk:** The order's `distance_km` value pushed its cancellation score up more than any other input.
- **Near median:** The order's `distance_km` value pushed its cancellation score down more than any other input.
- **Lowest risk:** The order's `avg_prep_min` value pushed its cancellation score down more than any other input.

## Saved cancellation pipeline

- Pipeline: `models/cancel_pipeline.joblib` (48,547 bytes).
- Decision threshold: `models/cancel_threshold.json` (0.63).
- The reloaded pipeline starts with `build_features` and reproduced the first five test probabilities.
