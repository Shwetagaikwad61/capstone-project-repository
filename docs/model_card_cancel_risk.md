# Model card — Cancellation risk

## Intended use

The weighted XGBoost model in `models/cancel_pipeline.joblib` scores orders
at checkout. At the saved threshold of 0.63, a flag can trigger a confirmation
message or staff review. Keep cancellation decisions with staff and customers.

## Training and evaluation data

The model was fitted on 9,568 cleaned synthetic orders, including 626
cancellations. The test set had 2,392 orders, including 157 cancellations.
The threshold was selected from out-of-fold training predictions using
the capstone's costs of INR 120 for a missed cancellation and INR 15 for
a false flag.

## Overall test metrics at 0.63

| Metric | Result |
| --- | ---: |
| Average precision | 0.2421 |
| Precision | 20.22% |
| Recall | 45.86% |
| True positives | 72 |
| False positives | 284 |
| False negatives | 85 |
| Cost per 1,000 orders | INR 6,045.15 |

## Test metrics by city

| City | Actual cancellations | Flag rate | Recall | False-positive rate | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 33 | 14.86% | 30.30% | 13.81% | 12.99% |
| Delhi | 25 | 12.44% | 48.00% | 10.35% | 21.43% |
| Hyderabad | 29 | 13.62% | 48.28% | 11.08% | 24.14% |
| Mumbai | 29 | 17.52% | 62.07% | 14.92% | 19.57% |
| Pune | 41 | 15.43% | 43.90% | 12.73% | 24.66% |

## Limitations and ethical considerations

Most flags were false alarms, and the model missed more than half of
actual cancellations. The city selection ratio was 0.710, below the
0.80 review cutoff. City recall estimates are based on 25 to 41
cancellations per city, so review the gaps with more labelled data.
Use neutral customer messages, keep staff in charge of interventions,
and validate the costs and scores on real orders before operational use.