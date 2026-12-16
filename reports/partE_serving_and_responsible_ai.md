# Part E — Serving, MLOps, monitoring and responsible AI

## Data drift

The training set is the reference. Numeric PSI starts with ten reference quantile bins, merges duplicate edges and reports the actual bin count. Numeric comparisons drop missing values. Weather PSI treats missing weather as a category. Empty proportions receive 1e-4 before the proportions are normalized again.

The simulated shift adds 4 km to known distances and relabels 414 weather values, yielding 598/2392 heavy-rain orders.

### Original test set

| Feature | Model input | Bins | KS statistic | KS p-value | PSI | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| items | Yes | 6 | 0.0080 | 0.9996 | 0.0007 | No drift |
| order_value_inr | Yes | 10 | 0.0133 | 0.8861 | 0.0017 | No drift |
| distance_km | Yes | 10 | 0.0142 | 0.8471 | 0.0031 | No drift |
| prep_time_min | No | 10 | 0.0144 | 0.8324 | 0.0030 | No drift |
| rider_load | No | 5 | 0.0048 | 1 | 0.0009 | No drift |
| promo_used | Yes | 1 | 0.0080 | 0.9996 | 0.0000 | No drift |
| weather | Yes | 4 | — | — | 0.0007 | No drift |

### Shifted test set

| Feature | Model input | Bins | KS statistic | KS p-value | PSI | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| items | Yes | 6 | 0.0080 | 0.9996 | 0.0007 | No drift |
| order_value_inr | Yes | 10 | 0.0133 | 0.8861 | 0.0017 | No drift |
| distance_km | Yes | 10 | 0.6178 | 3.409e-321 | 4.8939 | Significant drift |
| prep_time_min | No | 10 | 0.0144 | 0.8324 | 0.0030 | No drift |
| rider_load | No | 5 | 0.0048 | 1 | 0.0009 | No drift |
| promo_used | Yes | 1 | 0.0080 | 0.9996 | 0.0000 | No drift |
| weather | Yes | 4 | — | — | 0.2326 | Significant drift |

Investigate PSI above 0.20 by checking changes in the data source and measuring model performance once outcomes are available. Retrain if the shift persists and model performance falls below the release gates.

## Fairness across cities

We applied the saved cancellation threshold of **0.63** to the held-out test orders.

| City | Orders | Actual cancellations | Selection rate | True-positive rate | False-positive rate | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 14.86% | 30.30% | 13.81% | 12.99% |
| Delhi | 450 | 25 | 12.44% | 48.00% | 10.35% | 21.43% |
| Hyderabad | 426 | 29 | 13.62% | 48.28% | 11.08% | 24.14% |
| Mumbai | 525 | 29 | 17.52% | 62.07% | 14.92% | 19.57% |
| Pune | 473 | 41 | 15.43% | 43.90% | 12.73% | 24.66% |

- Demographic parity difference: 5.08 percentage points.
- Equal-opportunity difference: 31.77 percentage points.
- Selection ratio: 0.710 (Flagged for review).

Bengaluru had the lowest share of actual cancellations caught. The smallest city group had only 25 actual cancellations, so a few orders can move its recall noticeably. These results are based on synthetic data.

One mitigation is to test a lower cutoff for Bengaluru on fresh validation data. It could catch more cancellations there, while increasing false alarms and the cost of confirmation messages.

## Privacy and prediction logging

The project data is synthetic. The classifications below describe how these
fields should be treated in a real service. Direct identifiers include IDs
that link to a specific account, order, ticket, or restaurant record.
Quasi-identifiers can help identify a person or order when combined with
other information.

| Generated file | Columns or keys | Classification | Reason |
| --- | --- | --- | --- |
| `orders.csv` | `order_id`, `customer_id`, `restaurant_id` | Direct identifier | Link to a specific order, customer, or restaurant record. |
| `orders.csv` | `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `payment_mode`, `promo_used` | Quasi-identifier | The combination can help match an order to a known transaction. |
| `orders.csv` | `prep_time_min`, `rider_load`, `weather`, `delivery_time_min`, `cancelled`, `refund_issued` | Non-identifying | These are operational measurements, conditions, or outcomes. |
| `restaurants.csv` | `restaurant_id` | Direct identifier | Links to a specific restaurant record. |
| `restaurants.csv` | `cuisine`, `rating`, `avg_prep_min`, `price_tier` | Quasi-identifier | Together, these attributes can help match a restaurant to a public listing. |
| `customers.csv` | `customer_id` | Direct identifier | Links to a specific customer record. |
| `customers.csv` | `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | Quasi-identifier | The combination can help link a customer to a known ordering pattern. |
| `interactions.csv` | `user_id`, `restaurant_id` | Direct identifier | Link to a rating-panel user and a restaurant record. |
| `interactions.csv` | `rating` | Non-identifying | A single rating does not identify the reviewer. |
| `tickets.csv` | `ticket_id` | Direct identifier | Links to a specific support ticket. |
| `tickets.csv` | `text` | Potential direct identifier | This synthetic field contains example complaints. Real ticket text can contain names, phone numbers, or email addresses. |
| `tickets.csv` | `category` | Non-identifying | A support topic is shared across many tickets. |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Links the anomaly label to a specific order. |
| `help_center.json` | `doc_id`, `text` | Non-identifying | These contain policy IDs and published policy text. |
| `golden_set.json` | `question`, `expected_doc_id` | Non-identifying | These contain synthetic evaluation questions and their expected policy IDs. |

Pseudonymisation replaces an identifier with a substitute while preserving
a way to link the record back to its subject.

Anonymisation removes or changes identifying information so a person can
no longer reasonably be identified from the data.

**Logging decision.** Omit identifiers entirely, including stable hashes.
The monitoring counters, flag rate, and latency percentiles can be calculated
without linking requests to a person or order. Prediction logs contain only
the event timestamp, model version, endpoint, prediction, confidence,
latency, and HTTP status. Raw request bodies, support messages, contact
details, and credentials are excluded.

## Human oversight policy

The first cutoff is the saved Part B threshold of **0.63**. The second cutoff is **0.77**, chosen from the same out-of-fold cost sweep under an assumed human-review capacity of 5% of orders.

| Cancellation score | Action | Test orders | Orders per 1,000 | Cost source | Cost per 1,000 (INR) |
| --- | --- | ---: | ---: | --- | ---: |
| Below 0.63 | No action | 2036 | 851.17 | Missed cancellations | 4264.21 |
| 0.63 to below 0.77 | Send a confirmation message | 224 | 93.65 | False flags | 1191.47 |
| 0.77 or higher | Route to a human support agent | 132 | 55.18 | False flags | 589.46 |

The estimated total cost is **INR 6,045.15 per 1,000 orders** under the Part B assumptions. Both follow-up bands use the INR 15 false-flag cost. Staffing costs would need a separate estimate.

The 5% review capacity was a planning assumption used to choose the cutoff on out-of-fold training predictions. On the held-out test set, 132 of 2,392 orders (5.52%) would go to an agent. Staff should review expected demand before using this policy.
The agent checks the order details and decides whether to contact the customer. The score alone triggers no cancellation.
