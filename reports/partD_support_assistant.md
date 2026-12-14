# Part D — Support assistant

## Ticket triage

Both prompts were evaluated on the same 100 tickets sampled with seed 42. We verified that none of the six worked examples had the same text as an evaluation ticket.

The model used greedy decoding. Invalid responses count as incorrect and reduce recall for the true category.

### Zero-shot

Accuracy: **82.00%**. Invalid-output rate: **0.00%**.

| Category | Precision | Recall |
| --- | ---: | ---: |
| delivery_delay | 0.8571 | 1.0000 |
| refund | 1.0000 | 0.7692 |
| wrong_item | 0.6957 | 0.8889 |
| payment_failure | 0.7419 | 1.0000 |
| food_quality | 1.0000 | 0.6667 |
| account | 1.0000 | 0.3846 |

Rows are actual labels and columns are predicted labels. Invalid predictions are counted separately below the 6×6 matrix.

| Actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delivery_delay | 18 | 0 | 0 | 0 | 0 | 0 |
| refund | 0 | 10 | 0 | 3 | 0 | 0 |
| wrong_item | 2 | 0 | 16 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 5 | 0 | 10 | 0 |
| account | 1 | 0 | 2 | 5 | 0 | 5 |

Invalid outputs by actual category — delivery_delay: 0, refund: 0, wrong_item: 0, payment_failure: 0, food_quality: 0, account: 0.

### Few-shot

Accuracy: **63.00%**. Invalid-output rate: **0.00%**.

| Category | Precision | Recall |
| --- | ---: | ---: |
| delivery_delay | 1.0000 | 0.2778 |
| refund | 1.0000 | 0.8462 |
| wrong_item | 0.9167 | 0.6111 |
| payment_failure | 0.8462 | 0.4783 |
| food_quality | 0.8571 | 0.8000 |
| account | 0.2889 | 1.0000 |

Rows are actual labels and columns are predicted labels. Invalid predictions are counted separately below the 6×6 matrix.

| Actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| delivery_delay | 5 | 0 | 0 | 2 | 0 | 11 |
| refund | 0 | 11 | 0 | 0 | 0 | 2 |
| wrong_item | 0 | 0 | 11 | 0 | 2 | 5 |
| payment_failure | 0 | 0 | 0 | 11 | 0 | 12 |
| food_quality | 0 | 0 | 1 | 0 | 12 | 2 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

Invalid outputs by actual category — delivery_delay: 0, refund: 0, wrong_item: 0, payment_failure: 0, food_quality: 0, account: 0.

### Effect of the worked examples

Adding one example per category changed accuracy by -19.0 percentage points and the invalid-output rate by +0.0 percentage points on the same tickets.
