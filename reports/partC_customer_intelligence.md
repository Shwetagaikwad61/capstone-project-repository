# Part C — Customer intelligence

## Comparing customer segments

K-means used four standardized features, 10 starts per cluster count, and random seed 42.

| Clusters | Within-cluster sum of squares | Dunn index |
| ---: | ---: | ---: |
| 2 | 3587.04 | 0.1740 |
| 3 | 900.64 | 0.3342 |
| 4 | 811.79 | 0.0108 |
| 5 | 741.75 | 0.0138 |
| 6 | 702.15 | 0.0282 |
| 7 | 667.21 | 0.0282 |

We chose **3 segments**. WCSS fell by 74.9% from 2 to 3 clusters and by 9.9% from 3 to 4. The Dunn index peaked at 0.3342 for 3 clusters.

## Customer segment profiles

| Segment | Name | Customers | Monthly orders | Average order value (INR) | Promo share | Late-night share | Action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | High-value late-night diners | 338 | 5.08 | 647.27 | 15.0% | 40.2% | Show late-night menus from restaurants still open after 10 PM. |
| 2 | Occasional low-spend customers | 842 | 3.06 | 280.62 | 10.1% | 5.4% | Send a free-delivery offer after 30 days without an order. |
| 3 | Frequent promo users | 620 | 9.01 | 421.31 | 45.1% | 9.7% | Offer a reward after the customer's next three orders. |

## Principal component analysis

| Component | Explained variance | Cumulative variance |
| --- | ---: | ---: |
| PC1 | 53.41% | 53.41% |
| PC2 | 40.46% | 93.87% |
| PC3 | 3.37% | 97.24% |
| PC4 | 2.76% | 100.00% |

**3 components** are needed to retain at least 95% of the variance.

| Segment | Centre on PC1 | Centre on PC2 |
| --- | ---: | ---: |
| High-value late-night diners | 1.434 | 2.230 |
| Occasional low-spend customers | -1.511 | 0.040 |
| Frequent promo users | 1.270 | -1.270 |

A two-component summary can hide differences in ordering habits that appear in the remaining components. The components blend several behaviours, so the original profile averages are easier to use when choosing a marketing action.

## Unusual-order detection

We used all 11,960 cleaned orders and filled missing numeric inputs with their medians. Injected anomaly labels were used to score the detectors after fitting.

| Method | Orders flagged | True positives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Z-score | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |

### Isolation Forest contamination sensitivity

| Contamination | Orders flagged | True positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| IQR rule | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |

### Isolation Forest contamination sensitivity

| Contamination | Orders flagged | True positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Isolation Forest contamination sensitivity

| Contamination | Orders flagged | True positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5% | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 1.0% | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 2.0% | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

### Deployment recommendation

I would use the Z-score rule to flag unusually large baskets. It caught every injected anomaly with zero false alarms in this dataset. Part A found strong right skew in order values (skewness 10.5778). If extreme values become common, they can pull the mean upward and inflate the standard deviation, making some unusual orders look less extreme. That masking did not cause missed detections here, where the injected anomalies were rare and stood out clearly.

## Restaurant recommendation

The rating panel has **91.79% sparsity** across 3,000 user slots and 80 restaurants.

We held out 20% of the ratings using seed 42. We subtracted each user's training mean, filled unrated entries with zero for the cosine calculation, and weighted up to 10 positively similar restaurants the user had rated. Similarity ties went to the smaller restaurant ID.

With no positively similar rated restaurant, the prediction uses the user's training mean. A user with no training ratings gets the global training mean.

| Method | Held-out rating RMSE |
| --- | ---: |
| Global training mean | 1.1751 |
| Item-based recommender | 1.0055 |

The item-based recommender had lower held-out RMSE. In a sparse rating panel, many users have rated few restaurants. Similar restaurants provide a useful signal when there is enough overlap, and the fallback gives a prediction when that signal is missing.

### Top five recommendations

For these lists, we refitted on all ratings and excluded every restaurant each user had already rated. Scores are ranked after rounding to six decimal places, with smaller restaurant IDs first on ties.

| User | Rank | Restaurant ID | Predicted rating |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

## Reproduce Part C

After running Part A, run this from the project folder with the virtual environment active:

```powershell
python -m scripts.partC_customer_intelligence
```

The script writes `reports/partC_customer_intelligence.md` with customer segments, PCA results, anomaly detection comparisons, and top-five restaurant recommendations. The item-based recommender achieved a held-out rating RMSE of 1.0055.