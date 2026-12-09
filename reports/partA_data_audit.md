# Part A — Data audit

Outlier limits and imputation values were calculated from training data.
All orders flagged as outliers were kept.

| Step | Rows | Missing cells | Flagged outliers |
| --- | ---: | ---: | ---: |
| Raw data | 12400 | 1245 | - |
| 1. Remove exact duplicates | 12000 | 1200 | - |
| 2. Standardize text | 12000 | 1440 | - |
| 3. Convert column types | 12000 | 1440 | - |
| 4. Remove impossible orders | 11960 | 1437 | - |
| Training after outlier flagging | 9568 | 1148 | 124 |
| Test after outlier flagging | 2392 | 289 | 30 |
| Training after imputation | 9568 | 0 | - |
| Test after imputation | 2392 | 0 | - |

## Delivery and cancellations by city and weather

| City | Weather | Mean delivery (min) | Orders | Cancellation rate |
| --- | --- | ---: | ---: | ---: |
| Bengaluru | clear | 51.68 | 1332 | 5.93% |
| Bengaluru | heavy_rain | 65.62 | 140 | 16.43% |
| Bengaluru | rain | 57.99 | 420 | 5.24% |
| Delhi | clear | 51.39 | 1304 | 5.21% |
| Delhi | heavy_rain | 64.71 | 149 | 13.42% |
| Delhi | rain | 57.21 | 409 | 4.65% |
| Hyderabad | clear | 51.42 | 1249 | 5.68% |
| Hyderabad | heavy_rain | 65.84 | 119 | 11.76% |
| Hyderabad | rain | 56.65 | 365 | 6.30% |
| Mumbai | clear | 51.50 | 1502 | 7.32% |
| Mumbai | heavy_rain | 64.61 | 186 | 13.44% |
| Mumbai | rain | 58.15 | 431 | 7.42% |
| Pune | clear | 51.62 | 1372 | 5.10% |
| Pune | heavy_rain | 67.69 | 162 | 16.05% |
| Pune | rain | 57.22 | 428 | 5.61% |

## Orders taking more than 60 minutes

| City | Orders over 60 minutes (%) |
| --- | ---: |
| Bengaluru | 30.29 |
| Delhi | 30.72 |
| Hyderabad | 29.20 |
| Mumbai | 30.11 |
| Pune | 30.02 |

## NumPy cross-check

Maximum NumPy–pandas differences: 3.55e-15 percentage points for city percentages and 1.07e-13 minutes for city-weather means.

## Skewness before and after a log transform

| Column | Original skewness | Log-transformed skewness |
| --- | ---: | ---: |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

## Three strongest numeric correlations with delivery time

| Feature | Pearson correlation |
| --- | ---: |
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

## Data-quality findings

Counts are distinct orders after exact duplicates are removed.

| Dimension | Defect checked | Affected orders | Handling |
| --- | --- | ---: | --- |
| Accuracy | Zero items or negative distance | 40 | Step 4 removed these orders. |
| Completeness | Missing distance, prep time, rider load, or weather | 1382 | Step 2 converted weather `NA` to missing. Training-based imputation filled missing values after the split. |
| Consistency | City spelling or formatting, day-first timestamps, or currency values stored as text | 4408 | Steps 2 and 3 standardized the text and converted the types. |
| Timeliness | Timestamp outside the expected window or in the future | 0 | The date-window check runs after timestamp conversion in Step 3. |

## Hypothesis tests

All tests use the imputed training set and a significance level of 0.05.

### Clear versus rainy weather

Shapiro–Wilk checks whether delivery times in each 500-order sample are consistent with a normal distribution.
H0: Delivery times follow a normal distribution. H1: Delivery times depart from a normal distribution.

| Weather | W statistic | p-value | Decision |
| --- | ---: | ---: | --- |
| clear | 0.9658 | 2.175e-09 | Reject H0 |
| rain | 0.9823 | 9.232e-06 | Reject H0 |

**Mann–Whitney U test.** At least one Shapiro–Wilk test rejected normality.

H0: The delivery-time distributions are the same. H1: The delivery-time distributions differ.

Statistic = 89128.5000, p-value = 3.996e-15.

The delivery-time distributions differ between clear and rainy orders.

### Delivery times across the five cities

We used the Kruskal–Wallis test because the earlier Shapiro–Wilk tests rejected normality.

H0: The five cities have the same delivery-time distribution.
H1: At least one city's delivery-time distribution differs.

H statistic = 2.9936, p-value = 0.5589, significance level = 0.05.

The training data provide insufficient evidence of a city-level difference in delivery times.

### Payment method and cancellation

H0: Payment method and cancellation are independent.
H1: Payment method and cancellation are associated.

Chi-square statistic = 182.2249, degrees of freedom = 3, p-value = 2.917e-39, significance level = 0.05.

Cancellation rates vary by payment method in the training data.
An association can reflect other factors, such as basket value or delivery distance.

**Observed counts**

| Payment method | Completed | Cancelled |
| --- | ---: | ---: |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected counts if payment method and cancellation are independent**

| Payment method | Completed | Cancelled |
| --- | ---: | ---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### 95% confidence interval for mean delivery time

| Training orders | Mean (min) | Sample standard deviation (min) | Lower bound (min) | Upper bound (min) |
| ---: | ---: | ---: | ---: | ---: |
| 9568 | 53.92 | 14.56 | 53.62 | 54.21 |

If we repeatedly sampled orders and used the same method, about 95% of the resulting intervals would contain the true mean delivery time.

**Type I error in the weather test.** Concluding that clear and rainy delivery-time distributions differ when they are actually the same.

**Type II error in the weather test.** Failing to detect a real difference between clear and rainy delivery-time distributions.
