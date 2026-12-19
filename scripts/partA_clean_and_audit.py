import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from scipy import stats

from src.cleaning import clean_orders, flag_outliers, impute_train_test


def main():
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    audit = []
    cleaned = clean_orders(raw, audit=audit)

    for step, rows, missing in audit:
        print(f"{step}: {rows} rows, {missing} missing cells")

    assert not cleaned.duplicated().any(), "Duplicate rows remain"
    assert set(cleaned["city"]) == {
        "Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"
    }, "Unexpected city names"
    assert cleaned["items"].ge(1).all(), "Every order must have at least one item"
    assert cleaned["distance_km"].dropna().gt(0).all(), "Known distances must be positive"
    assert cleaned["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    ).all(), "An order timestamp is missing or outside the expected dates"
    assert pd.api.types.is_numeric_dtype(
        cleaned["order_value_inr"]
    ), "Order values must be numeric"

    print(f"All cleaning checks passed. Cleaned rows: {len(cleaned)}")

    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=42,
        stratify=cleaned["cancelled"],
    )

    print(f"Training rows: {len(train)}, cancellation rate: {train['cancelled'].mean():.2%}")
    print(f"Test rows: {len(test)}, cancellation rate: {test['cancelled'].mean():.2%}")

    train, test = flag_outliers(train, test)
    train.to_csv(
        "data/train.csv", index=False, lineterminator="\n"
    )
    test.to_csv(
        "data/test.csv", index=False, lineterminator="\n"
    )

    print(f"Training outliers: {train['is_value_outlier'].sum()}")
    print(f"Test outliers: {test['is_value_outlier'].sum()}")
    
    train_imputed, test_imputed = impute_train_test(train, test)

    train_missing = train_imputed.isna().sum().sum()
    test_missing = test_imputed.isna().sum().sum()
    assert train_missing == 0 and test_missing == 0, "Missing values remain"

    train_imputed.to_csv(
        "data/train_imputed.csv", index=False, lineterminator="\n"
    )
    test_imputed.to_csv(
        "data/test_imputed.csv", index=False, lineterminator="\n"
    )
    print(f"Missing cells after imputation: train={train_missing}, test={test_missing}")

    audit_rows = [(step, rows, missing, "-") for step, rows, missing in audit]

    for name, frame in (("Training", train), ("Test", test)):
        audit_rows.append(
            (
                f"{name} after outlier flagging",
                len(frame),
                int(frame.isna().sum().sum()),
                int(frame["is_value_outlier"].sum()),
            )
        )

    audit_rows.extend([
        ("Training after imputation", len(train_imputed), train_missing, "-"),
        ("Test after imputation", len(test_imputed), test_missing, "-"),
    ])

    report_lines = [
        "# Part A — Data audit",
        "",
        "Outlier limits and imputation values were calculated from training data.",
        "All orders flagged as outliers were kept.",
        "",
        "| Step | Rows | Missing cells | Flagged outliers |",
        "| --- | ---: | ---: | ---: |",
    ]
    for step, rows, missing, flagged in audit_rows:
        report_lines.append(f"| {step} | {rows} | {missing} | {flagged} |")
    
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns="city")

    merged = train_imputed.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )
    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )

    assert merged["_merge_restaurant"].eq("both").all(), "Unmatched restaurant IDs"
    assert merged["_merge_customer"].eq("both").all(), "Unmatched customer IDs"
    assert len(merged) == len(train_imputed), "The joins changed the row count"

    print(f"Joined training rows: {len(merged)}. All IDs matched.")

    city_weather = (
        merged.groupby(["city", "weather"])
        .agg(
            mean_delivery_min=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    over_60_by_city = (
        merged.assign(over_60=merged["delivery_time_min"].gt(60))
        .groupby("city")["over_60"]
        .mean()
        .mul(100)
    )

    report_lines.extend([
        "",
        "## Delivery and cancellations by city and weather",
        "",
        "| City | Weather | Mean delivery (min) | Orders | Cancellation rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for city, weather, mean_minutes, count, rate in city_weather.itertuples(index=False):
        report_lines.append(
            f"| {city} | {weather} | {mean_minutes:.2f} | {count} | {rate:.2%} |"
        )

    report_lines.extend([
        "",
        "## Orders taking more than 60 minutes",
        "",
        "| City | Orders over 60 minutes (%) |",
        "| --- | ---: |",
    ])
    for city, percentage in over_60_by_city.items():
        report_lines.append(f"| {city} | {percentage:.2f} |")

    delivery = merged["delivery_time_min"].to_numpy()
    order_cities = merged["city"].to_numpy()
    order_weather = merged["weather"].to_numpy()

    cities = over_60_by_city.index.to_numpy()
    weather_types = np.sort(np.unique(order_weather))

    city_mask = order_cities[:, None] == cities
    weather_mask = order_weather[:, None] == weather_types

    numpy_over_60 = (
        100 * (city_mask & (delivery[:, None] > 60)).sum(axis=0)
        / city_mask.sum(axis=0)
    )

    city_weather_mask = city_mask[:, :, None] & weather_mask[:, None, :]
    delivery_totals = np.where(
        city_weather_mask, delivery[:, None, None], 0
    ).sum(axis=0)
    numpy_means = delivery_totals / city_weather_mask.sum(axis=0)

    pandas_means = (
        city_weather.pivot(index="city", columns="weather", values="mean_delivery_min")
        .reindex(index=cities, columns=weather_types)
        .to_numpy()
    )

    percentage_difference = np.max(
        np.abs(numpy_over_60 - over_60_by_city.to_numpy())
    )
    mean_difference = np.max(np.abs(numpy_means - pandas_means))

    assert percentage_difference <= 1e-6, "City percentages differ"
    assert mean_difference <= 1e-6, "City-weather means differ"

    check_result = (
        f"Maximum NumPy–pandas differences: {percentage_difference:.2e} percentage "
        f"points for city percentages and {mean_difference:.2e} minutes for "
        "city-weather means."
    )
    print(check_result)
    report_lines.extend(["", "## NumPy cross-check", "", check_result])

    report_lines.extend([
        "",
        "## Skewness before and after a log transform",
        "",
        "| Column | Original skewness | Log-transformed skewness |",
        "| --- | ---: | ---: |",
    ])

    for column in ("delivery_time_min", "order_value_inr"):
        values = train_imputed[column]
        original_skew = values.skew()
        log_skew = np.log(values).skew()
        report_lines.append(f"| {column} | {original_skew:.4f} | {log_skew:.4f} |")

    numeric_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
    ]
    correlations = train_imputed[numeric_features].corrwith(
        train_imputed["delivery_time_min"]
    )
    top_features = correlations.abs().nlargest(3).index

    report_lines.extend([
        "",
        "## Three strongest numeric correlations with delivery time",
        "",
        "| Feature | Pearson correlation |",
        "| --- | ---: |",
    ])
    for feature in top_features:
        report_lines.append(f"| {feature} | {correlations[feature]:.4f} |")

        raw_unique = raw.drop_duplicates()

    impossible_orders = raw_unique["items"].eq(0) | raw_unique["distance_km"].le(0)

    missing_data = (
        raw_unique[["distance_km", "prep_time_min", "rider_load", "weather"]]
        .isna()
        .any(axis=1)
        | raw_unique["weather"].eq("NA")
    )

    raw_city = raw_unique["city"]
    standard_city = raw_city.str.strip().str.title().replace("Bangalore", "Bengaluru")
    raw_timestamps = raw_unique["order_ts"]
    day_first_format = raw_timestamps.str.contains("/", regex=False)
    currency_text = raw_unique["order_value_inr"].str.startswith("INR ")
    inconsistent = raw_city.ne(standard_city) | day_first_format | currency_text

    # Rewrite day-first timestamps as year-first before checking the date window.
    year_first_text = raw_timestamps.str.replace(
        r"^(\d{2})/(\d{2})/(\d{4}) ", r"\3-\2-\1 ", regex=True
    )
    parsed_timestamps = pd.to_datetime(
        year_first_text, format="%Y-%m-%d %H:%M"
    )
    outside_window = ~parsed_timestamps.between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    )
    future_timestamps = parsed_timestamps.gt(pd.Timestamp.now())
    timeliness_defects = outside_window | future_timestamps

    report_lines.extend([
        "",
        "## Data-quality findings",
        "",
        "Counts are distinct orders after exact duplicates are removed.",
        "",
        "| Dimension | Defect checked | Affected orders | Handling |",
        "| --- | --- | ---: | --- |",
        f"| Accuracy | Zero items or negative distance | {impossible_orders.sum()} | Step 4 removed these orders. |",
        f"| Completeness | Missing distance, prep time, rider load, or weather | {missing_data.sum()} | Step 2 converted weather `NA` to missing. Training-based imputation filled missing values after the split. |",
        f"| Consistency | City spelling or formatting, day-first timestamps, or currency values stored as text | {inconsistent.sum()} | Steps 2 and 3 standardized the text and converted the types. |",
        f"| Timeliness | Timestamp outside the expected window or in the future | {timeliness_defects.sum()} | The date-window check runs after timestamp conversion in Step 3. |",
    ])
    
    alpha = 0.05
    weather_samples = {
        weather: train_imputed.loc[
            train_imputed["weather"].eq(weather), "delivery_time_min"
        ].sample(n=500, random_state=42)
        for weather in ("clear", "rain")
    }

    normality = {
        weather: stats.shapiro(sample)
        for weather, sample in weather_samples.items()
    }
    normal_enough = all(result.pvalue >= alpha for result in normality.values())

    report_lines.extend([
        "",
        "## Hypothesis tests",
        "",
        f"All tests use the imputed training set and a significance level of {alpha:.2f}.",
        "",
        "### Clear versus rainy weather",
        "",
        "Shapiro–Wilk checks whether delivery times in each 500-order sample "
        "are consistent with a normal distribution.",
        "H0: Delivery times follow a normal distribution. "
        "H1: Delivery times depart from a normal distribution.",
        "",
        "| Weather | W statistic | p-value | Decision |",
        "| --- | ---: | ---: | --- |",
    ])
    for weather, result in normality.items():
        decision = "Reject H0" if result.pvalue < alpha else "Do not reject H0"
        report_lines.append(
            f"| {weather} | {result.statistic:.4f} | {result.pvalue:.4g} | {decision} |"
        )

    clear = weather_samples["clear"]
    rain = weather_samples["rain"]

    if normal_enough:
        test_name = "Welch's two-sample t-test"
        reason = "Neither Shapiro–Wilk test rejected normality."
        comparison = stats.ttest_ind(clear, rain, equal_var=False)
        hypotheses = "H0: Mean delivery times are equal. H1: Mean delivery times differ."
        comparison_target = "mean delivery times"
    else:
        test_name = "Mann–Whitney U test"
        reason = "At least one Shapiro–Wilk test rejected normality."
        comparison = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        hypotheses = (
            "H0: The delivery-time distributions are the same. "
            "H1: The delivery-time distributions differ."
        )
        comparison_target = "delivery-time distributions"

    if comparison.pvalue < alpha:
        decision = f"The {comparison_target} differ between clear and rainy orders."
    else:
        decision = (
            f"The samples give insufficient evidence that the {comparison_target} "
            "differ between clear and rainy orders."
        )

    report_lines.extend([
        "",
        f"**{test_name}.** {reason}",
        "",
        hypotheses,
        "",
        f"Statistic = {comparison.statistic:.4f}, p-value = {comparison.pvalue:.4g}.",
        "",
        decision,
    ])
    print(f"Weather comparison: {test_name}, p-value={comparison.pvalue:.4g}")

    city_groups = [
        group["delivery_time_min"].to_numpy()
        for _, group in train_imputed.groupby("city")
    ]
    city_comparison = stats.kruskal(*city_groups)

    if city_comparison.pvalue < alpha:
        city_decision = (
            "Delivery times differ across at least two cities, so the operations "
            "team should examine individual city results before setting targets."
        )
    else:
        city_decision = (
            "The training data provide insufficient evidence of a city-level "
            "difference in delivery times."
        )

    report_lines.extend([
        "",
        "### Delivery times across the five cities",
        "",
        "We used the Kruskal–Wallis test because the earlier Shapiro–Wilk "
        "tests rejected normality.",
        "",
        "H0: The five cities have the same delivery-time distribution.",
        "H1: At least one city's delivery-time distribution differs.",
        "",
        f"H statistic = {city_comparison.statistic:.4f}, "
        f"p-value = {city_comparison.pvalue:.4g}, significance level = {alpha:.2f}.",
        "",
        city_decision,
    ])
    print(f"City comparison: Kruskal-Wallis, p-value={city_comparison.pvalue:.4g}")
    
    observed = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"])
    chi_square = stats.chi2_contingency(observed)
    expected = pd.DataFrame(
        chi_square.expected_freq,
        index=observed.index,
        columns=observed.columns,
    )

    if chi_square.pvalue < alpha:
        payment_decision = "Cancellation rates vary by payment method in the training data."
    else:
        payment_decision = (
            "The training data give insufficient evidence that cancellation rates "
            "vary by payment method."
        )

    report_lines.extend([
        "",
        "### Payment method and cancellation",
        "",
        "H0: Payment method and cancellation are independent.",
        "H1: Payment method and cancellation are associated.",
        "",
        f"Chi-square statistic = {chi_square.statistic:.4f}, "
        f"degrees of freedom = {chi_square.dof}, "
        f"p-value = {chi_square.pvalue:.4g}, significance level = {alpha:.2f}.",
        "",
        payment_decision,
        "An association can reflect other factors, such as basket value or delivery distance.",
        "",
        "**Observed counts**",
        "",
        "| Payment method | Completed | Cancelled |",
        "| --- | ---: | ---: |",
    ])
    for method, completed, cancelled in observed.itertuples():
        report_lines.append(f"| {method} | {completed} | {cancelled} |")

    report_lines.extend([
        "",
        "**Expected counts if payment method and cancellation are independent**",
        "",
        "| Payment method | Completed | Cancelled |",
        "| --- | ---: | ---: |",
    ])
    for method, completed, cancelled in expected.itertuples():
        report_lines.append(f"| {method} | {completed:.2f} | {cancelled:.2f} |")

    print(f"Payment and cancellation: chi-square p-value={chi_square.pvalue:.4g}")
    
    delivery_times = train_imputed["delivery_time_min"]
    n_orders = len(delivery_times)
    mean_delivery = delivery_times.mean()
    sample_std = delivery_times.std(ddof=1)
    standard_error = sample_std / np.sqrt(n_orders)
    lower_ci = mean_delivery - 1.96 * standard_error
    upper_ci = mean_delivery + 1.96 * standard_error

    report_lines.extend([
        "",
        "### 95% confidence interval for mean delivery time",
        "",
        "| Training orders | Mean (min) | Sample standard deviation (min) | Lower bound (min) | Upper bound (min) |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {n_orders} | {mean_delivery:.2f} | {sample_std:.2f} | {lower_ci:.2f} | {upper_ci:.2f} |",
        "",
        "If we repeatedly sampled orders and used the same method, about 95% "
        "of the resulting intervals would contain the true mean delivery time.",
        "",
        "**Type I error in the weather test.** Concluding that clear and rainy "
        "delivery-time distributions differ when they are actually the same.",
        "",
        "**Type II error in the weather test.** Failing to detect a real "
        "difference between clear and rainy delivery-time distributions.",
    ])

    print(
        f"Mean delivery time: {mean_delivery:.2f} min "
        f"(95% CI: {lower_ci:.2f} to {upper_ci:.2f} min)"
    )
    report_path = Path("reports/partA_data_audit.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Audit report saved to {report_path}")


if __name__ == "__main__":
    main()