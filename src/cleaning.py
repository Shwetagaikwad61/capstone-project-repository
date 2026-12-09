import pandas as pd


MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def clean_orders(
    orders: pd.DataFrame,
    audit: list[tuple[str, int, int]] | None = None,
) -> pd.DataFrame:
    """Clean raw orders and record the counts at each step."""

    def record_step(step: str, frame: pd.DataFrame) -> None:
        if audit is not None:
            missing_cells = int(frame[MISSING_COLUMNS].isna().sum().sum())
            audit.append((step, len(frame), missing_cells))

    record_step("Raw data", orders)

    cleaned = orders.drop_duplicates(keep="first").copy()
    record_step("1. Remove exact duplicates", cleaned)

    cleaned["city"] = (
        cleaned["city"].str.strip().str.title().replace("Bangalore", "Bengaluru")
    )
    cleaned["weather"] = cleaned["weather"].str.strip().replace("NA", pd.NA)
    record_step("2. Standardize text", cleaned)

    cleaned["order_value_inr"] = (
        cleaned["order_value_inr"]
        .str.replace("INR ", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    timestamps = cleaned["order_ts"]
    day_first = timestamps.str.contains("/", regex=False)
    year_first_dates = pd.to_datetime(
        timestamps[~day_first], format="%Y-%m-%d %H:%M"
    )
    day_first_dates = pd.to_datetime(
        timestamps[day_first], format="%d/%m/%Y %H:%M"
    )
    cleaned["order_ts"] = pd.concat([year_first_dates, day_first_dates])
    record_step("3. Convert column types", cleaned)

    valid_items = cleaned["items"].ne(0)
    distance = cleaned["distance_km"]
    valid_distance = distance.isna() | distance.ge(0)
    cleaned = cleaned.loc[valid_items & valid_distance].copy()
    record_step("4. Remove impossible orders", cleaned)

    return cleaned


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag order values outside the limits calculated from training data."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train = train.copy()
    test = test.copy()

    for frame in (train, test):
        values = frame["order_value_inr"]
        frame["is_value_outlier"] = (values.lt(lower) | values.gt(upper)).astype(int)

    return train, test
def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill missing values in both sets using statistics from training."""
    fill_values = {
        "distance_km": train["distance_km"].median(),
        "prep_time_min": train["prep_time_min"].median(),
        "rider_load": train["rider_load"].median(),
        "weather": train["weather"].mode().iloc[0],
    }
    return train.fillna(fill_values), test.fillna(fill_values)