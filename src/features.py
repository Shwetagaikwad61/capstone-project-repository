import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_in_rain",
    "rating",
    "avg_prep_min",
    "price_tier",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def build_features(
    df: pd.DataFrame, freq_counts: dict[int, int]
) -> pd.DataFrame:
    """Build order-time features using restaurant data and training counts."""
    restaurants = pd.read_csv("data/restaurants.csv")
    features = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    order_time = pd.to_datetime(features["order_ts"], format="ISO8601")
    features["hour"] = order_time.dt.hour
    features["peak_hour"] = features["hour"].between(19, 21).astype(int)

    angle = 2 * np.pi * features["hour"] / 24
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)

    features["restaurant_frequency"] = (
        features["restaurant_id"].map(freq_counts).fillna(0).astype(int)
    )

    rainy = features["weather"].isin(["rain", "heavy_rain"])
    features["distance_in_rain"] = (
        features["distance_km"].mul(rainy).where(features["weather"].notna())
    )

    features["distance_band"] = pd.cut(
        features["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object)

    return features


def make_feature_steps(freq_counts: dict[int, int], *, drop_first: bool):
    """Create the feature-building and preprocessing steps for a model."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "encode",
            OneHotEncoder(
                drop="first" if drop_first else None,
                handle_unknown="ignore",
            ),
        ),
    ])

    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

    return [
        (
            "build_features",
            FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}),
        ),
        ("preprocess", preprocess),
    ]