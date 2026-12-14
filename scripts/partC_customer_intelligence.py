from pathlib import Path

import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

def fit_recommender(ratings, restaurant_ids):
    rating_matrix = ratings.pivot(
        index="user_id", columns="restaurant_id", values="rating"
    ).reindex(columns=restaurant_ids)

    user_means = rating_matrix.mean(axis=1)
    centered = rating_matrix.sub(user_means, axis=0).fillna(0.0)
    similarities = pd.DataFrame(
        cosine_similarity(centered.to_numpy().T),
        index=restaurant_ids,
        columns=restaurant_ids,
    )
    return rating_matrix, user_means, similarities, ratings["rating"].mean()


def predict_rating(user_id, restaurant_id, fitted):
    rating_matrix, user_means, similarities, global_mean = fitted

    if user_id not in rating_matrix.index:
        return global_mean

    user_mean = user_means.loc[user_id]
    known_ratings = rating_matrix.loc[user_id].dropna()
    weights = similarities.loc[restaurant_id, known_ratings.index]
    neighbours = (
        weights[weights.gt(0)]
        .sort_index()
        .sort_values(ascending=False, kind="stable")
        .head(10)
    )

    if neighbours.empty:
        return user_mean

    differences = known_ratings.loc[neighbours.index] - user_mean
    return user_mean + neighbours.dot(differences) / neighbours.abs().sum()

def main():
    customers = pd.read_csv("data/customers.csv")
    feature_columns = [
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
    ]

    scaled = StandardScaler().fit_transform(customers[feature_columns])
    distances = squareform(pdist(scaled, metric="euclidean"))
    segmentation_runs = {}

    report = [
        "# Part C — Customer intelligence",
        "",
        "## Comparing customer segments",
        "",
        "K-means used four standardized features, 10 starts per cluster count, "
        "and random seed 42.",
        "",
        "| Clusters | Within-cluster sum of squares | Dunn index |",
        "| ---: | ---: | ---: |",
    ]

    for cluster_count in range(2, 8):
        model = KMeans(n_clusters=cluster_count, n_init=10, random_state=42)
        labels = model.fit_predict(scaled)

        same_cluster = labels[:, None] == labels[None, :]
        closest_between = distances[~same_cluster].min()
        farthest_within = distances[same_cluster].max()
        dunn_index = closest_between / farthest_within
        segmentation_runs[cluster_count] = (model, dunn_index)

        report.append(
            f"| {cluster_count} | {model.inertia_:.2f} | {dunn_index:.4f} |"
        )
        print(
            f"K={cluster_count}: WCSS={model.inertia_:.2f}, "
            f"Dunn index={dunn_index:.4f}"
        )

    chosen_model, chosen_dunn = segmentation_runs[3]
    wcss_two = segmentation_runs[2][0].inertia_
    wcss_four = segmentation_runs[4][0].inertia_
    drop_to_three = 1 - chosen_model.inertia_ / wcss_two
    drop_to_four = 1 - wcss_four / chosen_model.inertia_

    grouped = customers.assign(segment=chosen_model.labels_ + 1).groupby("segment")
    profiles = grouped[feature_columns].mean()
    profiles.insert(0, "customer_count", grouped.size())

    segment_details = {
        profiles["late_night_share"].idxmax(): (
            "High-value late-night diners",
            "Show late-night menus from restaurants still open after 10 PM.",
        ),
        profiles["monthly_orders"].idxmin(): (
            "Occasional low-spend customers",
            "Send a free-delivery offer after 30 days without an order.",
        ),
        profiles["promo_share"].idxmax(): (
            "Frequent promo users",
            "Offer a reward after the customer's next three orders.",
        ),
    }

    report.extend([
        "",
        f"We chose **3 segments**. WCSS fell by {drop_to_three:.1%} from 2 to 3 "
        f"clusters and by {drop_to_four:.1%} from 3 to 4. "
        f"The Dunn index peaked at {chosen_dunn:.4f} for 3 clusters.",
        "",
        "## Customer segment profiles",
        "",
        "| Segment | Name | Customers | Monthly orders | Average order value (INR) | Promo share | Late-night share | Action |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ])

    for segment, count, orders, value, promo, late_night in profiles.itertuples():
        name, action = segment_details[segment]
        report.append(
            f"| {segment} | {name} | {count} | {orders:.2f} | {value:.2f} | "
            f"{promo:.1%} | {late_night:.1%} | {action} |"
        )
        print(f"Segment {segment}: {name} ({count} customers)")

        pca = PCA(svd_solver="full").fit(scaled)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    components_for_95 = int(np.searchsorted(cumulative, 0.95)) + 1

    np.testing.assert_allclose(explained.sum(), 1.0, rtol=0, atol=1e-6)

    centre_coordinates = pca.transform(chosen_model.cluster_centers_)

    report.extend([
        "",
        "## Principal component analysis",
        "",
        "| Component | Explained variance | Cumulative variance |",
        "| --- | ---: | ---: |",
    ])
    for index, (share, total) in enumerate(zip(explained, cumulative), start=1):
        report.append(f"| PC{index} | {share:.2%} | {total:.2%} |")

    report.extend([
        "",
        f"**{components_for_95} components** are needed to retain at least 95% "
        "of the variance.",
        "",
        "| Segment | Centre on PC1 | Centre on PC2 |",
        "| --- | ---: | ---: |",
    ])
    for segment, coordinates in enumerate(centre_coordinates, start=1):
        name, _ = segment_details[segment]
        report.append(f"| {name} | {coordinates[0]:.3f} | {coordinates[1]:.3f} |")

    report.extend([
        "",
        "A two-component summary can hide differences in ordering habits "
        "that appear in the remaining components. "
        "The components blend several behaviours, so the original profile "
        "averages are easier to use when choosing a marketing action.",
    ])

    print(f"PCA: {components_for_95} components needed for 95% variance")

    orders = pd.concat(
        [pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")],
        ignore_index=True,
    )
    anomaly_columns = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]
    anomaly_inputs = orders[anomaly_columns]
    anomaly_inputs = anomaly_inputs.fillna(anomaly_inputs.median())
    order_values = anomaly_inputs["order_value_inr"]

    z_scores = (order_values - order_values.mean()) / order_values.std(ddof=0)
    q1, q3 = order_values.quantile([0.25, 0.75])
    iqr = q3 - q1

    isolation_forest = IsolationForest(contamination=0.01, random_state=42)
    isolation_flags = isolation_forest.fit_predict(anomaly_inputs) == -1

    flags_by_method = {
        "Z-score": z_scores.abs().gt(3).to_numpy(),
        "IQR rule": (
            order_values.lt(q1 - 1.5 * iqr) | order_values.gt(q3 + 1.5 * iqr)
        ).to_numpy(),
        "Isolation Forest": isolation_flags,
    }

    anomaly_ids = pd.read_csv("data/anomaly_truth.csv")["order_id"]
    truth = orders["order_id"].isin(anomaly_ids).to_numpy()

    report.extend([
        "",
        "## Unusual-order detection",
        "",
        f"We used all {len(orders):,} cleaned orders and filled missing numeric "
        "inputs with their medians. Injected anomaly labels were used to score "
        "the detectors after fitting.",
        "",
        "| Method | Orders flagged | True positives | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])

    for name, flagged in flags_by_method.items():
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, flagged, average="binary", zero_division=0
        )
        true_positives = np.count_nonzero(flagged & truth)
        report.append(
            f"| {name} | {flagged.sum()} | {true_positives} | "
            f"{precision:.4f} | {recall:.4f} | {f1:.4f} |"
        )
        print(
            f"{name}: flagged={flagged.sum()}, true positives={true_positives}, "
            f"precision={precision:.4f}, recall={recall:.4f}, F1={f1:.4f}"
        )
        report.extend([
        "",
        "### Isolation Forest contamination sensitivity",
        "",
        "| Contamination | Orders flagged | True positives | Precision | Recall | F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for contamination in (0.005, 0.01, 0.02):
        detector = IsolationForest(contamination=contamination, random_state=42)
        flagged = detector.fit_predict(anomaly_inputs) == -1
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, flagged, average="binary", zero_division=0
        )
        true_positives = np.count_nonzero(flagged & truth)

        report.append(
            f"| {contamination:.1%} | {flagged.sum()} | {true_positives} | "
            f"{precision:.4f} | {recall:.4f} | {f1:.4f} |"
        )
        print(
            f"Contamination {contamination:.1%}: flagged={flagged.sum()}, "
            f"precision={precision:.4f}, recall={recall:.4f}, F1={f1:.4f}"
        )

    train_value_skew = pd.read_csv("data/train_imputed.csv")["order_value_inr"].skew()

    report.extend([
        "",
        "### Deployment recommendation",
        "",
        "I would use the Z-score rule to flag unusually large baskets. It "
        "caught every injected anomaly with zero false alarms in this dataset. "
        f"Part A found strong right skew in order values (skewness {train_value_skew:.4f}). "
        "If extreme values become common, they can pull the mean upward and "
        "inflate the standard deviation, making some unusual orders look less "
        "extreme. That masking did not cause missed detections here, where the "
        "injected anomalies were rare and stood out clearly.",
    ])
    interactions = pd.read_csv("data/interactions.csv")
    restaurant_ids = pd.Index(sorted(interactions["restaurant_id"].unique()))
    user_slots = 3000
    sparsity = 1 - len(interactions) / (user_slots * len(restaurant_ids))

    ratings_fit, ratings_test = train_test_split(
        interactions, test_size=0.20, random_state=42
    )
    fitted_recommender = fit_recommender(ratings_fit, restaurant_ids)

    predicted = [
        predict_rating(user_id, restaurant_id, fitted_recommender)
        for user_id, restaurant_id, _ in ratings_test.itertuples(index=False)
    ]
    baseline_predictions = np.full(len(ratings_test), ratings_fit["rating"].mean())
    baseline_rmse = root_mean_squared_error(ratings_test["rating"], baseline_predictions)
    item_rmse = root_mean_squared_error(ratings_test["rating"], predicted)

    report.extend([
        "",
        "## Restaurant recommendation",
        "",
        f"The rating panel has **{sparsity:.2%} sparsity** across "
        f"{user_slots:,} user slots and {len(restaurant_ids)} restaurants.",
        "",
        "We held out 20% of the ratings using seed 42. We subtracted each "
        "user's training mean, filled unrated entries with zero for the cosine "
        "calculation, and weighted up to 10 positively similar restaurants "
        "the user had rated. Similarity ties went to the smaller restaurant ID.",
        "",
        "With no positively similar rated restaurant, the prediction uses "
        "the user's training mean. A user with no training ratings gets "
        "the global training mean.",
        "",
        "| Method | Held-out rating RMSE |",
        "| --- | ---: |",
        f"| Global training mean | {baseline_rmse:.4f} |",
        f"| Item-based recommender | {item_rmse:.4f} |",
    ])

    print(f"Rating panel sparsity: {sparsity:.2%}")
    print(f"Global mean rating RMSE: {baseline_rmse:.4f}")
    print(f"Item-based rating RMSE: {item_rmse:.4f}")

    report.extend([
        "",
        "The item-based recommender had lower held-out RMSE. In a sparse "
        "rating panel, many users have rated few restaurants. Similar "
        "restaurants provide a useful signal when there is enough overlap, "
        "and the fallback gives a prediction when that signal is missing.",
        "",
        "### Top five recommendations",
        "",
        "For these lists, we refitted on all ratings and excluded every "
        "restaurant each user had already rated. Scores are ranked after "
        "rounding to six decimal places, with smaller restaurant IDs first on ties.",
        "",
        "| User | Rank | Restaurant ID | Predicted rating |",
        "| ---: | ---: | ---: | ---: |",
    ])

    full_recommender = fit_recommender(interactions, restaurant_ids)
    full_rating_matrix = full_recommender[0]

    for user_id in (1, 2, 3):
        already_rated = set(full_rating_matrix.loc[user_id].dropna().index)
        candidates = [
            (restaurant_id, predict_rating(user_id, restaurant_id, full_recommender))
            for restaurant_id in restaurant_ids
            if restaurant_id not in already_rated
        ]
        top_five = sorted(
            candidates, key=lambda item: (-round(item[1], 6), item[0])
        )[:5]

        assert len(top_five) == 5
        assert all(restaurant_id not in already_rated for restaurant_id, _ in top_five)

        for rank, (restaurant_id, score) in enumerate(top_five, start=1):
            report.append(f"| {user_id} | {rank} | {restaurant_id} | {score:.6f} |")

        recommended_ids = ", ".join(str(restaurant_id) for restaurant_id, _ in top_five)
        print(f"User {user_id} top five: {recommended_ids}")
    report_path = Path("reports/partC_customer_intelligence.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()