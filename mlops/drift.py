import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


NUMERIC_FEATURES = {
    "items": "Yes",
    "order_value_inr": "Yes",
    "distance_km": "Yes",
    "prep_time_min": "No",
    "rider_load": "No",
    "promo_used": "Yes",
}
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def population_stability_index(reference_counts, current_counts):
    reference = reference_counts / reference_counts.sum()
    current = current_counts / current_counts.sum()

    reference = np.where(reference == 0, 1e-4, reference)
    current = np.where(current == 0, 1e-4, current)
    reference /= reference.sum()
    current /= current.sum()

    return float(np.sum((current - reference) * np.log(current / reference)))


def numeric_psi(reference, current):
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    if len(edges) <= 2:
        return 0.0, 1

    edges[0], edges[-1] = -np.inf, np.inf
    reference_counts = np.histogram(reference, bins=edges)[0]
    current_counts = np.histogram(current, bins=edges)[0]
    return population_stability_index(reference_counts, current_counts), len(edges) - 1


def weather_counts(frame):
    return (
        frame["weather"].fillna("missing")
        .value_counts()
        .reindex(WEATHER_CATEGORIES, fill_value=0)
        .to_numpy()
    )


def drift_label(psi):
    if psi > 0.20:
        return "Significant drift"
    if psi >= 0.10:
        return "Monitor"
    return "No drift"


def shifted_test_set(test):
    shifted = test.copy()
    shifted["distance_km"] += 4.0

    is_heavy_rain = shifted["weather"].fillna("missing").eq("heavy_rain")
    target_count = round(0.25 * len(shifted))
    to_relabel = target_count - int(is_heavy_rain.sum())
    eligible = shifted.index[~is_heavy_rain]

    rng = np.random.default_rng(42)
    chosen = rng.choice(eligible, size=to_relabel, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"

    assert shifted["weather"].eq("heavy_rain").sum() == target_count
    return shifted, to_relabel


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    shifted, to_relabel = shifted_test_set(test)

    heavy_rain_count = int(shifted["weather"].eq("heavy_rain").sum())
    lines = [
        "## Data drift",
        "",
        "The training set is the reference. Numeric PSI starts with ten "
        "reference quantile bins, merges duplicate edges and reports the "
        "actual bin count. Numeric comparisons drop missing values. Weather "
        "PSI treats missing weather as a category. Empty proportions receive "
        "1e-4 before the proportions are normalized again.",
        "",
        f"The simulated shift adds 4 km to known distances and relabels "
        f"{to_relabel} weather values, yielding {heavy_rain_count}/{len(shifted)} "
        "heavy-rain orders.",
    ]

    for name, current in (("Original test set", test), ("Shifted test set", shifted)):
        lines.extend([
            "",
            f"### {name}",
            "",
            "| Feature | Model input | Bins | KS statistic | KS p-value | PSI | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ])

        for feature, used_by_model in NUMERIC_FEATURES.items():
            reference_values = train[feature].dropna().to_numpy()
            current_values = current[feature].dropna().to_numpy()
            ks = ks_2samp(reference_values, current_values)
            psi, bins = numeric_psi(reference_values, current_values)

            lines.append(
                f"| {feature} | {used_by_model} | {bins} | {ks.statistic:.4f} | "
                f"{ks.pvalue:.4g} | {psi:.4f} | {drift_label(psi)} |"
            )
            if feature == "distance_km":
                print(f"{name}: distance_km PSI={psi:.4f} ({drift_label(psi)})")

        weather_psi = population_stability_index(weather_counts(train), weather_counts(current))
        lines.append(f"| weather | Yes | 4 | — | — | {weather_psi:.4f} | {drift_label(weather_psi)} |")
        print(f"{name}: weather PSI={weather_psi:.4f} ({drift_label(weather_psi)})")

    lines.extend([
        "",
        "Investigate PSI above 0.20 by checking changes in the data source and "
        "measuring model performance once outcomes are available. Retrain if "
        "the shift persists and model performance falls below the release gates.",
    ])
    print(f"Shifted heavy-rain count: {heavy_rain_count}/{len(shifted)}")

    report_path = Path("reports/partE_serving_and_responsible_ai.md")
    heading = "# Part E — Serving, MLOps, monitoring and responsible AI"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else heading
    section = "\n".join(lines)
    pattern = re.compile(r"^## Data drift\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()