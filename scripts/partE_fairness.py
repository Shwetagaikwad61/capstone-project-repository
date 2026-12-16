import json
import re
from pathlib import Path

import joblib
import pandas as pd


def rate(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def main():
    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/cancel_pipeline.joblib")
    threshold_config = Path("models/cancel_threshold.json").read_text(encoding="utf-8")
    threshold = float(json.loads(threshold_config)["threshold"])

    probabilities = model.predict_proba(test)[:, 1]
    evaluated = test.assign(flagged=probabilities >= threshold)
    rows = []

    for city, orders in evaluated.groupby("city"):
        actual = orders["cancelled"].eq(1)
        flagged = orders["flagged"]
        positives = int(actual.sum())
        true_positives = int((actual & flagged).sum())
        false_positives = int((~actual & flagged).sum())

        rows.append({
            "city": city,
            "orders": len(orders),
            "positives": positives,
            "selection_rate": rate(flagged.sum(), len(orders)),
            "true_positive_rate": rate(true_positives, positives),
            "false_positive_rate": rate(false_positives, len(orders) - positives),
            "precision": rate(true_positives, flagged.sum()),
        })

    cities = pd.DataFrame(rows).set_index("city")
    assert len(cities) == 5, "Expected five cities in the test set"

    selection = cities["selection_rate"]
    recall = cities["true_positive_rate"]
    parity_difference = selection.max() - selection.min()
    opportunity_difference = recall.max() - recall.min()
    selection_ratio = rate(selection.min(), selection.max())
    ratio_status = "Flagged for review" if selection_ratio < 0.80 else "Above review cutoff"
    lowest_recall_city = recall.idxmin()
    smallest_positive_count = cities["positives"].min()

    lines = [
        "## Fairness across cities",
        "",
        f"We applied the saved cancellation threshold of **{threshold:.2f}** "
        "to the held-out test orders.",
        "",
        "| City | Orders | Actual cancellations | Selection rate | True-positive rate | False-positive rate | Precision |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for city, row in cities.iterrows():
        lines.append(
            f"| {city} | {row['orders']:.0f} | {row['positives']:.0f} | "
            f"{row['selection_rate']:.2%} | {row['true_positive_rate']:.2%} | "
            f"{row['false_positive_rate']:.2%} | {row['precision']:.2%} |"
        )

    summary = [
        f"Demographic parity difference: {parity_difference * 100:.2f} percentage points",
        f"Equal-opportunity difference: {opportunity_difference * 100:.2f} percentage points",
        f"Selection ratio: {selection_ratio:.3f} ({ratio_status})",
    ]
    for line in summary:
        print(line)

    lines.extend([
        "",
        *(f"- {line}." for line in summary),
        "",
        f"{lowest_recall_city} had the lowest share of actual cancellations caught. "
        f"The smallest city group had only {smallest_positive_count} actual "
        "cancellations, so a few orders can move its recall noticeably. "
        "These results are based on synthetic data.",
        "",
        f"One mitigation is to test a lower cutoff for {lowest_recall_city} "
        "on fresh validation data. It could catch more cancellations there, "
        "while increasing false alarms and the cost of confirmation messages.",
    ])

    report_path = Path("reports/partE_serving_and_responsible_ai.md")
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    pattern = re.compile(r"^## Fairness across cities\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()