import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from scripts.partB_cancel_risk import select_cost_threshold


HUMAN_REVIEW_CAPACITY = 0.05


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    model = joblib.load("models/cancel_pipeline.joblib")
    config_path = Path("models/cancel_threshold.json")
    lower = float(json.loads(config_path.read_text(encoding="utf-8"))["threshold"])

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = cross_val_predict(
        model, train, train["cancelled"], cv=folds, method="predict_proba"
    )[:, 1]

    original_cutoff, _, sweep = select_cost_threshold(train["cancelled"], oof)
    if original_cutoff != lower:
        raise ValueError("The training cost sweep did not reproduce the saved cutoff.")

    candidates = [
        (cutoff, metrics["cost"])
        for cutoff, metrics in sweep
        if cutoff > lower and (oof >= cutoff).mean() <= HUMAN_REVIEW_CAPACITY
    ]
    if not candidates:
        raise ValueError("No cutoff above the saved threshold meets the review capacity.")

    upper, _ = min(candidates, key=lambda candidate: (candidate[1], candidate[0]))

    scores = model.predict_proba(test)[:, 1]
    cancelled = test["cancelled"].eq(1).to_numpy()
    bands = [
        (
            f"Below {lower:.2f}",
            "No action",
            scores < lower,
            cancelled,
            120,
            "Missed cancellations",
        ),
        (
            f"{lower:.2f} to below {upper:.2f}",
            "Send a confirmation message",
            (scores >= lower) & (scores < upper),
            ~cancelled,
            15,
            "False flags",
        ),
        (
            f"{upper:.2f} or higher",
            "Route to a human support agent",
            scores >= upper,
            ~cancelled,
            15,
            "False flags",
        ),
    ]

    lines = [
        "## Human oversight policy",
        "",
        f"The first cutoff is the saved Part B threshold of **{lower:.2f}**. "
        f"The second cutoff is **{upper:.2f}**, chosen from the same out-of-fold "
        "cost sweep under an assumed human-review capacity of 5% of orders.",
        "",
        "| Cancellation score | Action | Test orders | Orders per 1,000 | Cost source | Cost per 1,000 (INR) |",
        "| --- | --- | ---: | ---: | --- | ---: |",
    ]

    total_cost = 0.0
    for label, action, in_band, costly_outcome, unit_cost, cost_source in bands:
        count = int(in_band.sum())
        volume = count * 1000 / len(test)
        cost = int((in_band & costly_outcome).sum()) * unit_cost * 1000 / len(test)
        total_cost += cost
        lines.append(
            f"| {label} | {action} | {count} | {volume:.2f} | "
            f"{cost_source} | {cost:.2f} |"
        )
        print(f"{action}: {volume:.2f} orders per 1,000, INR {cost:.2f} per 1,000")

    lines.extend([
        "",
        f"The estimated total cost is **INR {total_cost:,.2f} per 1,000 orders** "
        "under the Part B assumptions. Both follow-up bands use the INR 15 "
        "false-flag cost. Staffing costs would need a separate estimate.",
        "", 
        "The 5% review capacity was a planning assumption used to choose "
        "the cutoff on out-of-fold training predictions. On the held-out "
        f"test set, {int((scores >= upper).sum())} of {len(test):,} orders "
        f"({(scores >= upper).mean():.2%}) would go to an agent. Staff should "
        "review expected demand before using this policy.",
        "The agent checks the order details and decides whether to contact "
        "the customer. The score alone triggers no cancellation.",
    ])

    report_path = Path("reports/partE_serving_and_responsible_ai.md")
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    pattern = re.compile(r"^## Human oversight policy\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")
    print(f"Human review starts at: {upper:.2f}")
    print(f"Total cost: INR {total_cost:,.2f} per 1,000 orders")


if __name__ == "__main__":
    main()