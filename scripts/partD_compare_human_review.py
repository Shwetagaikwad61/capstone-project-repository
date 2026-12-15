import csv
import json
import re
from pathlib import Path


def main():
    judgments_path = Path("reports/partD_answer_judgments.json")
    judgments = json.loads(judgments_path.read_text(encoding="utf-8"))
    judge_by_case = {row["case_id"]: row for row in judgments}

    review_path = Path("data/partD_human_review.csv")
    with review_path.open(encoding="utf-8-sig", newline="") as file:
        reviews = list(csv.DictReader(file))

    case_ids = [int(row["case_id"]) for row in reviews]
    if sorted(case_ids) != list(range(1, 9)):
        raise ValueError("Expected one human review for each of cases 1 through 8.")

    lines = [
        "## Human review comparison",
        "",
        "| Case | Human accuracy | Judge accuracy | Absolute difference |",
        "| ---: | ---: | ---: | ---: |",
    ]
    differences = []

    for review in reviews:
        case_id = int(review["case_id"])
        judgment = judge_by_case[case_id]

        if review["assistant_answer"] != judgment["assistant_answer"]:
            raise ValueError(f"The assistant answer changed for case {case_id}.")

        score_text = review["human_accuracy"].strip()
        if score_text not in {"1", "2", "3", "4", "5"}:
            raise ValueError(f"Enter a human score from 1 to 5 for case {case_id}.")

        human_score = int(score_text)
        judge_score = judgment["scores"]["accuracy"]["score"]
        difference = abs(human_score - judge_score)
        differences.append(difference)
        lines.append(f"| {case_id} | {human_score} | {judge_score} | {difference} |")

    mean_difference = sum(differences) / len(differences)
    within_one = sum(difference <= 1 for difference in differences)
    share = within_one / len(differences)

    summary = (
        f"Mean absolute difference: **{mean_difference:.2f} points**. "
        f"Within one point: **{within_one}/{len(differences)} ({share:.0%})**."
    )
    lines.extend(["", summary])

    report_path = Path("reports/partD_support_assistant.md")
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    pattern = re.compile(r"^## Human review comparison\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")
    print(f"Mean absolute difference: {mean_difference:.2f} points")
    print(f"Within one point: {within_one}/{len(differences)} ({share:.0%})")


if __name__ == "__main__":
    main()