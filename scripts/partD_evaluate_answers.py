import csv
import json
import re
from pathlib import Path

from app.judge import DIMENSIONS, judge_answer
from app.retrieval import indexed_policies_by_id, reranked_search
from app.support import answer


def main():
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    assert len(golden) == 16
    policies = indexed_policies_by_id()
    results = []

    for case_id, row in enumerate(golden, start=1):
        question = row["question"]
        expected_id = row["expected_doc_id"]

        top_three = reranked_search(question, top_k=3)
        reply = answer(question)
        source_context = "\n".join(policies[doc_id] for doc_id in reply["sources"])

        try:
            scores = judge_answer(
                question, reply["answer"], policies[expected_id], source_context
            )
        except ValueError as error:
            raise ValueError(f"Judge failed on question {case_id}: {question}") from error

        threshold_passed = reply["threshold_passed"]
        if threshold_passed is None:
            threshold_outcome = "Skipped"
        else:
            threshold_outcome = "Passed" if threshold_passed else "Refused"

        results.append({
            "case_id": case_id,
            "question": question,
            "expected_policy": policies[expected_id],
            "assistant_answer": reply["answer"],
            "sources": reply["sources"],
            "hit_at_3": expected_id in top_three,
            "threshold_outcome": threshold_outcome,
            "scores": scores,
        })
        print(
            f"{case_id}/16: judge accuracy={scores['accuracy']['score']}/5",
            flush=True,
        )

    lines = [
        "## Assistant answer evaluation",
        "",
        "The local judge graded all 16 golden questions. It saw the expected "
        "policy and the source context returned by the assistant.",
        "",
        "| Dimension | Mean score out of 5 |",
        "| --- | ---: |",
    ]
    for dimension in DIMENSIONS:
        mean_score = sum(row["scores"][dimension]["score"] for row in results) / len(results)
        lines.append(f"| {dimension.capitalize()} | {mean_score:.2f} |")
        print(f"Mean {dimension}: {mean_score:.2f}/5")

    lines.extend([
        "",
        "### Where answers failed",
        "",
        "| Case | Question | Retrieval hit@3 | Threshold outcome | Returned policy | Judge accuracy |",
        "| ---: | --- | --- | --- | --- | ---: |",
    ])
    for row in results:
        question = row["question"].replace("|", "\\|")
        hit = "Yes" if row["hit_at_3"] else "No"
        sources = ", ".join(row["sources"]) or "None"
        accuracy = row["scores"]["accuracy"]["score"]
        lines.append(
            f"| {row['case_id']} | {question} | {hit} | "
            f"{row['threshold_outcome']} | {sources} | {accuracy} |"
        )

    report_path = Path("reports/partD_support_assistant.md")
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    pattern = re.compile(r"^## Assistant answer evaluation\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")
    Path("reports/partD_answer_judgments.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    review_path = Path("data/partD_human_review.csv")
    fields = ("case_id", "question", "expected_policy", "assistant_answer", "human_accuracy")

    if not review_path.exists():
        with review_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for row in results[:8]:
                writer.writerow({
                    **{field: row[field] for field in fields[:-1]},
                    "human_accuracy": "",
                })

    print(f"Human review sheet: {review_path}")


if __name__ == "__main__":
    main()