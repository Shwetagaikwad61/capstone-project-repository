import json
import re
from pathlib import Path

from app.retrieval import dense_hits


def main():
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    out_of_scope = json.loads(Path("data/oos_questions.json").read_text(encoding="utf-8"))
    assert len(golden) == 16 and len(out_of_scope) == 8

    in_scope_scores = [dense_hits(row["question"], top_k=1)[0][1] for row in golden]
    out_of_scope_scores = [
        dense_hits(question, top_k=1)[0][1] for question in out_of_scope
    ]

    lines = [
        "## Similarity threshold",
        "",
        "A question passes the guardrail when its top dense cosine similarity "
        "is at least the threshold. Passing means the assistant can attempt "
        "an answer. Answer accuracy is evaluated separately.",
        "",
        "| Threshold | Golden questions passed | Out-of-scope questions refused | Combined correct-behaviour rate |",
        "| ---: | ---: | ---: | ---: |",
    ]
    trials = []

    for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        answered = sum(score >= threshold for score in in_scope_scores)
        refused = sum(score < threshold for score in out_of_scope_scores)
        correct = answered + refused
        trials.append((threshold, correct))

        lines.append(
            f"| {threshold:.2f} | {answered}/16 ({answered / 16:.2%}) | "
            f"{refused}/8 ({refused / 8:.2%}) | {correct}/24 ({correct / 24:.2%}) |"
        )

    threshold, correct = max(trials, key=lambda trial: (trial[1], -trial[0]))
    lines.extend([
        "",
        f"The selected threshold is **{threshold:.2f}**, with **{correct}/24** "
        "correct guardrail decisions. When runs tie, we choose the lower threshold.",
        "",
        "A threshold that is too high refuses questions the policy corpus can "
        "answer. A threshold that is too low lets unrelated questions reach "
        "the answer generator.",
    ])

    config_path = Path("app/answer_config.json")
    config_path.write_text(
        json.dumps({"min_similarity": threshold}, indent=2) + "\n",
        encoding="utf-8",
    )

    report_path = Path("reports/partD_support_assistant.md")
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    pattern = re.compile(r"^## Similarity threshold\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")
    print(f"Selected threshold: {threshold:.2f}")
    print(f"Correct guardrail decisions: {correct}/24 ({correct / 24:.2%})")


if __name__ == "__main__":
    main()
    