import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from app.triage import classify_ticket

LABELS = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)

INSTRUCTIONS = (
    "You are a customer support triage assistant for a food-delivery service.\n"
    "Read the customer ticket and choose exactly one category.\n"
    f"Allowed categories: {', '.join(LABELS)}.\n"
    'Return only a JSON object with one key, "category", whose value is '
    "exactly one allowed category. Do not include an explanation or Markdown."
)

TICKET_SLOT = "Customer ticket: {{ticket}}\nResponse:"


def main():
    tickets = pd.read_csv("data/tickets.csv")
    evaluation = tickets.sample(100, random_state=42)
    evaluation_texts = set(evaluation["text"])

    eligible = tickets.loc[~tickets["text"].isin(evaluation_texts)]
    examples = []

    for label in LABELS:
        example = eligible.loc[eligible["category"].eq(label)].iloc[0]
        examples.append((example["text"], label))

    assert len(examples) == len(LABELS)
    assert len({text for text, _ in examples}) == len(LABELS)
    assert all(text not in evaluation_texts for text, _ in examples)

    example_lines = []
    for text, label in examples:
        example_lines.extend([
            f"Customer ticket: {json.dumps(text, ensure_ascii=False)}",
            f"Response: {json.dumps({'category': label})}",
            "",
        ])

    prompts_dir = Path("prompts")
    prompts_dir.mkdir(exist_ok=True)

    zero_shot = f"{INSTRUCTIONS}\n\n{TICKET_SLOT}\n"
    few_shot = "\n".join([
        INSTRUCTIONS,
        "",
        "Worked examples",
        "",
        *example_lines,
        TICKET_SLOT,
        "",
    ])

    (prompts_dir / "triage_zero_shot.txt").write_text(zero_shot, encoding="utf-8")
    (prompts_dir / "triage_few_shot.txt").write_text(few_shot, encoding="utf-8")

    print(f"Evaluation tickets: {len(evaluation)}")
    print(f"Few-shot examples: {len(examples)}")
    print("Checked that no example text appears in the evaluation sample.")
    print("Saved both triage prompts in prompts/.")
    truth = evaluation["category"].tolist()
    results = {}

    report = [
        "# Part D — Support assistant",
        "",
        "## Ticket triage",
        "",
        "Both prompts were evaluated on the same 100 tickets sampled with "
        "seed 42. We verified that none of the six worked examples had "
        "the same text as an evaluation ticket.",
        "",
        "The model used greedy decoding. Invalid responses count as "
        "incorrect and reduce recall for the true category.",
    ]

    for name, template in (("Zero-shot", zero_shot), ("Few-shot", few_shot)):
        predictions = []
        for number, text in enumerate(evaluation["text"], start=1):
            category = classify_ticket(text, template)
            predictions.append(category if category is not None else "INVALID")

            if number % 20 == 0:
                print(f"{name}: {number}/{len(evaluation)} tickets evaluated", flush=True)

        accuracy = accuracy_score(truth, predictions)
        invalid_rate = predictions.count("INVALID") / len(predictions)
        results[name] = (accuracy, invalid_rate)

        precision, recall, _, _ = precision_recall_fscore_support(
            truth, predictions, labels=LABELS, zero_division=0
        )
        matrix = confusion_matrix(truth, predictions, labels=LABELS)

        report.extend([
            "",
            f"### {name}",
            "",
            f"Accuracy: **{accuracy:.2%}**. Invalid-output rate: **{invalid_rate:.2%}**.",
            "",
            "| Category | Precision | Recall |",
            "| --- | ---: | ---: |",
        ])
        for label, label_precision, label_recall in zip(LABELS, precision, recall):
            report.append(f"| {label} | {label_precision:.4f} | {label_recall:.4f} |")

        report.extend([
            "",
            "Rows are actual labels and columns are predicted labels. "
            "Invalid predictions are counted separately below the 6×6 matrix.",
            "",
            "| Actual | " + " | ".join(LABELS) + " |",
            "| --- | " + " | ".join(["---:"] * len(LABELS)) + " |",
        ])
        for label, row in zip(LABELS, matrix):
            report.append(f"| {label} | " + " | ".join(map(str, row)) + " |")

        invalid_by_label = [
            f"{label}: {sum(actual == label and predicted == 'INVALID' for actual, predicted in zip(truth, predictions))}"
            for label in LABELS
        ]
        report.extend(["", "Invalid outputs by actual category — " + ", ".join(invalid_by_label) + "."])
        print(f"{name}: accuracy={accuracy:.2%}, invalid outputs={invalid_rate:.2%}")

    zero_accuracy, zero_invalid = results["Zero-shot"]
    few_accuracy, few_invalid = results["Few-shot"]
    accuracy_change = 100 * (few_accuracy - zero_accuracy)
    invalid_change = 100 * (few_invalid - zero_invalid)

    report.extend([
        "",
        "### Effect of the worked examples",
        "",
        f"Adding one example per category changed accuracy by "
        f"{accuracy_change:+.1f} percentage points and the invalid-output rate "
        f"by {invalid_change:+.1f} percentage points on the same tickets.",
    ])

    report_path = Path("reports/partD_support_assistant.md")
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Triage report saved to {report_path}")

if __name__ == "__main__":
    main()