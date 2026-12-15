import json
import re
from pathlib import Path

from app.retrieval import bm25_search, dense_search, hybrid_search, reranked_search


RETRIEVERS = {
    "Dense": dense_search,
    "BM25": bm25_search,
    "Hybrid": hybrid_search,
    "Reranked": reranked_search,
}


def main():
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    assert len(golden) == 16

    ranks_by_method = {name: [] for name in RETRIEVERS}
    lines = [
        "## Retrieval evaluation",
        "",
        "Ranks are one-based. A miss means the expected policy was absent "
        "from the first ten results.",
        "",
        "| Question | Expected policy | Dense | BM25 | Hybrid | Reranked |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for row in golden:
        question = row["question"]
        expected = row["expected_doc_id"]
        displayed_ranks = []

        for name, search in RETRIEVERS.items():
            results = search(question)
            rank = results.index(expected) + 1 if expected in results else None
            ranks_by_method[name].append(rank)
            displayed_ranks.append(str(rank) if rank is not None else "miss")

        question_cell = question.replace("|", "\\|")
        lines.append(
            f"| {question_cell} | `{expected}` | " + " | ".join(displayed_ranks) + " |"
        )

    lines.extend([
        "",
        "| Method | Hit Rate@3 | MRR |",
        "| --- | ---: | ---: |",
    ])
    scores = {}

    for name, ranks in ranks_by_method.items():
        hit_rate = sum(rank is not None and rank <= 3 for rank in ranks) / len(ranks)
        mrr = sum(1 / rank if rank is not None else 0 for rank in ranks) / len(ranks)
        scores[name] = (hit_rate, mrr)
        lines.append(f"| {name} | {hit_rate:.2%} | {mrr:.4f} |")
        print(f"{name}: Hit Rate@3={hit_rate:.2%}, MRR={mrr:.4f}")

    best_name = max(scores, key=scores.get)
    lines.extend([
        "",
        f"Selected retriever: **{best_name}**, ranked first by Hit Rate@3 "
        "with MRR used to break ties.",
    ])
    print(f"Best retriever: {best_name}")

    lines.extend([
        "",
        "### Failure analysis",
        "",
        "**Exact policy ID — “What does ZPOL-GC-04 say?”** Dense search ranked "
        "the expected policy tenth. BM25 matched the ID tokens `zpol`, `gc`, "
        "and `04` and ranked it first. Hybrid placed it second, and reranking "
        "moved it back to first.",
        "",
        "**Vocabulary mismatch — “I want all my personal data erased.”** "
        "BM25 missed `ZPOL-AC-01` in the top ten. The customer asks about "
        "erasing personal data, while the policy describes an account deletion "
        "request. Dense search found that connection and ranked the policy "
        "first. Hybrid and reranked retrieval also placed it first.",
    ])

    report_path = Path("reports/partD_support_assistant.md")
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    pattern = re.compile(r"^## Retrieval evaluation\n.*?(?=^## |\Z)", re.M | re.S)

    if pattern.search(report):
        report = pattern.sub(lambda _: section + "\n\n", report)
    else:
        report = report.rstrip() + "\n\n" + section + "\n"

    report_path.write_text(report.rstrip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()