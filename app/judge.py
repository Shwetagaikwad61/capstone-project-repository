import json
from pathlib import Path

from app.local_model import generate_text


DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


def judge_answer(question, answer_text, expected_policy, source_context):
    template = Path("prompts/judge_rubric.txt").read_text(encoding="utf-8")
    prompt = (
        template.replace("{{question}}", question)
        .replace("{{expected_policy}}", expected_policy)
        .replace("{{source_context}}", source_context)
        .replace("{{answer}}", answer_text)
    )
    raw = generate_text(prompt, max_new_tokens=650)
    lines = raw.strip().splitlines()
    payload = raw

    if (
        len(lines) >= 3
        and lines[0].strip().lower() in {"```json", "```"}
        and lines[-1].strip() == "```"
    ):
        payload = "\n".join(lines[1:-1])

    try:
        scores = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"Judge returned invalid JSON: {raw!r}") from error

    if not isinstance(scores, dict) or set(scores) != set(DIMENSIONS):
        raise ValueError(f"Judge returned unexpected dimensions: {raw!r}")

    for dimension, entry in scores.items():
        if not isinstance(entry, dict) or set(entry) != {"score", "reason"}:
            raise ValueError(f"Invalid judge entry for {dimension}: {entry!r}")
        score = entry["score"]
        reason = entry["reason"]
        if type(score) is not int or not 1 <= score <= 5:
            raise ValueError(f"Invalid judge score for {dimension}: {score!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Missing judge reason for {dimension}")

    return scores