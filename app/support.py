import json
from pathlib import Path

from app.local_model import generate_text
from app.retrieval import dense_hits, indexed_policies_by_id, reranked_search
from guardrails.input_guard import check_harmful_content, check_input
from guardrails.output_guard import sanitize_output


REFUSAL = "I don't have information about that. Please contact support."


def _answer_policy_question(question):
    config_path = Path("app/answer_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    similarity = dense_hits(question, top_k=1)[0][1]

    if similarity < config["min_similarity"]:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "similarity": similarity,
            "threshold_passed": False,
        }

    policy_id = reranked_search(question, top_k=1)[0]
    context = indexed_policies_by_id()[policy_id]
    policy_text = context.removeprefix(f"{policy_id}: ")

    template = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")
    prompt = template.replace("{{context}}", context).replace("{{question}}", question)
    decision = generate_text(prompt, max_new_tokens=8).strip().casefold()
    use_policy = decision.rstrip(".") == "yes"

    return {
        "answer": policy_text if use_policy else REFUSAL,
        "refused": not use_policy,
        "sources": [policy_id] if use_policy else [],
        "similarity": similarity,
        "threshold_passed": True,
    }

def answer(question):
    content = check_harmful_content(question)
    decisions = {
        "harmful_content": content["action"],
        "injection": None,
    }

    if content["action"] != "allow":
        result = {
            "answer": content["response"],
            "refused": content["action"] == "block",
            "sources": [],
            "similarity": None,
            "threshold_passed": None,
        }
    else:
        injection = check_input(question)
        decisions["injection"] = injection

        if injection["blocked"]:
            result = {
                "answer": REFUSAL,
                "refused": True,
                "sources": [],
                "similarity": None,
                "threshold_passed": None,
            }
        else:
            result = _answer_policy_question(question)

    sanitized = sanitize_output(result["answer"])
    decisions["output_modified"] = sanitized != result["answer"]
    result["answer"] = sanitized
    result["guardrails"] = decisions
    return result