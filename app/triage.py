import json

from app.local_model import generate_text


LABELS = (
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
)


def classify_ticket(text, prompt):
    filled_prompt = prompt.replace("{{ticket}}", json.dumps(text, ensure_ascii=False))
    raw_response = generate_text(filled_prompt)

    try:
        result = json.loads(raw_response, object_pairs_hook=tuple)
    except json.JSONDecodeError:
        return None

    if not isinstance(result, tuple) or len(result) != 1:
        return None

    key, category = result[0]
    if key != "category" or category not in LABELS:
        return None

    return category