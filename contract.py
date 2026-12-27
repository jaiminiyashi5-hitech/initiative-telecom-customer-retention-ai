"""Extraction contract and prompt/checking helpers."""

import json


CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "one sentence",
    },
    "customer_name": {
        "type": ["string", "null"],
    },
    "product": {
        "type": ["string", "null"],
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {
        "type": "boolean",
    },
    "amount_inr": {
        "type": ["number", "null"],
    },
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = [
        "Write only valid JSON following this contract",
        json.dumps(CONTRACT, indent=2),
    ]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError, UnicodeDecodeError) as exc:
        raise ValueError("raw response is not valid JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("JSON response is not an object")
    return result


def _matches_type(value, type_name):
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "null":
        return value is None
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    if not isinstance(result, dict):
        return ["result is not an object"]

    problems = []
    for key in CONTRACT:
        if key not in result:
            problems.append("missing key: " + key)
            continue

        spec = CONTRACT[key]
        type_names = spec["type"]
        if isinstance(type_names, str):
            type_names = [type_names]
        value = result[key]
        if not any(_matches_type(value, type_name) for type_name in type_names):
            problems.append("wrong type: " + key)
            continue

        allowed = spec.get("allowed")
        if allowed is not None and value not in allowed:
            problems.append("value outside allowed set: " + key)

    for key in result:
        if key not in CONTRACT:
            problems.append("unexpected key: " + key)
    return problems
