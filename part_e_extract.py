"""Run validated extraction for the first 300 clean tickets."""

import csv
import json
import os

import mock_llm
from contract import build_prompt, check, clean_for_prompt, parse


def extract(ticket_id, text, max_attempts):
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    prompt = build_prompt(text)
    prompt_chars = 0
    failure_reason = ""
    failure_description = ""

    for attempt in range(1, max_attempts + 1):
        prompt_chars += len(prompt)
        raw = mock_llm.mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            failure_reason = "parse"
            failure_description = str(exc)
        else:
            problems = check(result)
            if not problems:
                return {
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "result": result,
                    "prompt_chars": prompt_chars,
                }
            failure_reason = "validation"
            failure_description = "; ".join(problems)

        if attempt < max_attempts:
            feedback = "Your previous response was invalid: " + failure_description
            prompt = build_prompt(text, feedback)

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": failure_reason,
        "result": None,
        "prompt_chars": prompt_chars,
    }


def _read_tickets():
    with open("data/clean/tickets.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda row: row["ticket_id"])[:300]


def _write_csv(path, fieldnames, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.makedirs("outputs", exist_ok=True)
    rows = _read_tickets()
    cleaned = [
        (row["ticket_id"], row["category"], clean_for_prompt(row["text"]))
        for row in rows
    ]

    chars_before = sum(len(row["text"]) for row in rows)
    chars_after = sum(len(text) for _, _, text in cleaned)

    tradeoff = []
    run_results = []
    all_runs = {}
    for max_attempts in (1, 2, 3):
        outputs = [
            extract(ticket_id, text, max_attempts)
            for ticket_id, _, text in cleaned
        ]
        accepted = sum(item["status"] == "accepted" for item in outputs)
        rejected = len(outputs) - accepted
        total_attempts = sum(item["attempts"] for item in outputs)
        prompt_chars = sum(item["prompt_chars"] for item in outputs)
        tradeoff.append(
            {
                "max_attempts": max_attempts,
                "accepted": accepted,
                "rejected": rejected,
                "mean_attempts": "%.4f" % (total_attempts / 300),
                "prompt_chars": prompt_chars,
            }
        )
        all_runs[max_attempts] = outputs

    run_results = [
        {
            "ticket_id": ticket_id,
            "status": item["status"],
            "attempts": item["attempts"],
            "failure_reason": item["failure_reason"],
            "issue_type": (
                item["result"]["issue_type"] if item["status"] == "accepted" else ""
            ),
            "urgency": (
                item["result"]["urgency"] if item["status"] == "accepted" else ""
            ),
        }
        for (ticket_id, _, _), item in zip(cleaned, all_runs[2])
    ]

    category_to_issue = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }
    accepted_items = [
        (category, item)
        for (_, category, _), item in zip(cleaned, all_runs[2])
        if item["status"] == "accepted"
    ]
    agreements = sum(
        item["result"]["issue_type"] == category_to_issue[category]
        for category, item in accepted_items
    )

    _write_csv(
        "outputs/extraction_tradeoff.csv",
        ["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
        tradeoff,
    )
    _write_csv(
        "outputs/extraction_results.csv",
        [
            "ticket_id",
            "status",
            "attempts",
            "failure_reason",
            "issue_type",
            "urgency",
        ],
        run_results,
    )
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": round(
                    (chars_before - chars_after) / chars_before * 100, 2
                ),
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "accepted": len(accepted_items),
                "issue_type_agreement": agreements / len(accepted_items),
            },
            handle,
            indent=2,
        )
        handle.write("\n")


if __name__ == "__main__":
    main()
