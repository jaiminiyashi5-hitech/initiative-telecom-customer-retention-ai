"""Validate subscriber records against the Part A schema."""

from collections import Counter
import os

import pandas as pd


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000,
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20,
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"],
    },
}


def safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() in ("", "NA", "null", "None")
    return False


def validate_record(record, schema):
    violations = []
    for field, rules in schema.items():
        value = record.get(field)
        if _is_missing(value):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        kind = rules["type"]
        if kind == "int":
            converted = safe_int(value)
            if converted is None:
                violations.append((field, "type"))
                continue
        elif kind == "float":
            converted = safe_float(value)
            if converted is None:
                violations.append((field, "type"))
                continue
        elif kind == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue
            converted = value
        else:
            violations.append((field, "type"))
            continue

        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            violations.append((field, "allowed"))
    return violations


def validation_rows(records, stage, schema=SCHEMA):
    counts = Counter()
    rows_with_violation = 0
    for record in records:
        violations = validate_record(record, schema)
        if violations:
            rows_with_violation += 1
        counts.update(violations)

    rows = []
    for (field, rule), violations in sorted(counts.items()):
        rows.append(
            {
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": violations,
            }
        )
    rows.append(
        {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violation,
        }
    )
    return rows


def write_validation_report(raw_df, clean_df, output_path="outputs/validation_report.csv"):
    rows = validation_rows(raw_df.to_dict("records"), "raw")
    rows.extend(validation_rows(clean_df.to_dict("records"), "clean"))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    pd.DataFrame(
        rows, columns=["stage", "field", "rule", "violations"]
    ).to_csv(output_path, index=False)


def main():
    raw = pd.read_csv(
        "data/raw_subscribers.csv", dtype=str, keep_default_na=False
    )
    clean_path = "data/clean/subscribers.csv"
    clean = (
        pd.read_csv(clean_path, dtype=str, keep_default_na=False)
        if os.path.exists(clean_path)
        else pd.DataFrame(columns=SCHEMA)
    )
    write_validation_report(raw, clean)


if __name__ == "__main__":
    main()
