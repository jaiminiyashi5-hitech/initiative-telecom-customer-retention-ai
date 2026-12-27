"""Audit, clean and validate the Part A subscriber data."""

from collections import Counter
import hashlib
import json
import os
import random

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import write_validation_report


SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]

MISSING_MARKERS = {"", "NA", "null", "None"}


def _collapse_whitespace(frame):
    return frame.apply(
        lambda column: column.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )


def _is_missing(value):
    return value is None or (isinstance(value, str) and value in MISSING_MARKERS)


def _missing_mask(series):
    return series.map(_is_missing)


def _parse_date(series):
    parsed = pd.to_datetime(series, errors="coerce")
    invalid = parsed.isna()
    return parsed.dt.strftime("%Y-%m-%d").fillna(""), invalid


def _write_csv(frame, path, columns=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if columns is not None:
        frame = frame[columns]
    frame.to_csv(path, index=False)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_subscribers(raw, plans):
    frame = _collapse_whitespace(raw.copy())
    missing = frame.apply(lambda column: column.map(_is_missing))
    valid_plan_ids = set(plans["plan_id"])

    exact_dropped = int(frame.duplicated(keep="first").sum())
    deduplicated = frame.drop_duplicates(keep="first")
    stale_dropped = int(deduplicated.duplicated("subscriber_id", keep="first").sum())

    tenure = pd.to_numeric(frame["tenure_months"], errors="coerce")
    charges = pd.to_numeric(frame["monthly_charges_inr"], errors="coerce")
    total_billed = pd.to_numeric(frame["total_billed_inr"], errors="coerce")
    valid_tenure = tenure.between(1, 72)
    positive_charges = charges > 0
    mismatch = (
        valid_tenure
        & positive_charges
        & (total_billed != tenure * charges)
    )

    checks = [
        ("rows", len(frame)),
        ("exact_duplicate_rows", exact_dropped),
        ("key_duplicate_rows_after_exact", stale_dropped),
        ("missing_tenure_months", int(missing["tenure_months"].sum())),
        (
            "missing_monthly_charges_inr",
            int(missing["monthly_charges_inr"].sum()),
        ),
        (
            "missing_support_calls_30d",
            int(missing["support_calls_30d"].sum()),
        ),
        ("missing_plan_id", int(missing["plan_id"].sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        (
            "tenure_out_of_range",
            int((tenure.notna() & ~valid_tenure).sum()),
        ),
        (
            "monthly_charges_not_positive",
            int((charges.notna() & ~positive_charges).sum()),
        ),
        ("billing_total_mismatch", int(mismatch.sum())),
        (
            "unparseable_signup_date",
            int(pd.to_datetime(frame["signup_date"], errors="coerce").isna().sum()),
        ),
        (
            "unknown_plan_id",
            int(
                (
                    ~missing["plan_id"]
                    & ~frame["plan_id"].isin(valid_plan_ids)
                ).sum()
            ),
        ),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


def _select_subscriber_rows(frame):
    frame = frame.copy()
    frame["_file_position"] = range(len(frame))
    frame = frame.drop_duplicates(keep="first")
    frame = frame.sort_values(
        ["subscriber_id", "last_updated", "_file_position"],
        ascending=[True, False, False],
        kind="mergesort",
    )
    frame = frame.drop_duplicates("subscriber_id", keep="first")
    frame = frame.drop(columns="_file_position")
    return frame


def clean_subscribers(raw, plans):
    frame = _collapse_whitespace(raw.copy())
    for column in frame.columns:
        if column != "cancellation_reason":
            frame[column] = frame[column].where(~frame[column].map(_is_missing), None)
        else:
            frame[column] = frame[column].where(
                frame[column].map(
                    lambda value: value == "" or value not in MISSING_MARKERS
                ),
                None,
            )

    frame["name"] = frame["name"].str.title()
    frame["city"] = frame["city"].str.title()
    frame["phone"] = frame["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    frame["contract"] = (
        frame["contract"].str.lower().str.replace(" ", "-", regex=False)
    )
    frame["contract"] = frame["contract"].replace(
        "mnth-to-month", "month-to-month"
    )

    exact_duplicates = int(frame.duplicated(keep="first").sum())
    frame = frame.drop_duplicates(keep="first")
    stale_duplicates = int(frame.duplicated("subscriber_id", keep="first").sum())
    selected = _select_subscriber_rows(frame)

    plan_missing = selected["plan_id"].isna()
    unknown_plan = ~plan_missing & ~selected["plan_id"].isin(set(plans["plan_id"]))
    rejected = []
    for subscriber_id in selected.loc[plan_missing, "subscriber_id"]:
        rejected.append(
            {"entity": "subscriber", "record_id": subscriber_id, "reason": "missing_plan_id"}
        )
    for subscriber_id in selected.loc[unknown_plan, "subscriber_id"]:
        rejected.append(
            {"entity": "subscriber", "record_id": subscriber_id, "reason": "unknown_plan_id"}
        )

    selected = selected.loc[~(plan_missing | unknown_plan)].copy()
    selected["_file_position"] = range(len(selected))

    raw_tenure_missing = selected["tenure_months"].isna()
    raw_charges_missing = selected["monthly_charges_inr"].isna()
    raw_support_missing = selected["support_calls_30d"].isna()

    selected["tenure_months"] = pd.to_numeric(
        selected["tenure_months"], errors="coerce"
    )
    selected["monthly_charges_inr"] = pd.to_numeric(
        selected["monthly_charges_inr"], errors="coerce"
    )
    selected["support_calls_30d"] = pd.to_numeric(
        selected["support_calls_30d"], errors="coerce"
    )

    invalid_tenure = selected["tenure_months"].notna() & ~selected[
        "tenure_months"
    ].between(1, 72)
    invalid_charges = selected["monthly_charges_inr"].notna() & (
        selected["monthly_charges_inr"] <= 0
    )
    selected.loc[invalid_tenure, "tenure_months"] = None
    selected.loc[invalid_charges, "monthly_charges_inr"] = None

    selected["tenure_months_imputed"] = raw_tenure_missing | invalid_tenure
    selected["monthly_charges_inr_imputed"] = (
        raw_charges_missing | invalid_charges
    )
    selected["support_calls_30d_imputed"] = raw_support_missing

    selected["tenure_months"] = selected["tenure_months"].fillna(
        selected["tenure_months"].median()
    )
    selected["support_calls_30d"] = selected["support_calls_30d"].fillna(
        selected["support_calls_30d"].median()
    )
    plan_medians = selected.groupby("plan_id")["monthly_charges_inr"].transform(
        "median"
    )
    selected["monthly_charges_inr"] = selected[
        "monthly_charges_inr"
    ].fillna(plan_medians)

    selected["signup_date"], selected["signup_date_invalid"] = _parse_date(
        selected["signup_date"]
    )

    selected["total_billed_inr"] = pd.to_numeric(
        selected["total_billed_inr"], errors="coerce"
    )
    selected["billing_mismatch"] = (
        ~selected["tenure_months_imputed"]
        & ~selected["monthly_charges_inr_imputed"]
        & (
            selected["total_billed_inr"]
            != selected["tenure_months"] * selected["monthly_charges_inr"]
        )
    )

    selected["tenure_months"] = selected["tenure_months"].astype(int)
    selected["support_calls_30d"] = selected["support_calls_30d"].astype(int)
    selected["retention_offer_declined"] = selected[
        "retention_offer_declined"
    ].astype(int)
    selected["churned"] = selected["churned"].astype(int)
    selected = selected.sort_values("subscriber_id", kind="mergesort").reset_index(
        drop=True
    )

    selected = selected[SUBSCRIBER_COLUMNS]
    metrics = {
        "exact_duplicates_dropped": exact_duplicates,
        "stale_key_duplicates_dropped": stale_duplicates,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(selected["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(
            selected["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            selected["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(selected["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(
            selected["signup_date_invalid"].sum()
        ),
    }
    return selected, rejected, metrics


def _clean_tickets(clean_subscribers):
    fetched, _ = fetch_all(
        MockTicketAPI(), per_page=50, sleep=lambda seconds: None
    )
    frame = pd.DataFrame(fetched)
    valid_ids = set(clean_subscribers["subscriber_id"])
    orphan = ~frame["subscriber_id"].isin(valid_ids)
    rejected = [
        {
            "entity": "ticket",
            "record_id": ticket_id,
            "reason": "orphan_subscriber",
        }
        for ticket_id in frame.loc[orphan, "ticket_id"]
    ]
    frame = frame.loc[~orphan].copy()
    frame["created_at"] = pd.to_datetime(
        frame["created_at"], errors="coerce"
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    frame = frame.sort_values("ticket_id", kind="mergesort")
    frame = frame[TICKET_COLUMNS]
    return frame, rejected


def _clean_usage(clean_subscribers):
    usage = pd.read_csv(
        "data/monthly_usage.csv", dtype=str, keep_default_na=False
    )
    valid_ids = set(clean_subscribers["subscriber_id"])
    orphan = ~usage["subscriber_id"].isin(valid_ids)
    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": f"{subscriber_id}|{month}",
            "reason": "orphan_subscriber",
        }
        for subscriber_id, month in usage.loc[
            orphan, ["subscriber_id", "month"]
        ].itertuples(index=False, name=None)
    ]
    usage = usage.loc[~orphan].copy()
    return usage, rejected


def _imputation_experiment(raw, clean):
    valid = _select_subscriber_rows(_collapse_whitespace(raw.copy()))
    valid["monthly_charges_inr"] = pd.to_numeric(
        valid["monthly_charges_inr"], errors="coerce"
    )
    valid = valid.loc[
        valid["monthly_charges_inr"].notna()
        & (valid["monthly_charges_inr"] > 0)
    ]
    valid = valid.loc[valid["subscriber_id"].isin(clean["subscriber_id"])]
    values = valid["monthly_charges_inr"].astype(float).reset_index(drop=True)
    plans = valid["plan_id"].reset_index(drop=True)
    masked = random.Random(7).sample(range(len(values)), 200)
    masked_set = set(masked)
    remaining = [i for i in range(len(values)) if i not in masked_set]
    observed = values.iloc[remaining]
    observed_plans = plans.iloc[remaining]
    actual = values.iloc[masked]

    strategies = {
        "global_mean": pd.Series(observed.mean(), index=masked),
        "global_median": pd.Series(observed.median(), index=masked),
    }
    plan_medians = (
        pd.DataFrame({"plan_id": observed_plans, "value": observed})
        .groupby("plan_id")["value"]
        .median()
    )
    strategies["plan_median"] = pd.Series(
        [plan_medians[plans.iloc[index]] for index in masked], index=masked
    )

    rows = []
    for strategy, predicted in strategies.items():
        rows.append(
            {
                "strategy": strategy,
                "mae_inr": float((actual - predicted).abs().mean()),
            }
        )
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    raw = pd.read_csv(
        "data/raw_subscribers.csv", dtype=str, keep_default_na=False
    )
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)

    audit = audit_subscribers(raw, plans)
    _write_csv(audit, "outputs/audit_report.csv")

    clean_run1, _, _ = clean_subscribers(raw, plans)
    _write_csv(clean_run1, "data/clean/subscribers.csv", SUBSCRIBER_COLUMNS)
    sha256_run1 = _sha256("data/clean/subscribers.csv")

    clean, subscriber_rejections, metrics = clean_subscribers(raw, plans)
    _write_csv(clean, "data/clean/subscribers.csv", SUBSCRIBER_COLUMNS)
    sha256_run2 = _sha256("data/clean/subscribers.csv")

    write_validation_report(raw, clean)

    tickets, ticket_rejections = _clean_tickets(clean)
    _write_csv(tickets, "data/clean/tickets.csv", TICKET_COLUMNS)

    usage, usage_rejections = _clean_usage(clean)
    _write_csv(usage, "data/clean/monthly_usage.csv")

    rejected = subscriber_rejections + ticket_rejections + usage_rejections
    _write_csv(
        pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]),
        "outputs/rejected_rows.csv",
    )

    clean_log = {
        **metrics,
        "subscribers_out": len(clean),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(ticket_rejections),
        "rejected_usage_rows": len(usage_rejections),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as output:
        json.dump(clean_log, output, indent=2)
        output.write("\n")

    experiment = _imputation_experiment(raw, clean)
    _write_csv(experiment, "outputs/imputation_experiment.csv")


if __name__ == "__main__":
    main()
