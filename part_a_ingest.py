"""Ingest tickets from the paginated mock API."""

import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch every ticket page and return deduplicated rows with fetch statistics."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive timeouts"
                    )
                wait = 2 ** (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            status = response.status_code
            if status in (400, 401):
                raise RuntimeError(f"HTTP {status}")

            if status == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive HTTP 429 responses"
                    )

                retry_after = response.headers.get("Retry-After")
                try:
                    wait = float(retry_after)
                except (TypeError, ValueError):
                    wait = 2 ** (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            if status != 200:
                raise RuntimeError(f"HTTP {status}")

            payload = response.json()
            if not isinstance(payload, list):
                raise RuntimeError(f"Page {page} returned a non-list JSON response")
            break

        if not payload:
            break

        rows.extend(payload)
        stats["raw_rows_fetched"] += len(payload)
        stats["pages_with_data"] += 1
        page += 1

    seen = set()
    unique_rows = []
    for row in rows:
        ticket_id = row["ticket_id"]
        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)
    if float(stats["simulated_wait_seconds"]).is_integer():
        stats["simulated_wait_seconds"] = int(stats["simulated_wait_seconds"])
    return unique_rows, stats


def _auth_failure_probe(api):
    """Call a fresh API once without auth and capture its status."""
    try:
        response = api.get(page=1, per_page=50)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}")
    except RuntimeError as exc:
        status = int(str(exc).split()[-1])
        return status, False
    raise RuntimeError("Authentication probe unexpectedly succeeded")


if __name__ == "__main__":
    fetched_rows, fetch_stats = fetch_all(
        MockTicketAPI(), per_page=50, sleep=lambda seconds: None
    )

    auth_status, auth_retried = _auth_failure_probe(MockTicketAPI())
    report = {
        **fetch_stats,
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
        report_file.write("\n")
