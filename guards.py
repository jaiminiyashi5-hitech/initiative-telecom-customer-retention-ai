"""Input guards and per-user/request rate limiting for Part E3."""

import csv
import os
from collections import deque


BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    """Return the first matching guard decision for *text*."""
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"

    lowered = text.lower()
    if any(keyword in lowered for keyword in BLOCKED_KEYWORDS):
        return "blocked_keyword"

    run_length = 1
    for previous, current in zip(text, text[1:]):
        if current == previous:
            run_length += 1
            if run_length >= 8:
                return "repeated_chars"
        else:
            run_length = 1
    return "allow"


class RateLimiter:
    """Enforce a fixed-window limit for one user/request stream."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_timestamps = deque()

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        while (
            self._allowed_timestamps
            and self._allowed_timestamps[0] <= cutoff
        ):
            self._allowed_timestamps.popleft()

        if len(self._allowed_timestamps) >= self.max_calls:
            return False

        self._allowed_timestamps.append(timestamp)
        return True


def _write_guard_results():
    with open("data/guard_tests.csv", newline="", encoding="utf-8") as source:
        tests = list(csv.DictReader(source))

    rows = []
    for test in tests:
        got = guard(test["text"])
        rows.append(
            {
                "test_id": test["test_id"],
                "expected": test["expected"],
                "got": got,
                "pass": got == test["expected"],
            }
        )

    with open(
        "outputs/guard_results.csv", "w", newline="", encoding="utf-8"
    ) as target:
        writer = csv.DictWriter(
            target, fieldnames=["test_id", "expected", "got", "pass"]
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_rate_limit_results():
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)

    with open(
        "outputs/rate_limit_results.csv", "w", newline="", encoding="utf-8"
    ) as target:
        writer = csv.DictWriter(
            target, fieldnames=["index", "timestamp", "allowed"]
        )
        writer.writeheader()
        for index, timestamp in enumerate(timestamps):
            writer.writerow(
                {
                    "index": index,
                    "timestamp": timestamp,
                    "allowed": limiter.allow(timestamp),
                }
            )


def main():
    os.makedirs("outputs", exist_ok=True)
    _write_guard_results()
    _write_rate_limit_results()


if __name__ == "__main__":
    main()
