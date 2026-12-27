"""Compute the Part C statistical evidence from the clean ticket data."""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _write_csv(df, path):
    df.to_csv(path, index=False)


def _closed_tickets():
    tickets = pd.read_csv("data/clean/tickets.csv")
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = pd.to_numeric(closed["resolution_hours"])
    closed["created_at"] = pd.to_datetime(closed["created_at"])
    return tickets, closed


def write_descriptives(closed):
    values = closed["resolution_hours"]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    rows = [
        ("n", len(values)),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]
    _write_csv(pd.DataFrame(rows, columns=["metric", "value"]), "outputs/descriptives.csv")


def write_outliers(closed):
    values = closed["resolution_hours"]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    rows = []
    for multiplier in (1.0, 1.5, 3.0):
        count = int((values > q3 + multiplier * iqr).sum())
        rows.append(("IQR", multiplier, count))
    z_scores = (values - values.mean()) / values.std(ddof=0)
    rows.append(("z-score", 3, int((z_scores.abs() > 3).sum())))
    _write_csv(
        pd.DataFrame(rows, columns=["method", "parameter", "count"]),
        "outputs/outliers.csv",
    )


def _city_tvd(sample, population):
    sample_shares = sample["city"].value_counts(normalize=True)
    population_shares = population["city"].value_counts(normalize=True)
    cities = population_shares.index.union(sample_shares.index)
    return 0.5 * sum(
        abs(sample_shares.get(city, 0.0) - population_shares.get(city, 0.0))
        for city in cities
    )


def write_sampling(closed):
    population_mean = closed["resolution_hours"].mean()
    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7
    )
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    rows = []
    for method, sample in (
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ):
        rows.append(
            (
                method,
                len(sample),
                abs(sample["resolution_hours"].mean() - population_mean),
                _city_tvd(sample, closed),
            )
        )
    _write_csv(
        pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]),
        "outputs/sampling.csv",
    )


def write_clt(closed):
    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array(
        [rng.choice(values, size=50, replace=True).mean() for _ in range(500)]
    )
    population_sd = values.std(ddof=0)
    theoretical_se = population_sd / np.sqrt(50)
    result = {
        "empirical_sd_of_means": float(np.std(means, ddof=1)),
        "theoretical_se": float(theoretical_se),
        "ratio": float(np.std(means, ddof=1) / theoretical_se),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(pd.Series(values).skew()),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)


def _test_result(test_id, description, statistic, df, p_value):
    return {
        "test_id": test_id,
        "description": description,
        "statistic": float(statistic),
        "df": int(df),
        "p_value": float(p_value),
        "decision": "reject_H0" if p_value < 0.05 else "fail_to_reject_H0",
    }


def write_hypothesis_tests(closed, agents):
    values = closed["resolution_hours"]
    results = []

    t1 = (values.mean() - 24) / (values.std(ddof=1) / np.sqrt(len(values)))
    df1 = len(values) - 1
    results.append(
        _test_result(
            "T1",
            "One-sample mean resolution time equals 24 hours",
            t1,
            df1,
            2 * stats.t.sf(abs(t1), df1),
        )
    )

    weekday = closed.loc[
        closed["created_at"].dt.day_of_week < 5, "resolution_hours"
    ]
    weekend = closed.loc[
        closed["created_at"].dt.day_of_week >= 5, "resolution_hours"
    ]
    standard_error = np.sqrt(
        weekday.var(ddof=1) / len(weekday) + weekend.var(ddof=1) / len(weekend)
    )
    t2 = (weekday.mean() - weekend.mean()) / standard_error
    df2 = len(weekday) + len(weekend) - 2
    results.append(
        _test_result(
            "T2",
            "Weekday and weekend mean resolution times are equal",
            t2,
            df2,
            2 * stats.t.sf(abs(t2), df2),
        )
    )

    difference = agents["hours_before"] - agents["hours_after"]
    t3 = difference.mean() / (difference.std(ddof=1) / np.sqrt(len(difference)))
    df3 = len(difference) - 1
    results.append(
        _test_result(
            "T3",
            "Mean agent hours_before minus hours_after is zero",
            t3,
            df3,
            2 * stats.t.sf(abs(t3), df3),
        )
    )

    city_groups = [
        closed.loc[closed["city"] == city, "resolution_hours"].to_numpy()
        for city in METRO_CITIES
    ]
    f4, p4 = stats.f_oneway(*city_groups)
    results.append(
        _test_result(
            "T4",
            "Mean resolution time is equal across four metro cities",
            f4,
            len(METRO_CITIES) - 1,
            p4,
        )
    )

    table = pd.crosstab(closed["city"], closed["channel"]).loc[
        METRO_CITIES
    ]
    chi5, p5, df5, _ = stats.chi2_contingency(table)
    results.append(
        _test_result(
            "T5",
            "Channel mix is independent of metro city",
            chi5,
            df5,
            p5,
        )
    )

    _write_csv(
        pd.DataFrame(results),
        "outputs/hypothesis_tests.csv",
    )


def write_confidence_intervals(closed):
    rows = []
    for city in METRO_CITIES:
        values = closed.loc[closed["city"] == city, "resolution_hours"]
        n = len(values)
        mean = values.mean()
        s = values.std(ddof=1)
        margin = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((city, n, mean, mean - margin, mean + margin))
    _write_csv(
        pd.DataFrame(
            rows, columns=["city", "n", "mean", "ci_low", "ci_high"]
        ),
        "outputs/confidence_intervals.csv",
    )


def write_error_rates(closed):
    values = closed["resolution_hours"].to_numpy()
    population_mean = values.mean()
    rows = []
    for true_mean, sample_size in ((24, 40), (28, 40), (24, 160), (28, 160)):
        shifted = values - population_mean + true_mean
        rng = np.random.default_rng(11)
        reject_count = 0
        critical = stats.t.ppf(0.975, sample_size - 1)
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            statistic = (sample.mean() - 24) / (
                sample.std(ddof=1) / np.sqrt(sample_size)
            )
            reject_count += abs(statistic) > critical
        rows.append((true_mean, sample_size, reject_count / 2000))
    _write_csv(
        pd.DataFrame(
            rows, columns=["true_mean", "sample_size", "rejection_rate"]
        ),
        "outputs/error_rates.csv",
    )


def main():
    os.makedirs("outputs", exist_ok=True)
    _, closed = _closed_tickets()
    agents = pd.read_csv("data/agents.csv")

    write_descriptives(closed)
    write_outliers(closed)
    write_sampling(closed)
    write_clt(closed)
    write_hypothesis_tests(closed, agents)
    write_confidence_intervals(closed)
    write_error_rates(closed)


if __name__ == "__main__":
    main()
