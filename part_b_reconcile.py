"""SQL rounds half away from zero; pandas rounds exact halves to even."""

import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


OUTPUTS = "outputs"
DB_PATH = "data/care.db"


def read_named_query(name):
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    queries = dict(zip(parts[1::2], parts[2::2]))
    return queries[name].strip().rstrip(";")


def compare_frames(sql_df, other_df):
    if sql_df.shape != other_df.shape:
        return False
    if list(sql_df.columns) != list(other_df.columns):
        return False
    for column in sql_df.columns:
        left = sql_df[column]
        right = other_df[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            if not np.allclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                atol=0.01 + 1e-9,
                rtol=0,
                equal_nan=True,
            ):
                return False
        elif not left.fillna("").astype(str).equals(
            right.fillna("").astype(str)
        ):
            return False
    return True


def pandas_q02(subscribers, plans):
    result = (
        subscribers.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda values: 100.0 * values.mean()),
        )
    )
    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = result["churn_rate_pct"].round(2)
    return result[["plan_id", "subscribers", "avg_charges_inr",
                   "churn_rate_pct"]]


def pandas_q03(subscribers, plans):
    counts = subscribers.groupby("plan_id").size()
    result = plans[["plan_id", "plan_name"]].copy()
    result["subscribers"] = result["plan_id"].map(counts).fillna(0).astype(int)
    return result.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(tickets.loc[
        tickets["category"] == "billing", "subscriber_id"
    ])
    router = set(tickets.loc[
        tickets["category"] == "router", "subscriber_id"
    ])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    result = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()
    result = result.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    )
    result["row_num"] = result.groupby("city").cumcount() + 1
    result["rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    result["dense_rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    result["city_avg_charges_inr"] = (
        result.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    )
    return result[result["row_num"] <= 3].sort_values(
        ["city", "row_num"]
    ).reset_index(drop=True)


def pandas_q08(usage):
    result = usage.sort_values(["subscriber_id", "month"]).copy()
    result["usage_sep_gb"] = result.groupby("subscriber_id")[
        "data_gb"
    ].shift(1)
    result["usage_3m_avg_gb"] = (
        result.groupby("subscriber_id")["data_gb"]
        .transform(lambda values: values.rolling(3, min_periods=1).mean())
    )
    result = result[result["month"] == "2026-10"].copy()
    result["usage_change_pct"] = (
        100.0 * (result["data_gb"] - result["usage_sep_gb"])
        / result["usage_sep_gb"]
    ).round(2)
    result["usage_3m_avg_gb"] = result["usage_3m_avg_gb"].round(2)
    return result[
        ["subscriber_id", "data_gb", "usage_sep_gb", "usage_change_pct",
         "usage_3m_avg_gb"]
    ].rename(columns={"data_gb": "usage_oct_gb"}).reset_index(drop=True)


def duckdb_q07(subscribers):
    return duckdb.sql(
        """WITH ranked AS (
               SELECT city, subscriber_id, monthly_charges_inr,
                      ROW_NUMBER() OVER (
                          PARTITION BY city
                          ORDER BY monthly_charges_inr DESC, subscriber_id
                      ) AS row_num,
                      RANK() OVER (
                          PARTITION BY city
                          ORDER BY monthly_charges_inr DESC
                      ) AS rnk,
                      DENSE_RANK() OVER (
                          PARTITION BY city
                          ORDER BY monthly_charges_inr DESC
                      ) AS dense_rnk,
                      AVG(monthly_charges_inr) OVER (
                          PARTITION BY city
                      ) AS city_avg_charges_inr
               FROM subscribers
           )
           SELECT city, subscriber_id, monthly_charges_inr,
                  row_num, rnk, dense_rnk,
                  ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
           FROM ranked
           WHERE row_num <= 3
           ORDER BY city, row_num"""
    ).df()


def duckdb_q08(usage):
    return duckdb.sql(
        """WITH usage_calc AS (
               SELECT subscriber_id, month, data_gb,
                      LAG(data_gb) OVER (
                          PARTITION BY subscriber_id ORDER BY month
                      ) AS usage_sep_gb,
                      AVG(data_gb) OVER (
                          PARTITION BY subscriber_id
                          ORDER BY month
                          ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                      ) AS usage_3m_avg_gb
               FROM usage
           )
           SELECT subscriber_id,
                  data_gb AS usage_oct_gb,
                  usage_sep_gb,
                  ROUND(100.0 * (data_gb - usage_sep_gb) / usage_sep_gb, 2)
                      AS usage_change_pct,
                  ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
           FROM usage_calc
           WHERE month = '2026-10'
           ORDER BY subscriber_id"""
    ).df()


def timed(call):
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def main():
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    plans = pd.read_csv("data/plans.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    try:
        sql_frames = {
            "q02_plan_summary": pd.read_sql_query(
                read_named_query("q02_plan_summary"), con
            ),
            "q03_plan_leftjoin": pd.read_sql_query(
                read_named_query("q03_plan_leftjoin"), con
            ),
            "q05_set_operations": pd.read_sql_query(
                read_named_query("q05_set_operations"), con
            ),
            "q07_top_per_city": pd.read_sql_query(
                read_named_query("q07_top_per_city"), con
            ),
            "q08_usage_trend": pd.read_sql_query(
                read_named_query("q08_usage_trend"), con
            ),
        }
        pandas_frames = {
            "q02_plan_summary": pandas_q02(subscribers, plans),
            "q03_plan_leftjoin": pandas_q03(subscribers, plans),
            "q05_set_operations": pandas_q05(tickets),
            "q07_top_per_city": pandas_q07(subscribers),
            "q08_usage_trend": pandas_q08(usage),
        }
        duckdb_q07_frame = duckdb_q07(subscribers)

        reconciliation = []
        for query, sql_df in sql_frames.items():
            other_df = pandas_frames[query]
            reconciliation.append({
                "query": query,
                "engine": "pandas",
                "rows_sql": len(sql_df),
                "rows_other": len(other_df),
                "match": compare_frames(sql_df, other_df),
            })
        reconciliation.append({
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(sql_frames["q07_top_per_city"]),
            "rows_other": len(duckdb_q07_frame),
            "match": compare_frames(
                sql_frames["q07_top_per_city"], duckdb_q07_frame
            ),
        })
        pd.DataFrame(reconciliation).to_csv(
            "%s/sql_pandas_reconciliation.csv" % OUTPUTS, index=False
        )

        q01 = read_named_query("q01_filter")
        q01_unpaged = re.sub(
            r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$",
            "",
            q01,
            flags=re.I,
        )
        unpaged_rows = len(pd.read_sql_query(q01_unpaged, con))
        with open(
            "%s/q01_unpaged_rows.txt" % OUTPUTS, "w", encoding="utf-8"
        ) as output:
            output.write(str(unpaged_rows) + "\n")

        comparisons = []
        sqlite_q07, seconds = timed(lambda: pd.read_sql_query(
            read_named_query("q07_top_per_city"), con
        ))
        comparisons.append({
            "engine": "sqlite", "query": "q07", "seconds": seconds
        })
        sqlite_q08, seconds = timed(lambda: pd.read_sql_query(
            read_named_query("q08_usage_trend"), con
        ))
        comparisons.append({
            "engine": "sqlite", "query": "q08", "seconds": seconds
        })
        _, seconds = timed(lambda: pandas_q07(subscribers))
        comparisons.append({
            "engine": "pandas", "query": "q07", "seconds": seconds
        })
        _, seconds = timed(lambda: pandas_q08(usage))
        comparisons.append({
            "engine": "pandas", "query": "q08", "seconds": seconds
        })
        _, seconds = timed(lambda: duckdb_q07(subscribers))
        comparisons.append({
            "engine": "duckdb", "query": "q07", "seconds": seconds
        })
        _, seconds = timed(lambda: duckdb_q08(usage))
        comparisons.append({
            "engine": "duckdb", "query": "q08", "seconds": seconds
        })
        pd.DataFrame(comparisons).to_csv(
            "%s/engine_comparison.csv" % OUTPUTS, index=False
        )
    finally:
        con.close()

    shutil.copyfile(
        "%s/sql_q09_features.csv" % OUTPUTS,
        "%s/subscriber_features.csv" % OUTPUTS,
    )


if __name__ == "__main__":
    main()
