import os
import sqlite3

import pandas as pd


DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_tables(con):
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    subscribers = pd.read_csv("data/clean/subscribers.csv")
    subscriber_columns = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d",
        "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned",
    ]
    subscribers = subscribers[subscriber_columns].copy()
    subscribers["autopay"] = subscribers["autopay"].map({"Yes": 1, "No": 0})
    subscribers.to_sql("subscribers", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)


def test_insert(con, test, sql, params):
    con.execute("SAVEPOINT constraint_test")
    try:
        con.execute(sql, params)
    except sqlite3.IntegrityError as exc:
        con.execute("ROLLBACK TO constraint_test")
        con.execute("RELEASE constraint_test")
        return {"test": test, "raised": True, "message": str(exc)}
    else:
        con.execute("ROLLBACK TO constraint_test")
        con.execute("RELEASE constraint_test")
        return {"test": test, "raised": False, "message": ""}


def run_constraint_tests(con):
    existing_phone = con.execute(
        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
    ).fetchone()[0]
    base_subscriber = (
        "S9999", "Test User", "9999999998", "Delhi", "P01",
        "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0,
    )
    tests = []

    tests.append(test_insert(
        con, "fk_unknown_plan",
        """INSERT INTO subscribers
           (subscriber_id,name,phone,city,plan_id,contract,tenure_months,
            monthly_charges_inr,support_calls_30d,autopay,signup_date,
            cancellation_reason,retention_offer_declined,churned)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("S9999", "Test User", "9999999998", "Delhi", "P99",
         "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
    ))
    tests.append(test_insert(
        con, "pk_duplicate",
        """INSERT INTO subscribers
           (subscriber_id,name,phone,city,plan_id,contract,tenure_months,
            monthly_charges_inr,support_calls_30d,autopay,signup_date,
            cancellation_reason,retention_offer_declined,churned)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("S0001", "Test User", "9999999997", "Delhi", "P01",
         "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
    ))
    tests.append(test_insert(
        con, "unique_phone",
        """INSERT INTO subscribers
           (subscriber_id,name,phone,city,plan_id,contract,tenure_months,
            monthly_charges_inr,support_calls_30d,autopay,signup_date,
            cancellation_reason,retention_offer_declined,churned)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("S9998", "Test User", existing_phone, "Delhi", "P01",
         "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
    ))
    tests.append(test_insert(
        con, "not_null_name",
        """INSERT INTO subscribers
           (subscriber_id,name,phone,city,plan_id,contract,tenure_months,
            monthly_charges_inr,support_calls_30d,autopay,signup_date,
            cancellation_reason,retention_offer_declined,churned)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("S9997", None, "9999999996", "Delhi", "P01",
         "month-to-month", 12, 299.0, 0, 0, None, None, 0, 0),
    ))
    tests.append(test_insert(
        con, "fk_unknown_subscriber",
        """INSERT INTO tickets
           (ticket_id,subscriber_id,created_at,category,channel,priority,city,
            agent_id,resolution_hours,text)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        ("T9999", "S9999", "2026-10-31T10:00:00", "billing", "app",
         "Low", "Delhi", "A01", 10.0, "Test"),
    ))

    con.execute("SAVEPOINT defaults_test")
    con.execute(
        """INSERT INTO subscribers
           (subscriber_id,name,phone,city,plan_id,contract,tenure_months,
            monthly_charges_inr,autopay,signup_date,cancellation_reason,
            retention_offer_declined,churned)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("S9996", "Default User", "9999999995", "Delhi", "P01",
         "month-to-month", 12, 299.0, 0, None, None, 0, 0),
    )
    country, support_calls = con.execute(
        """SELECT country,support_calls_30d FROM subscribers
           WHERE subscriber_id='S9996'"""
    ).fetchone()
    con.execute("ROLLBACK TO defaults_test")
    con.execute("RELEASE defaults_test")
    tests.append({
        "test": "defaults",
        "raised": False,
        "message": "country=%s;support_calls_30d=%s" % (
            country, support_calls
        ),
    })
    return tests


def write_counts(con):
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    rows = [
        {"table": table, "rows": con.execute(
            "SELECT COUNT(*) FROM %s" % table
        ).fetchone()[0]}
        for table in tables
    ]
    pd.DataFrame(rows).to_csv("outputs/db_counts.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = connect()
    try:
        with open(SCHEMA_PATH, encoding="utf-8") as schema_file:
            con.executescript(schema_file.read())
        load_tables(con)
        con.commit()
        write_counts(con)
        tests = run_constraint_tests(con)
        pd.DataFrame(tests).to_csv(
            "outputs/constraint_tests.csv", index=False
        )
        con.commit()
    finally:
        con.close()


if __name__ == "__main__":
    main()
