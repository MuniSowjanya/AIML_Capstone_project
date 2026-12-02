"""Audit, clean, store, and query the Part A data foundation."""

import re
import shutil
import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DATABASE = ROOT / "data" / "tataplay.db"
QUERIES_FILE = ROOT / "sql" / "queries.sql"
AGE_MIN = 10
AGE_MAX = 100

CITY_NAMES = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}
AUTO_RENEW_VALUES = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def audit_columns(name: str, frame: pd.DataFrame) -> None:
    report = pd.DataFrame(
        {
            "dtype": frame.dtypes.astype(str),
            "missing_count": frame.isna().sum(),
            "missing_percent": (frame.isna().mean() * 100).round(2),
        }
    )
    print(f"\n{name}: shape={frame.shape}")
    print(report.to_string())


def audit_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
    recharges = pd.read_csv(RAW_DIR / "recharges.csv")
    plans = pd.read_csv(RAW_DIR / "plans.csv")

    audit_columns("Raw subscribers", subscribers)
    audit_columns("Raw recharges", recharges)
    subscriber_ids = set(subscribers["subscriber_id"])

    print("\nRaw-data reference checks")
    print(
        "Subscribers:",
        f"rows={len(subscribers)}",
        f"exact_duplicates={subscribers.duplicated().sum()}",
        f"distinct_ids={subscribers['subscriber_id'].nunique()}",
        f"blank_age={subscribers['age'].isna().sum()}",
        f"age_outside_10_100={((pd.to_numeric(subscribers['age'], errors='coerce') < AGE_MIN) | (pd.to_numeric(subscribers['age'], errors='coerce') > AGE_MAX)).sum()}",
        f"blank_payment_mode={subscribers['payment_mode'].isna().sum()}",
        f"distinct_city_spellings={subscribers['city'].nunique()}",
        f"distinct_auto_renew_spellings={subscribers['auto_renew'].nunique()}",
        f"blank_next_cycle_recharge={subscribers['next_cycle_recharge_inr'].isna().sum()}",
    )
    amount_is_plain_number = re.compile(r"^\d+(?:\.\d+)?$")
    print(
        "Recharges:",
        f"rows={len(recharges)}",
        f"exact_duplicates={recharges.duplicated().sum()}",
        f"distinct_ids={recharges['recharge_id'].nunique()}",
        f"non_numeric_amounts={(~recharges['amount_inr'].astype(str).str.match(amount_is_plain_number)).sum()}",
        f"distinct_status_spellings={recharges['status'].nunique()}",
        f"unknown_subscriber_rows={(~recharges['subscriber_id'].isin(subscriber_ids)).sum()}",
    )
    return subscribers, recharges, plans


def clean_subscribers(subscribers: pd.DataFrame) -> pd.DataFrame:
    clean = subscribers.drop_duplicates().copy()
    clean["city"] = clean["city"].str.strip().str.lower().map(CITY_NAMES)
    if clean["city"].isna().any():
        unknown_cities = subscribers.loc[clean["city"].isna(), "city"].unique().tolist()
        raise ValueError(f"Unmapped city values: {unknown_cities}")

    auto_renew = clean["auto_renew"].astype("string").str.strip().str.lower()
    clean["auto_renew"] = auto_renew.map(AUTO_RENEW_VALUES)
    if clean["auto_renew"].isna().any():
        raise ValueError("Unexpected auto_renew value; review the raw values before mapping.")

    clean["age"] = pd.to_numeric(clean["age"], errors="coerce")
    clean.loc[~clean["age"].between(AGE_MIN, AGE_MAX), "age"] = pd.NA
    clean["payment_mode"] = clean["payment_mode"].replace(r"^\s*$", pd.NA, regex=True)
    clean["churned"] = pd.to_numeric(clean["churned"], errors="raise").astype("int64")
    return clean


def clean_recharges(
    recharges: pd.DataFrame, subscribers: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    clean = recharges.drop_duplicates().copy()
    known_ids = set(subscribers["subscriber_id"])
    clean = clean.loc[clean["subscriber_id"].isin(known_ids)].copy()

    clean["amount_inr"] = pd.to_numeric(clean["amount_inr"], errors="coerce")
    amount_missing = clean["amount_inr"].isna()
    monthly_amounts = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
    clean.loc[amount_missing, "amount_inr"] = clean.loc[
        amount_missing, "subscriber_id"
    ].map(monthly_amounts)
    if clean["amount_inr"].isna().any():
        raise ValueError("Some recharge amounts could not be rebuilt from subscriber records.")
    rebuilt_count = int(amount_missing.sum())

    clean["status"] = clean["status"].str.strip().str.lower()
    clean["recharge_date"] = pd.to_datetime(clean["recharge_date"], errors="raise")
    clean["amount_inr"] = clean["amount_inr"].astype("int64")
    return clean, rebuilt_count


def write_clean_data(
    subscribers: pd.DataFrame, recharges: pd.DataFrame, plans: pd.DataFrame
) -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    subscribers.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    recharges.to_csv(CLEAN_DIR / "recharges.csv", index=False, date_format="%Y-%m-%d")
    shutil.copyfile(RAW_DIR / "plans.csv", CLEAN_DIR / "plans.csv")
    with sqlite3.connect(DATABASE) as connection:
        subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
        recharges.to_sql("recharges", connection, if_exists="replace", index=False)
        plans.to_sql("plans", connection, if_exists="replace", index=False)


def load_queries() -> dict[str, str]:
    sql_text = QUERIES_FILE.read_text(encoding="utf-8")
    matches = re.findall(r"(?ms)^-- (Q[1-4]):[^\n]*\n(.*?);", sql_text)
    queries = {name: query.strip() + ";" for name, query in matches}
    if set(queries) != {"Q1", "Q2", "Q3", "Q4"}:
        raise ValueError("sql/queries.sql must contain exactly the Q1, Q2, Q3, and Q4 queries.")
    return queries


def run_queries() -> None:
    queries = load_queries()
    with sqlite3.connect(DATABASE) as connection:
        results = {
            name: pd.read_sql_query(query, connection, parse_dates=["recharge_date"])
            if name == "Q4"
            else pd.read_sql_query(query, connection)
            for name, query in queries.items()
        }

    print("\nQ1 - successful recharge revenue by plan")
    print(results["Q1"].to_string(index=False))
    with sqlite3.connect(DATABASE) as connection:
        groupby_check = pd.read_sql_query(
            """
            SELECT p.plan_name, SUM(r.amount_inr) AS revenue_inr
            FROM recharges AS r
            JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
            JOIN plans AS p ON p.plan_id = s.plan_id
            WHERE r.status = 'success'
            GROUP BY p.plan_name
            """,
            connection,
        )
        print("Pandas groupby cross-check:")
        pandas_check = (
            pd.read_sql_query(
                """
                SELECT p.plan_name, r.amount_inr
                FROM recharges AS r
                JOIN subscribers AS s ON s.subscriber_id = r.subscriber_id
                JOIN plans AS p ON p.plan_id = s.plan_id
                WHERE r.status = 'success'
                """,
                connection,
            )
            .groupby("plan_name", as_index=False)["amount_inr"]
            .sum()
            .rename(columns={"amount_inr": "revenue_inr"})
        )
        print(pandas_check.loc[pandas_check["plan_name"] == "Premium"].to_string(index=False))
    if not groupby_check.equals(pandas_check):
        raise AssertionError("SQLite Q1 revenue totals do not match the pandas groupby.")

    print("\nQ2 - subscribers with no successful recharge")
    print(f"Count: {len(results['Q2'])}")
    print(f"Zero-tenure count: {(results['Q2']['tenure_months'] == 0).sum()}")

    print("\nQ3 - subscribers tied for top spend by city")
    rank_counts = results["Q3"].loc[results["Q3"]["rank"] == 1].groupby("city").size()
    row_number_counts = results["Q3"].loc[results["Q3"]["row_number"] == 1].groupby("city").size()
    print("RANK() = 1:", rank_counts.sort_index().to_dict())
    print("ROW_NUMBER() = 1:", row_number_counts.sort_index().to_dict())
    print("First four Kolkata rows:")
    print(results["Q3"].loc[results["Q3"]["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\nQ4 - TP00010 successful recharge running total")
    print(results["Q4"].to_string(index=False))


def main() -> None:
    raw_subscribers, raw_recharges, plans = audit_raw_data()
    subscribers = clean_subscribers(raw_subscribers)
    recharges, rebuilt_amounts = clean_recharges(raw_recharges, subscribers)
    write_clean_data(subscribers, recharges, plans)

    print("\nCleaning results")
    print(f"Subscribers: {len(raw_subscribers)} -> {len(subscribers)}")
    print(f"Cities: {subscribers['city'].value_counts().sort_values(ascending=False).to_dict()}")
    print(f"Auto-renew counts: {subscribers['auto_renew'].value_counts().to_dict()}")
    print(f"Missing ages: {subscribers['age'].isna().sum()}")
    print(f"Missing payment modes: {subscribers['payment_mode'].isna().sum()}")
    print(f"Churned subscribers: {subscribers['churned'].sum()}")
    print(f"Recharges: {len(raw_recharges)} -> {len(recharges)}")
    print(f"Recharge amounts rebuilt from subscriber data: {rebuilt_amounts}")
    print(f"Recharge status counts: {recharges['status'].value_counts().to_dict()}")
    print(
        "Successful recharge total (INR):",
        int(recharges.loc[recharges["status"] == "success", "amount_inr"].sum()),
    )
    print(f"Clean CSVs: {CLEAN_DIR.relative_to(ROOT)}")
    print(f"SQLite database: {DATABASE.relative_to(ROOT)}")
    run_queries()


if __name__ == "__main__":
    main()
