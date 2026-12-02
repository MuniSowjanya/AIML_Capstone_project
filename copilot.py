"""Retention support-brief generation for the top 15 retention priorities."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

from part_b import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from part_d import PolicyIndex

ROOT = Path(__file__).resolve().parent
DB_FILE = ROOT / "data" / "tataplay.db"
OUTPUT_DIR = ROOT / "outputs"
CUTOFF = pd.Timestamp("2026-03-31")
WINDOW_START = CUTOFF - pd.DateOffset(months=6)


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def build_subscriber_feature_row(subscriber_id: str) -> dict:
    """Build one complete as-of model feature row from the SQLite database."""
    with sqlite3.connect(DB_FILE) as connection:
        subscriber = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            connection,
            params=(subscriber_id,),
        )
        recharges = pd.read_sql_query(
            "SELECT subscriber_id, recharge_date, status FROM recharges "
            "WHERE subscriber_id = ?",
            connection,
            params=(subscriber_id,),
        )
    if len(subscriber) != 1:
        raise ValueError(f"Subscriber {subscriber_id} was not found in SQLite.")

    row = subscriber.iloc[0].to_dict()
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="raise")
    window = recharges.loc[
        recharges["recharge_date"].between(WINDOW_START, CUTOFF, inclusive="both")
    ]
    row["n_success_6m"] = int(window["status"].eq("success").sum())
    row["n_failed_6m"] = int(window["status"].eq("failed").sum())
    successful = window.loc[window["status"].eq("success")]
    if successful.empty:
        row["recency_days"] = np.nan
    else:
        row["recency_days"] = float(
            (CUTOFF - successful["recharge_date"].max()).days
        )
    for key, value in list(row.items()):
        if pd.isna(value):
            row[key] = np.nan
    return row


def build_brief(subscriber_id: str) -> dict:
    """Return a validated retention brief for one subscriber."""
    from llm_client import call_llm
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    priority_row = priority.loc[priority["subscriber_id"].eq(subscriber_id)]
    if len(priority_row) != 1:
        raise ValueError(f"{subscriber_id} is not in retention_priority.csv.")
    csv_probability = float(priority_row.iloc[0]["churn_probability"])

    feature_row = build_subscriber_feature_row(subscriber_id)
    feature_names = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    features = pd.DataFrame([{name: feature_row[name] for name in feature_names}])
    model = joblib.load(OUTPUT_DIR / "churn_model.joblib")
    score = float(model.predict_proba(features)[0, 1])
    if round(score, 4) != round(csv_probability, 4):
        raise AssertionError(
            f"Churn score mismatch for {subscriber_id}: model={score:.4f}, CSV={csv_probability:.4f}"
        )
    if score >= 0.40:
        risk_band = "High"
    elif score >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    tenure_months = int(feature_row["tenure_months"])
    n_failed = int(feature_row["n_failed_6m"])
    segment = pd.read_csv(OUTPUT_DIR / "segments.csv")
    segment_row = segment.loc[segment["subscriber_id"].eq(subscriber_id)]
    segment_name = (
        str(segment_row.iloc[0]["segment_name"]) if len(segment_row) == 1 else "Unknown"
    )
    facts = (
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}"
    )

    index = PolicyIndex(400, 60)
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    hits = index.retrieve(query, k=3)
    policy_context = "\n".join(
        f"[{hit['source']}]\n{hit['text']}" for hit in hits
    )

    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "RETENTION BRIEF. Return JSON only and use policy context only. "
            "{format_instructions}",
        ),
        (
            "user",
            "FACTS:\n{facts}\n\nPOLICY CONTEXT:\n{policy_context}",
        ),
    ]).partial(format_instructions=parser.get_format_instructions())

    valid_sources = {
        path.name for path in (ROOT / "data" / "policies").glob("*.txt")
    }
    prior_raw = ""
    validation_error = ""
    for attempt in range(1, 3):
        value = prompt.invoke({
            "facts": facts,
            "policy_context": policy_context,
        })
        messages = []
        for message in value.to_messages():
            role = "system" if message.type == "system" else "user"
            messages.append({"role": role, "content": str(message.content)})
        if attempt > 1:
            messages.extend([
                {"role": "assistant", "content": prior_raw},
                {
                    "role": "user",
                    "content": "VALIDATION ERROR: " + validation_error,
                },
            ])
        raw = call_llm(messages, temperature=0.0, max_tokens=300)
        prior_raw = raw
        try:
            brief = parser.parse(raw)
            if brief.subscriber_id != subscriber_id or brief.risk_band != risk_band:
                raise ValueError("subscriber_id or risk_band does not match facts")
            if brief.policy_source not in valid_sources:
                raise ValueError("policy_source is not an actual policy filename")
            return {
                "facts": {
                    "subscriber_id": subscriber_id,
                    "risk_band": risk_band,
                    "tenure_months": tenure_months,
                    "failed_recharges_6m": n_failed,
                    "segment": segment_name,
                },
                "validated": brief.model_dump(),
            }
        except Exception as exc:
            validation_error = str(exc)
            if attempt == 1:
                continue
    raise RuntimeError(f"Could not validate retention brief for {subscriber_id}")


def run_copilot() -> None:
    """Generate one JSONL retention brief for each top-15 subscriber."""
    from part_d import reset_mock_for_prompt

    if not (OUTPUT_DIR / "retention_priority.csv").exists():
        raise RuntimeError("Missing outputs/retention_priority.csv.")
    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    top15 = priority.head(15)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reset_mock_for_prompt()
    briefs = []
    with (OUTPUT_DIR / "retention_briefs.jsonl").open("w", encoding="utf-8") as handle:
        for subscriber_id in top15["subscriber_id"]:
            result = build_brief(subscriber_id)
            briefs.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    by_risk = Counter(item["validated"]["risk_band"] for item in briefs)
    by_action = Counter(
        (item["validated"]["risk_band"], item["validated"]["recommended_action"])
        for item in briefs
    )
    print(f"Retention briefs by risk: {dict(by_risk)}")
    print(f"Retention briefs by risk/action: {dict(by_action)}")


def main() -> None:
    from llm_client import require_mock
    require_mock()
    run_copilot()


if __name__ == "__main__":
    main()
