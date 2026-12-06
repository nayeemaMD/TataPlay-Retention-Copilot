import json
import sqlite3
import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.features import (
    build_feature_frame,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    CUTOFF_DATE,
)
from scripts.rag import (
    load_policy_documents,
    build_collection,
    retrieve,
)
from llm_client import call_llm
import mock_llm


PRIORITY_FILE = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_FILE = ROOT / "outputs" / "segments.csv"
MODEL_FILE = ROOT / "outputs" / "churn_model.joblib"
DATABASE_FILE = ROOT / "data" / "tataplay.db"
OUTPUT_FILE = ROOT / "outputs" / "retention_briefs.jsonl"

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
POLICY_SOURCE = "retention_offers_policy.txt"


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def get_sqlite_facts(subscriber_ids):
    """Read tenure and failed recharges from SQLite."""

    placeholders = ",".join("?" for _ in subscriber_ids)

    query = f"""
        SELECT
            s.subscriber_id,
            s.tenure_months,
            SUM(
                CASE
                    WHEN LOWER(TRIM(r.status)) = 'failed'
                     AND DATE(r.recharge_date) >= DATE(?, '-6 months')
                     AND DATE(r.recharge_date) <= DATE(?)
                    THEN 1
                    ELSE 0
                END
            ) AS failed_recharges_6m
        FROM subscribers s
        LEFT JOIN recharges r
            ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id IN ({placeholders})
        GROUP BY s.subscriber_id, s.tenure_months
    """

    with sqlite3.connect(DATABASE_FILE) as conn:
        result = pd.read_sql_query(
            query,
            conn,
            params=[CUTOFF_DATE, CUTOFF_DATE] + list(subscriber_ids),
        )

    if len(result) != len(subscriber_ids):
        raise ValueError("Some priority subscribers are missing from SQLite.")

    if result["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate SQLite subscriber records.")

    result["tenure_months"] = (
        pd.to_numeric(result["tenure_months"], errors="raise")
        .astype(int)
    )

    result["failed_recharges_6m"] = (
        result["failed_recharges_6m"]
        .fillna(0)
        .astype(int)
    )

    return result


def get_risk_band(probability):
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def generate_brief(facts, policy_matches):
    """Generate and validate one policy-grounded retention brief."""

    sources = sorted({
        match["source"] for match in policy_matches
    })

    if POLICY_SOURCE not in sources:
        raise ValueError(
            "The required retention policy was not retrieved."
        )

    context = "\n\n".join(
        f"[{match['source']}]\n{match['text']}"
        for match in policy_matches
    )

    user_prompt = f"""FACTS:
subscriber_id: {facts['subscriber_id']}
risk_band: {facts['risk_band']}
tenure_months: {int(facts['tenure_months'])}
failed_recharges_6m: {int(facts['failed_recharges_6m'])}
segment: {facts['segment_name']}

POLICY CONTEXT:
{context}
"""

    system_prompt = """
RETENTION BRIEF

You are a customer retention assistant.

Use only the supplied customer facts and retrieved policy context.
Follow the policy priority rules exactly.
Do not invent offers or policy sources.
Return only valid JSON with exactly these fields:
subscriber_id, risk_band, recommended_action, policy_source.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for attempt in range(1, 4):
        try:
            content = call_llm(messages)
            data = json.loads(content)

            brief = RetentionBrief(**data)

            if brief.subscriber_id != facts["subscriber_id"]:
                raise ValueError("Subscriber ID mismatch.")

            if brief.risk_band != facts["risk_band"]:
                raise ValueError("Risk band mismatch.")

            if brief.policy_source not in sources:
                raise ValueError("Policy source was not retrieved.")

            if brief.policy_source != POLICY_SOURCE:
                raise ValueError("Unexpected policy source.")

            if not brief.recommended_action.strip():
                raise ValueError("Recommended action is empty.")

            return brief, attempt

        except (json.JSONDecodeError, ValidationError, ValueError) as error:
            print(
                f"Validation failed for {facts['subscriber_id']} "
                f"on attempt {attempt}: {error}"
            )

            messages.extend([
                {"role": "assistant", "content": content if 'content' in locals() else ""},
                {
                    "role": "user",
                    "content": (
                        user_prompt
                        + "\nVALIDATION ERROR: "
                        + str(error)
                        + "\nReturn corrected JSON using the same facts "
                          "and policy context."
                    ),
                },
            ])

    raise RuntimeError(
        f"Could not generate a valid brief for {facts['subscriber_id']}."
    )


def main():
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. "
            "Existing output will not be overwritten."
        )

    print("1. Loading priority subscribers...")
    priority = pd.read_csv(PRIORITY_FILE)

    if len(priority) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(priority)}."
        )

    if priority["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate priority subscriber IDs.")

    subscriber_ids = priority["subscriber_id"].astype(str).tolist()

    print("2. Rebuilding the shared model features...")
    feature_frame = build_feature_frame()

    model = joblib.load(MODEL_FILE)

    model_input = (
        feature_frame.set_index("subscriber_id")
        .loc[subscriber_ids, FEATURE_COLUMNS]
        .replace({None: np.nan})
    )

    probabilities = model.predict_proba(model_input)[:, 1]

    probability_check = pd.DataFrame({
        "subscriber_id": subscriber_ids,
        "saved_probability": priority["churn_probability"].to_numpy(),
        "recalculated_probability": probabilities,
    })

    max_difference = (
        probability_check["saved_probability"]
        - probability_check["recalculated_probability"]
    ).abs().max()

    print("Maximum probability difference:", max_difference)

    if not np.allclose(
        probability_check["saved_probability"],
        probability_check["recalculated_probability"],
        atol=1e-4,
    ):
        raise ValueError(
            "Recalculated probabilities do not match saved predictions."
        )

    print("Probability verification: PASSED")

    print("3. Loading customer segments...")
    segments = pd.read_csv(SEGMENTS_FILE)

    if segments["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate segment subscriber IDs.")

    segment_map = segments.set_index("subscriber_id")["segment_name"]

    print("4. Reading customer facts from SQLite...")
    sql_facts = get_sqlite_facts(subscriber_ids)
    sql_facts = sql_facts.set_index("subscriber_id")

    print("5. Building the policy retrieval collection...")
    documents = load_policy_documents()
    client, collection = build_collection(documents, size=400, overlap=60)

    mock_llm.reset()

    results = []

    print("6. Generating retention briefs...\n")

    for subscriber_id, probability in zip(
        subscriber_ids, probabilities
    ):
        risk_band = get_risk_band(float(probability))

        customer = sql_facts.loc[subscriber_id]

        segment_name = segment_map.loc[subscriber_id]

        query = (
            f"retention offer for a {risk_band} risk subscriber "
            f"with {int(customer['tenure_months'])} months tenure "
            f"and {int(customer['failed_recharges_6m'])} failed recharges"
        )

        matches = retrieve(collection, query, k=3)

        facts = {
            "subscriber_id": subscriber_id,
            "risk_band": risk_band,
            "tenure_months": int(customer["tenure_months"]),
            "failed_recharges_6m": int(
                customer["failed_recharges_6m"]
            ),
            "segment_name": segment_name,
        }

        brief, attempts = generate_brief(facts, matches)

        record = {
            **facts,
            "churn_probability": round(float(probability), 6),
            "retrieved_sources": sorted({
                match["source"] for match in matches
            }),
            "top_similarity": round(
                float(matches[0]["similarity"]), 6
            ),
            "attempts": attempts,
            "brief": brief.model_dump(),
        }

        results.append(record)

        print(
            f"{subscriber_id}: {risk_band} | "
            f"{brief.recommended_action} | "
            f"Source: {brief.policy_source}"
        )

    if len(results) != 15:
        raise ValueError("Expected exactly 15 generated briefs.")

    if len({
        row["subscriber_id"] for row in results
    }) != 15:
        raise ValueError("Duplicate generated brief IDs.")

    if any(
        row["brief"]["policy_source"] != POLICY_SOURCE
        for row in results
    ):
        raise ValueError("A brief contains an invalid policy source.")

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        for record in results:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    summary = pd.DataFrame([
        {
            "subscriber_id": row["subscriber_id"],
            "risk_band": row["risk_band"],
            "recommended_action": row["brief"]["recommended_action"],
            "policy_source": row["brief"]["policy_source"],
        }
        for row in results
    ])

    print("\n" + "=" * 55)
    print("RETENTION COPILOT RESULTS")
    print("=" * 55)
    print("\nRisk distribution:")
    print(summary["risk_band"].value_counts())

    print("\nRecommended actions:")
    print(summary["recommended_action"].value_counts())

    print("\nValid briefs:", len(results))
    print("Mock API calls:", mock_llm._state["calls"])
    print("Saved:", OUTPUT_FILE)
    print("\nD5 COPILOT COMPLETED")


if __name__ == "__main__":
    main()
