import json
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import mock_llm

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT_DIR / "outputs" / "customer_retention_actions.csv"
POLICY_DIR = ROOT_DIR / "data" / "policies"
OUTPUT_FILE = ROOT_DIR / "outputs" / "retention_briefs.csv"
ERROR_FILE = ROOT_DIR / "outputs" / "retention_brief_errors.csv"


# --------------------------------------------------
# 2. PYDANTIC RESPONSE MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# 3. LOAD POLICY DOCUMENTS
# --------------------------------------------------

def load_policies():

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    if not policy_files:
        raise FileNotFoundError("No policy documents found.")

    policy_context = "\n\n".join(
        f"[{path.name}]\n{path.read_text(encoding='utf-8')}"
        for path in policy_files
    )

    print("Policy documents loaded:", len(policy_files))

    return policy_context


# --------------------------------------------------
# 4. BUILD CUSTOMER PROMPT
# --------------------------------------------------

def build_prompt(customer, policy_context):

    prompt = f"""
subscriber_id: {customer['subscriber_id']}
risk_band: {customer['risk_band']}
tenure_months: {int(customer['tenure_months'])}
failed_recharges_6m: {int(customer['n_failed_6m'])}

POLICY CONTEXT:

{policy_context}

Generate a retention brief using only the supplied policy context.
Return valid JSON with exactly these fields:
subscriber_id, risk_band, recommended_action, policy_source.
Do not invent policy offers or policy sources.
"""

    return prompt


# --------------------------------------------------
# 5. CALL MOCK LLM AND VALIDATE RESPONSE
# --------------------------------------------------

def generate_brief(customer, policy_context):

    prompt = build_prompt(customer, policy_context)

    system_prompt = """
RETENTION BRIEF

You are a customer retention assistant.

Use the supplied customer facts and policy documents.
Return only valid JSON.
Do not invent policy details.
"""

    max_tokens = 300

    for attempt in range(1, 4):

        try:

            response = mock_llm.post(
                mock_llm.URL,
                headers={
                    "Authorization": "Bearer local-mock-key",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "mock-retention-model",
                    "messages": [
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": max_tokens
                },
                timeout=30
            )

            # Handle rate limiting
            if response.status_code == 429:
                print(f"Rate limited. Retrying attempt {attempt}...")
                continue

            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text}"
                )

            result = response.json()

            choice = result["choices"][0]
            content = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                max_tokens *= 2
                continue

            # JSON parsing
            parsed_data = json.loads(content)

            # Pydantic validation
            brief = RetentionBrief(**parsed_data)

            # Consistency checks
            if brief.subscriber_id != str(customer["subscriber_id"]):
                raise ValueError("Subscriber ID mismatch.")

            if brief.risk_band != customer["risk_band"]:
                raise ValueError("Risk band mismatch.")

            return brief

        except (json.JSONDecodeError, ValidationError, ValueError) as error:

            print(f"Validation failed on attempt {attempt}: {error}")

        except Exception as error:

            print(f"Request failed on attempt {attempt}: {error}")

    raise RuntimeError(
        "Unable to generate a valid retention brief after 3 attempts."
    )


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Loading customer records...")

    customers = pd.read_csv(INPUT_FILE)

    policy_context = load_policies()

    results = []
    errors = []

    total = len(customers)

    print("Total customers:", total)
    print("\nGenerating retention briefs...\n")

    mock_llm.reset()

    for index, customer in customers.iterrows():

        try:

            brief = generate_brief(customer, policy_context)

            # Pydantic v1/v2 compatibility
            if hasattr(brief, "model_dump"):
                results.append(brief.model_dump())
            else:
                results.append(brief.dict())

        except Exception as error:

            errors.append({
                "subscriber_id": customer["subscriber_id"],
                "error": str(error)
            })

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{total} customers")

    # Save successful briefs
    if results:

        output_df = pd.DataFrame(results)

        output_df.to_csv(OUTPUT_FILE, index=False)

        print("\nRetention briefs saved:", OUTPUT_FILE)
        print("Successful briefs:", len(output_df))

    # Save failures separately
    if errors:

        error_df = pd.DataFrame(errors)

        error_df.to_csv(ERROR_FILE, index=False)

        print("\nFailed records:", len(error_df))
        print("Error report saved:", ERROR_FILE)

    print("\nPROCESS COMPLETED")


if __name__ == "__main__":
    main()
