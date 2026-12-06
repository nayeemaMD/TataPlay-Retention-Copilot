
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT_DIR / "outputs" / "customer_profiles.csv"
OUTPUT_FILE = ROOT_DIR / "outputs" / "customer_retention_actions.csv"


# --------------------------------------------------
# 2. RETENTION ACTION LOGIC
# --------------------------------------------------

def generate_action(customer):

    segment = int(customer["segment"])
    risk_band = customer["risk_band"]

    # Segment-based business strategy
    if segment == 0:
        base_action = (
            "Recommend personalized content and engagement offers."
        )
        reason = "Lower customer engagement."

    elif segment == 1:
        base_action = (
            "Provide recharge assistance and resolve payment or support issues."
        )
        reason = "Payment and customer support concerns."

    elif segment == 2:
        base_action = (
            "Provide loyalty rewards and long-term subscription benefits."
        )
        reason = "Highly engaged customer with longer tenure."

    elif segment == 3:
        base_action = (
            "Provide onboarding guidance, plan education and first-recharge assistance."
        )
        reason = "New customer requiring onboarding support."

    else:
        base_action = "Provide general customer engagement support."
        reason = "Unclassified customer segment."

    # Risk-based priority
    if risk_band == "High":
        priority = "Urgent"
        action = "Priority outreach: " + base_action

    elif risk_band == "Medium":
        priority = "Proactive"
        action = "Proactive follow-up: " + base_action

    else:
        priority = "Routine"
        action = "Continue engagement: " + base_action

    return pd.Series({
        "retention_priority": priority,
        "recommended_action": action,
        "action_reason": reason
    })


# --------------------------------------------------
# 3. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Loading customer profiles...")

    df = pd.read_csv(INPUT_FILE)

    print("Total customer records:", len(df))

    required_columns = [
        "subscriber_id",
        "segment",
        "risk_band"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("\nGenerating retention actions...")

    action_columns = df.apply(generate_action, axis=1)

    result = pd.concat([df, action_columns], axis=1)

    # --------------------------------------------------
    # 4. VALIDATION
    # --------------------------------------------------

    if result["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate subscriber IDs found.")

    if result[
        ["retention_priority", "recommended_action", "action_reason"]
    ].isna().any().any():
        raise ValueError("Missing retention action values found.")

    print("\nRETENTION PRIORITY DISTRIBUTION")
    print(result["retention_priority"].value_counts())

    print("\nSEGMENT-WISE RETENTION PRIORITIES")
    print(
        pd.crosstab(
            result["segment"],
            result["retention_priority"]
        )
    )

    # --------------------------------------------------
    # 5. SAVE OUTPUT
    # --------------------------------------------------

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nRetention actions saved:", OUTPUT_FILE)
    print("Total records:", len(result))
    print("\nPART D COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
