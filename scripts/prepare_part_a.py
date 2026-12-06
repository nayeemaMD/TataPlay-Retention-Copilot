import pandas as pd
import sqlite3
from pathlib import Path

RAW = Path("data/raw")
CLEAN = Path("data/clean")
DB_PATH = Path("data/tataplay.db")

# Safety checks: never overwrite existing deliverables.
if CLEAN.exists() or DB_PATH.exists():
    raise FileExistsError(
        "A Part A output already exists. Stop and inspect it before proceeding."
    )

CLEAN.mkdir(parents=True, exist_ok=False)

# Load raw files without modifying them.
sub = pd.read_csv(RAW / "subscribers.csv")
rec = pd.read_csv(RAW / "recharges.csv")
plans = pd.read_csv(RAW / "plans.csv")

print("RAW DATA LOADED")
print("Subscribers:", len(sub))
print("Recharges:", len(rec))
print("Plans:", len(plans))

# -------------------------
# 1. CLEAN SUBSCRIBERS
# -------------------------

sub = sub.drop_duplicates().copy()

# Standardize city names.
city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune"
}

sub["city"] = (
    sub["city"].astype("string").str.strip().str.lower()
    .map(city_mapping)
)

# Standardize auto-renew values.
renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

sub["auto_renew"] = (
    sub["auto_renew"].astype("string").str.strip().str.lower()
    .map(renew_mapping)
)

# Convert age to numeric; invalid and out-of-range ages become missing.
sub["age"] = pd.to_numeric(sub["age"], errors="coerce")
sub.loc[~sub["age"].between(10, 100), "age"] = pd.NA

# Preserve missing payment modes; only trim whitespace.
sub["payment_mode"] = (
    sub["payment_mode"].astype("string").str.strip()
    .replace("", pd.NA)
)

# -------------------------
# 2. CLEAN RECHARGES
# -------------------------

rec = rec.drop_duplicates().copy()

# Remove recharge records whose subscriber does not exist.
valid_ids = set(sub["subscriber_id"])
rec = rec[rec["subscriber_id"].isin(valid_ids)].copy()

# Rebuild invalid amounts from the matching subscriber's monthly recharge.
monthly_amounts = sub.set_index("subscriber_id")["monthly_recharge_inr"]

rec["amount_inr"] = pd.to_numeric(
    rec["amount_inr"], errors="coerce"
)

invalid_amounts = rec["amount_inr"].isna()

rec.loc[invalid_amounts, "amount_inr"] = (
    rec.loc[invalid_amounts, "subscriber_id"].map(monthly_amounts)
)

if rec["amount_inr"].isna().any():
    raise ValueError("Some recharge amounts could not be rebuilt.")

# Normalize status and date.
rec["status"] = rec["status"].astype("string").str.strip().str.lower()
rec["recharge_date"] = pd.to_datetime(
    rec["recharge_date"], errors="raise"
).dt.strftime("%Y-%m-%d")

# -------------------------
# 3. SAVE CLEAN CSV FILES
# -------------------------

sub.to_csv(CLEAN / "subscribers.csv", index=False)
rec.to_csv(CLEAN / "recharges.csv", index=False)
plans.to_csv(CLEAN / "plans.csv", index=False)

# -------------------------
# 4. CREATE SQLITE DATABASE
# -------------------------

with sqlite3.connect(DB_PATH) as conn:
    sub.to_sql("subscribers", conn, if_exists="fail", index=False)
    rec.to_sql("recharges", conn, if_exists="fail", index=False)
    plans.to_sql("plans", conn, if_exists="fail", index=False)

print("\nPART A CLEANING COMPLETED")
print("--------------------------------")
print("Clean subscribers:", len(sub))
print("Clean recharges:", len(rec))
print("Plans:", len(plans))
print("Rebuilt recharge amounts:", int(invalid_amounts.sum()))
print("Missing ages:", int(sub["age"].isna().sum()))
print("Missing payment modes:", int(sub["payment_mode"].isna().sum()))
print("Missing next-cycle recharge:", int(sub["next_cycle_recharge_inr"].isna().sum()))

print("\nCITY COUNTS")
print(sub["city"].value_counts().to_string())

print("\nAUTO-RENEW COUNTS")
print(sub["auto_renew"].value_counts().to_string())

print("\nRECHARGE STATUS COUNTS")
print(rec["status"].value_counts().to_string())

print("\nDATABASE TABLES")
with sqlite3.connect(DB_PATH) as conn:
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name",
        conn
    )
    print(tables.to_string(index=False))

print("\nCreated:")
print(CLEAN)
print(DB_PATH)
