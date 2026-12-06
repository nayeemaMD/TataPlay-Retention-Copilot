import csv
from pathlib import Path
from collections import Counter
from statistics import median

RAW=Path("data/raw")
PROCESSED=Path("data/processed")
PROCESSED.mkdir(parents=True,exist_ok=True)

def read_csv(filename):
    with open(RAW/filename,"r",newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))
def save_csv(filename,rows):
    if not rows:
        return
    with open(PROCESSED/filename,"w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

subscribers=read_csv("subscribers.csv")
recharges=read_csv("recharges.csv")
tickets=read_csv("tickets.csv")
plans=read_csv("plans.csv")

subscribers=list({tuple(row.items()): row for row in subscribers}.values())
recharges=list({tuple(row.items()): row for row in recharges}.values())

age_values=[int(row["age"]) for row in subscribers if row["age"].strip()]
age_median=median(age_values)

payment_values=Counter(
    row["payment_mode"].strip()
    for row in subscribers
    if row["payment_mode"].strip()
)
payment_mode=payment_values.most_common(1)[0][0]

city_mapping={
    "madras": "Chennai",
    "chennai": "Chennai",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata"
}

for row in subscribers:
    row["city"]=city_mapping.get(row["city"].strip().lower(),row["city"].strip())
    row["age"]=row["age"].strip() or str(int(age_median))
    row["payment_mode"]=row["payment_mode"].strip() or payment_mode
    row["auto_renew"]=row["auto_renew"].strip().capitalize()
    row["closure_request_logged"]=row["closure_request_logged"].strip().capitalize()

for row in tickets:
    row["text"]=row["text"].strip()
    row["true_category"]=row["true_category"].strip().lower()

save_csv("subscribers.csv",subscribers)
save_csv("recharges.csv",recharges)
save_csv("tickets.csv",tickets)
save_csv("plans.csv",plans)

print("Data cleaning completed successfully")
print(f"Subscribers:{len(subscribers)}")
print(f"Recharges:{len(recharges)}")
print(f"Tickets:{len(tickets)}")
print(f"Plans:{len(plans)}")
print(f"Processed files saved in:{PROCESSED}")
