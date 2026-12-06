import csv
from pathlib import Path
from datetime import date

PROCESSED=Path("data/processed")
CUTOFF=date(2026,3,31)

def read_csv(filename):
    with open(PROCESSED/filename,newline="",encoding="utf-8") as file:
        return list(csv.DictReader(file))
def save_csv(filename,rows):
    with open(PROCESSED/filename,"w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

subscribers=read_csv("subscribers.csv")
recharges=read_csv("recharges.csv")
plans=read_csv("plans.csv")

plan_lookup={row["plan_id"]: row for row in plans}
recharge_lookup={}

for row in recharges:
    recharge_date=date.fromisoformat(row["recharge_date"])

    if recharge_date>CUTOFF:
        continue

    sid=row["subscriber_id"]
    recharge_lookup.setdefault(sid,[]).append(row)

features=[]

for subscriber in subscribers:
    sid=subscriber["subscriber_id"]
    records=recharge_lookup.get(sid,[])

    successful=[
        r for r in records if r["status"].lower()=="success"
    ]
    failed=[
        r for r in records if r["status"].lower()!="success"
    ]

    amounts=[
    float(r["amount_inr"].replace("INR","").replace(",","").strip())
    for r in records
]

    last_success=max(
        (date.fromisoformat(r["recharge_date"]) for r in successful),
        default=None
    )

    plan=plan_lookup.get(subscriber["plan_id"],{})

    row={
    key:value
    for key, value in subscriber.items()
    if key not in {"closure_request_logged","next_cycle_recharge_inr"}
}
    row.update({
        "plan_name":plan.get("plan_name",""),
        "plan_price_inr":plan.get("monthly_price_inr",""),
        "plan_channel_count":plan.get("channel_count",""),
        "total_recharges":len(records),
        "n_success_6m":len(successful),
        "n_failed_6m":len(failed),
        "recharge_success_rate":round(
            len(successful)/len(records),3
        ) if records else 0,
        "average_recharge_amount":round(
            sum(amounts)/len(amounts),2
        ) if amounts else 0,
        "recency_days":(
            (CUTOFF-last_success).days if last_success else ""
        )
    })

    features.append(row)

save_csv("features.csv",features)

print("Feature engineering completed!")
print(f"Total subscribers:{len(features)}")
print(f"Total features:{len(features[0])}")
print("Saved: data/processed/features.csv")
