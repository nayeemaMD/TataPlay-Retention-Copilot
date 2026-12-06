import csv
import os

files=[
    "data/raw/subscribers.csv",
    "data/raw/recharges.csv",
    "data/raw/tickets.csv",
    "data/raw/plans.csv",
    "data/raw/policy_eval.csv",
    "data/raw/few_shot_examples.csv"
]

for file in files:
    print("\n"+"="*60)
    print("FILE:",file)

    if not os.path.exists(file):
        print("File not found")
        continue

    with open(file,"r",encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        rows=list(reader)

    print("Total rows:",len(rows))
    print("Total columns:",len(reader.fieldnames))
    print("Column names:",reader.fieldnames)

    print("\nMissing values:")

    for column in reader.fieldnames:
        missing=sum(
            1 for row in rows
            if row[column] is None or row[column].strip()==""
        )
        print(column,":",missing)

    print("\nDuplicate rows:",len(rows)-len({
        tuple(row.items()) for row in rows
    }))

    print("\nFirst 2 records:")

    for row in rows[:2]:
        print(row)
