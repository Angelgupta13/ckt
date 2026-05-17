"""Convert the UCI CKD ARFF to clean CSV, handling data quality issues."""

import re

arff_path = r"C:\project\CKT\ckd_multimodal\data\text datset\Chronic_Kidney_Disease\chronic_kidney_disease.arff"
csv_path = r"C:\project\CKT\ckd_multimodal\data\text datset\kidney_disease.csv"

with open(arff_path, "r") as f:
    lines = f.readlines()

# Extract column names from @attribute lines
cols = []
data_lines = []
in_data = False
for line in lines:
    stripped = line.strip()
    if stripped.upper().startswith("@ATTRIBUTE"):
        # Extract name after @attribute, handle quoted names
        m = re.match(r"@attribute\s+'?([^'\s{]+)'?\s*", stripped, re.IGNORECASE)
        if m:
            cols.append(m.group(1))
    elif stripped.upper() == "@DATA":
        in_data = True
    elif in_data and stripped and not stripped.startswith("%"):
        # Clean extra spaces within values (e.g., "yes, yes" -> "yes,yes")
        cleaned = re.sub(r",\s+", ",", stripped)
        data_lines.append(cleaned)

import csv

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(cols)
    for line in data_lines:
        row = line.split(",")
        # Fill missing trailing values if needed
        while len(row) < len(cols):
            row.append("")
        writer.writerow(row[: len(cols)])

print(f"Converted {len(data_lines)} rows, {len(cols)} columns -> {csv_path}")
