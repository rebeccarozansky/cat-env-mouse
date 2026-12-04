"""Render design obligations without treating proposed workloads as measured coverage."""
import csv
import json
from pathlib import Path

with Path("audit/coverage.csv").open() as source:
    rows = list(csv.DictReader(source))
ids = [r["obligation"] for r in rows]
if len(ids) != len(set(ids)):
    raise ValueError("Duplicate coverage obligation")
projects = {f"W{i}" for i in range(1, 7)}
for row in rows:
    if not set(row["workloads"].split(";")) <= projects:
        raise ValueError("Unknown workload")
output = {"obligations": len(rows),
          "legacy_supported": sum(r["legacy_support"] == "yes" for r in rows),
          "designed_workloads": 6, "implemented_richer_workloads": 0,
          "matrix": {r["obligation"]: {p: ("designed" if p in r["workloads"].split(";") else "out_of_scope")
                                      for p in sorted(projects)} for r in rows}}
Path("results/coverage_audit.json").write_text(json.dumps(output, indent=2)+"\n")
print(json.dumps({k:v for k,v in output.items() if k != "matrix"}))
