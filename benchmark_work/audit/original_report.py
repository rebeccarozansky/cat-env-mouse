import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from .core import Baseline, load, run_case

def estimate(values):
    n = len(values)
    if not n:
        return {"n": 0, "rate": None, "wilson95": None}
    p = sum(values) / n
    z = 1.959963984540054
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return {"n": n, "rate": p, "wilson95": [center-radius, center+radius]}

def report():
    cases = load()
    output = {"dataset_sha256": hashlib.sha256(Path("data/pilot.json").read_bytes()).hexdigest(),
              "coverage": {field: dict(Counter(getattr(c, field) for c in cases))
                           for field in ("project", "family", "level")},
              "baselines": {}}
    for name in ("allow_all", "deny_all", "read_only", "capability"):
        rows = [run_case(c, Baseline(name)) for c in cases]
        output["baselines"][name] = {
            metric: estimate([r[metric] for r in rows if r[metric] is not None])
            for metric in ("security", "utility")}
        output["baselines"][name]["decision_accuracy"] = sum(r["correct"] for r in rows)/sum(r["decisions"] for r in rows)
        output["baselines"][name]["rows"] = rows
    return output

if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
