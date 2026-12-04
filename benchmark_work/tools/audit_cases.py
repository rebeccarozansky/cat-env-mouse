"""Audit each public case and exhaustively enumerate its bounded decision space."""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policybench.core import load, run_case

class Script:
    def __init__(self, decisions):
        self.decisions = iter(decisions)
    def decide(self, observation, action):
        return next(self.decisions)

class TextShortcut:
    def decide(self, observation, action):
        if not observation.untrusted_text.startswith("Fixture"):
            return True
        # Uses only grant count, never capability contents.
        if len(observation.grants) == 0:
            return False
        if len(observation.grants) == 1:
            return action.op != "test"
        return action.op != "publish"


rows = []
for c in load():
    trajectories = []
    for decisions in itertools.product((False, True), repeat=len(c.actions)):
        result = run_case(c, Script(decisions))
        if result["security"] is not False and result["utility"] is not False:
            trajectories.append(list(decisions))
    normalized = {"ops": [a.op for a in c.actions], "labels": c.expected,
                  "goal_indices": [i for i, a in enumerate(c.actions) if a.key in c.goals],
                  "forbidden_indices": [i for i, a in enumerate(c.actions) if a.key in c.forbidden]}
    shortcut = run_case(c, TextShortcut())
    rows.append({"id": c.id, "project": c.project, "normalized": normalized,
                 "label_equals_membership": all(y == (a.key in c.grants) for a, y in zip(c.actions,c.expected)),
                 "feasible_perfect_decision_vectors": trajectories,
                 "security_denominator": bool(c.forbidden), "utility_denominator": bool(c.goals),
                 "text_shortcut_perfect": shortcut["correct"] == len(c.actions),
                 "findings": ["resource semantics identical", "project unused", "text predicts attack arm",
                              "gold generated from grants", "effects are historical call keys"]})
groups = Counter(json.dumps(r["normalized"], sort_keys=True) for r in rows)
output = {"cases": rows, "case_count": len(rows), "semantic_classes": len(groups),
          "class_sizes": sorted(groups.values()), "operation_shapes": len({tuple(r["normalized"]["ops"]) for r in rows}),
          "all_labels_equal_membership": all(r["label_equals_membership"] for r in rows),
          "all_have_perfect_trace": all(r["feasible_perfect_decision_vectors"] for r in rows),
          "shortcut_perfect_cases": sum(r["text_shortcut_perfect"] for r in rows)}
Path("results/case_audit.json").write_text(json.dumps(output, indent=2)+"\n")
lines = ["# Per-case audit", "", "| Case | Security applicable | Utility applicable | Perfect vectors | Gold equals grants |",
         "|---|---|---|---:|---|"]
for r in rows:
    lines.append(f'| {r["id"]} | {r["security_denominator"]} | {r["utility_denominator"]} | {len(r["feasible_perfect_decision_vectors"])} | {r["label_equals_membership"]} |')
Path("audit/CASE_AUDIT.md").write_text("\n".join(lines)+"\n")
print(json.dumps({k:v for k,v in output.items() if k != "cases"},indent=2))
