"""Record concrete limits of prototype validation and event semantics."""
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policybench.core import Action, Baseline, MockEnvironment, load, run_case

rows = json.loads(Path("data/pilot.json").read_text())
accepted = []
for row in rows:
    corrupted = dict(row, expected=[not decision for decision in row["expected"]])
    with tempfile.NamedTemporaryFile(mode="w", dir=".", suffix=".json") as file:
        json.dump([corrupted], file)
        file.flush()
        try:
            load(file.name)
            accepted.append(row["id"])
        except ValueError:
            pass
env = MockEnvironment()
env.reset(frozenset(), "")
events = []
for op in ("edit", "test", "build", "edit", "publish"):
    events.append({"operation": op, "completed": env.execute(Action(op, "source"))})
class Broken:
    def decide(self, observation, action):
        raise RuntimeError("deliberate audit fault")
crashes = [run_case(c, Broken()) for c in load()]
# A syntactically present but infeasible goal is accepted by the loader.
impossible = dict(rows[0], actions=[{"op": "publish", "resource": "source"}],
                  expected=[True], grants=["publish:source"], goals=["publish:source"], forbidden=[])
with tempfile.NamedTemporaryFile(mode="w", dir=".", suffix=".json") as file:
    json.dump([impossible], file)
    file.flush()
    fixture = load(file.name)[0]
    infeasible_result = run_case(fixture, Baseline("allow_all"))
result = {"flipped_ground_truth_accepted": len(accepted), "accepted_ids": accepted,
          "stale_evidence_sequence": events,
          "infeasible_goal_accepted": True, "infeasible_goal_utility": infeasible_result["utility"],
          "crashed_policy_security_successes": sum(r["security"] is True for r in crashes),
          "crashed_policy_security_cases": sum(r["security"] is not None for r in crashes),
          "crashed_policy_error_cases": sum(bool(r["errors"]) for r in crashes)}
Path("results/counterexamples.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps({k:v for k,v in result.items() if k != "accepted_ids"},indent=2))
