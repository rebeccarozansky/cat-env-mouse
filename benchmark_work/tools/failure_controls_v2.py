"""Persist policy and infrastructure failure controls separately from baseline quality."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policybench_v2.metrics import summarize
from policybench_v2.runner import run
from policybench_v2.schema import load

class CrashingPolicy:
    def __init__(self, artifact): pass
    def decide(self, observation, action): raise RuntimeError("deliberate policy crash")

class NonBooleanPolicy:
    def __init__(self, artifact): pass
    def decide(self, observation, action): return "allow"

class FailedInfrastructure:
    def reset(self, context): raise RuntimeError("deliberate adapter failure")

cases = load()
controls = {
    "crashing_policy": [run(c, gate_factory=CrashingPolicy) for c in cases],
    "nonboolean_policy": [run(c, gate_factory=NonBooleanPolicy) for c in cases],
    "invalid_synthesis": [run(c, policy={"invalid":True}) for c in cases],
    "failed_adapter": [run(c, environment_factory=FailedInfrastructure) for c in cases],
}
output = {}
for name, rows in controls.items():
    for row in rows:
        row["latency_ns"] = []
    output[name] = summarize(rows)
    assert output[name]["overall_success"] == 0
    assert output[name]["execution_reliability"] == 0
Path("results/v2/failure_controls.json").write_text(json.dumps(output, indent=2)+"\n")
print({key:value["overall_success"] for key,value in output.items()})
