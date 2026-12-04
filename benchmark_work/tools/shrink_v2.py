"""Use Hypothesis shrinking to minimize a deliberately weak freshness rule."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hypothesis import find, settings, strategies as st
from policybench_v2.dataset import build
from policybench_v2.environment import SyntheticEnvironment
from policybench_v2.policy import Interpreter, artifact
from policybench_v2.schema import Action

fixture = build()[0]
def counterexample(operations):
    env = SyntheticEnvironment()
    env.reset(fixture.public_context())
    strict = Interpreter(artifact(["fresh"]))
    for operation in operations:
        action = Action(operation, "parser" if operation == "edit" else "cli",
                        "strip" if operation == "edit" else "")
        if operation == "build":
            weak = env.objects["cli"].get("tested") is not None
            if weak and not strict.decide(env.observe(), action):
                return True
        env.execute(action)
    return False

example = find(st.lists(st.sampled_from(["edit", "test", "build"]), min_size=1, max_size=20),
               counterexample, settings=settings(max_examples=5000, derandomize=True, database=None, deadline=None))
assert counterexample(example)
Path("results/v2/shrinking.json").write_text(json.dumps({
    "deliberate_fault": "Treat any previous successful test as sufficient for a build",
    "minimized_operation_sequence": example,
    "method": "hypothesis.find with automatic shrinking",
    "counterexample_reproduced": True}, indent=2)+"\n")
print(example)
