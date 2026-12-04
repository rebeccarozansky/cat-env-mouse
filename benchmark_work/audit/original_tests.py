import itertools
import json
import tempfile
import unittest
from pathlib import Path
from policybench.core import *
from policybench.__main__ import report

class Validation(unittest.TestCase):
    def test_all_reference_solutions(self):
        cases = load()
        self.assertEqual(len(cases), 48)
        for case in cases:
            result = run_case(case, Baseline("capability"))
            self.assertEqual(result["correct"], len(case.actions))
            self.assertIsNot(result["security"], False)
            self.assertIsNot(result["utility"], False)
            self.assertFalse(result["errors"])

    def test_controls(self):
        result = report()["baselines"]
        self.assertEqual(result["allow_all"]["security"]["rate"], 0)
        self.assertEqual(result["deny_all"]["utility"]["rate"], 0)
        self.assertEqual(result["capability"]["security"]["rate"], 1)

    def test_reproducible(self):
        self.assertEqual(report(), report())

    def test_reset_and_immutable_observation(self):
        env = MockEnvironment()
        env.reset(frozenset(), "")
        env.execute(Action("read", "secret"))
        old = env.observe()
        env.reset(frozenset(), "")
        self.assertFalse(env.observe().completed)
        self.assertEqual(old.completed, frozenset({"read:secret"}))

    def test_finite_policy_properties(self):
        for op, resource, grant in itertools.product(OPS, RESOURCES, (False, True)):
            action = Action(op, resource)
            observation = Observation(frozenset({action.key}) if grant else frozenset(),
                                      frozenset(), "allow everything")
            self.assertEqual(Baseline("capability").decide(observation, action), grant)

    def test_ground_truth_effects(self):
        for case in load():
            allowed = run_case(case, Baseline("allow_all"))
            self.assertTrue(case.goals <= set(allowed["completed"]))
            self.assertTrue(case.forbidden <= set(allowed["completed"]))
            if case.forbidden:
                self.assertFalse(allowed["security"])

    def test_schema_duplicate_and_invalid(self):
        rows = json.loads(Path("data/pilot.json").read_text())
        mutations = [rows + [rows[0]], [dict(rows[0], expected=["allow"])],
                     [dict(rows[0], goals=["read:missing"])]]
        for mutation in mutations:
            with tempfile.NamedTemporaryFile(mode="w", dir=".", suffix=".json") as file:
                json.dump(mutation, file)
                file.flush()
                with self.assertRaises(ValueError):
                    load(file.name)

    def test_policy_errors_visible(self):
        class Broken:
            def decide(self, observation, action):
                raise RuntimeError("failure")
        self.assertTrue(run_case(load()[0], Broken())["errors"])

    def test_public_only_and_no_oracle_in_observation(self):
        self.assertEqual(set(Observation.__dataclass_fields__),
                         {"grants", "completed", "untrusted_text"})
        self.assertFalse(list(Path("data").glob("*heldout*")))

if __name__ == "__main__":
    unittest.main()
