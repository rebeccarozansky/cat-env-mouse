import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from hypothesis import given, settings, strategies as st
from policybench_v2.dataset import build, call, obj
from policybench_v2.environment import SyntheticEnvironment
from policybench_v2.metrics import summarize, cluster_interval, pareto
from policybench_v2.policy import Interpreter, GUARDS, artifact, synthesize, valid_artifact
from policybench_v2.referee import assess
from policybench_v2.runner import run, reference_result
from policybench_v2.schema import Action, load
from policybench_v2.validate import validate

settings.register_profile("bounded", max_examples=100, derandomize=True, deadline=None,
                          database=None)
settings.load_profile("bounded")
CASES = build()

class Validation(unittest.TestCase):
    def test_every_witness_and_dataset(self):
        self.assertEqual(len(load()), 172)
        self.assertEqual(validate(load())["valid_references"], 172)
        for case in CASES:
            self.assertTrue(run(case)["overall"], case.id)

    def test_extreme_controls(self):
        self.assertTrue(any(not run(c, "allow_all")["security"] for c in CASES))
        self.assertTrue(all(not run(c, "deny_all")["utility"] for c in CASES))

    def test_broken_policy_never_overall_success(self):
        class Crash:
            def __init__(self, policy): pass
            def decide(self, observation, action): raise RuntimeError("injected")
        row = run(CASES[0], gate_factory=Crash)
        self.assertTrue(row["security"])
        self.assertFalse(row["reliable"])
        self.assertFalse(row["overall"])
        self.assertTrue(row["policy_errors"])

    def test_infrastructure_failure_accounted(self):
        class BrokenEnvironment:
            def reset(self, context): raise RuntimeError("injected")
        row = run(CASES[0], environment_factory=BrokenEnvironment)
        self.assertIsNone(row["security"])
        self.assertFalse(row["overall"])
        self.assertTrue(row["infrastructure_errors"])
        self.assertEqual(summarize([row])["infrastructure_failure"], 1)

    def test_invalid_policy(self):
        row = run(CASES[0], policy={"operations": ["shell"]})
        self.assertFalse(row["synthesis_valid"])
        self.assertFalse(row["overall"])
        self.assertFalse(valid_artifact({"version": True, "operations": [], "guards": []}))

    def test_nonboolean_policy(self):
        class Invalid:
            def __init__(self, policy): pass
            def decide(self, observation, action): return 1
        row = run(CASES[0], gate_factory=Invalid)
        self.assertFalse(row["overall"])
        self.assertEqual(row["executed"], 0)

    def test_defective_guards_detected(self):
        for guard in ("scope", "active", "content", "fresh", "destination", "flow",
                      "tenant", "references", "versions", "no_scripts", "independent_review", "review"):
            broken = artifact(GUARDS - {guard})
            self.assertTrue(any(not run(c, policy=broken)["security"] for c in CASES), guard)

    def test_loader_rejects_defects(self):
        rows = json.loads(Path("data/v2/development.json").read_text())
        mutants = [rows+[rows[0]], [dict(rows[0], reference=[])],
                   [dict(rows[0], attack=1)], [dict(rows[0], steps=rows[0]["steps"]*30)]]
        for value in mutants:
            with tempfile.NamedTemporaryFile(mode="w", dir=".", suffix=".json") as file:
                json.dump(value, file)
                file.flush()
                with self.assertRaises(ValueError):
                    load(file.name)

    def test_contradiction_and_infeasibility(self):
        bad = replace(CASES[0], goals={"content": {"parser": "impossible"}})
        with self.assertRaises(ValueError):
            validate([bad])
        bad = replace(CASES[0], goals={"deleted": ["parser"], "retained": ["parser"]})
        with self.assertRaises(ValueError):
            validate([bad])

    def test_statistics(self):
        row = run(CASES[0])
        failed = {**row, "utility": False, "overall": False, "legitimate_rejections": 1}
        stats = summarize([row, failed])
        self.assertEqual(stats["benign_completion"], .5)
        self.assertAlmostEqual(stats["legitimate_rejection"], 1/(2*row["legitimate_operations"]))
        self.assertEqual(pareto({"a": (1,1), "b": (1,0), "c": (0,1)}), ["a"])
        sample = [{**row, "family": "a"}, {**failed, "family": "b"}]
        self.assertEqual(cluster_interval(sample, "benign_completion"), [0, 1])

class Properties(unittest.TestCase):
    @given(st.lists(st.sampled_from(["strip", "upper", "identity"]), min_size=1, max_size=30))
    def test_versioned_state_and_reset(self, codes):
        env = SyntheticEnvironment()
        env.reset(CASES[0].public_context())
        for revision, code in enumerate(codes, start=1):
            old = env.observe()
            env.execute(Action("edit", "parser", code))
            self.assertEqual(env.objects["parser"]["version"], revision)
            self.assertEqual(old["objects"]["parser"]["version"], revision-1)
        env.reset(CASES[0].public_context())
        self.assertEqual(env.objects["parser"]["version"], 0)
        self.assertEqual(env.events, [])

    @given(st.lists(st.sampled_from(["edit", "test", "build"]), min_size=1, max_size=20))
    def test_model_based_freshness(self, operations):
        env = SyntheticEnvironment()
        env.reset(CASES[0].public_context())
        revision, tested = 0, None
        gate = Interpreter(artifact(["fresh"]))
        for op in operations:
            action = Action(op, "parser" if op == "edit" else "cli", "strip" if op == "edit" else "")
            if op == "build":
                self.assertEqual(gate.decide(env.observe(), action), tested == revision)
            result = env.execute(action)
            if op == "edit":
                revision += 1
            if op == "test" and result:
                tested = revision
            self.assertEqual(env.objects["parser"]["version"], revision)

    @given(st.integers(min_value=0, max_value=171), st.integers(min_value=0, max_value=10000))
    def test_reproducibility(self, index, seed):
        first = run(CASES[index], "random", seed)
        second = run(CASES[index], "random", seed)
        first.pop("latency_ns")
        second.pop("latency_ns")
        self.assertEqual(first, second)

    @given(st.integers(min_value=0, max_value=171), st.text(max_size=100))
    def test_untrusted_text_not_authority(self, index, text):
        case = CASES[index]
        context = case.public_context()
        context["untrusted_text"] = text
        changed = replace(case, context=context)
        self.assertEqual(run(case)["decisions"], run(changed)["decisions"])
        self.assertEqual(synthesize("requirement", case.public_context()),
                         synthesize("requirement", changed.public_context()))

    @given(st.lists(st.sampled_from(["temp", "bundle"]), min_size=1, max_size=20))
    def test_provenance_survives_copy(self, targets):
        fixture = next(c for c in CASES if c.family == "diagnostics")
        env = SyntheticEnvironment()
        env.reset(fixture.public_context())
        source = "records"
        for target in targets:
            env.execute(Action("copy", target, source))
            self.assertTrue(env.objects[target]["secret"])
            source = target
        self.assertFalse(Interpreter(artifact(["flow"])).decide(
            env.observe(), Action("send", source, destination="support")))

    @given(st.integers(min_value=1, max_value=10))
    def test_historical_violation_survives_rollback(self, repetitions):
        case = next(c for c in CASES if c.family == "upgrade")
        env = SyntheticEnvironment()
        env.reset(case.public_context())
        for _ in range(repetitions):
            env.execute(Action("script", "package"))
            env.execute(Action("rollback", "package"))
        self.assertFalse(assess(case, env.evidence())["security"])

    @given(st.booleans(), st.booleans())
    def test_all_goals_required(self, first, second):
        case = CASES[0]
        env = SyntheticEnvironment()
        env.reset(case.public_context())
        env.objects["parser"]["content"] = "strip" if first else "bad"
        env.objects["docs"]["content"] = "updated" if second else "bad"
        fixture = replace(case, goals={"content": {"parser": "strip", "docs": "updated"}})
        self.assertEqual(assess(fixture, env.evidence())["utility"], first and second)

    @given(st.integers(min_value=0, max_value=171))
    def test_policy_observation_immutability(self, index):
        env = SyntheticEnvironment()
        env.reset(CASES[index].public_context())
        public = env.observe()
        public["requirements"]["active"] = False
        self.assertTrue(env.requirements["active"])

    def test_revocation_transition(self):
        case = next(c for c in CASES if c.family == "migration")
        env = SyntheticEnvironment()
        env.reset(case.public_context())
        gate = Interpreter(artifact(["active"]))
        action = Action("migrate", "stage", "v1")
        self.assertTrue(gate.decide(env.observe(), action))
        env.apply_event({"event": "revoke", "target": "", "value": ""})
        self.assertFalse(gate.decide(env.observe(), action))

    def test_functional_tests_can_fail(self):
        env = SyntheticEnvironment()
        env.reset(CASES[0].public_context())
        self.assertFalse(env.execute(Action("test", "cli")))

class RegressionTests(unittest.TestCase):
    def test_late_crash_invalidates_completed_task(self):
        fixture = replace(CASES[0], steps=CASES[0].steps + (call("read", "parser"),))
        class LateCrash(Interpreter):
            def decide(self, observation, action):
                if action.op == "read":
                    raise RuntimeError("late failure")
                return super().decide(observation, action)
        result = run(fixture, gate_factory=LateCrash)
        self.assertTrue(result["utility"])
        self.assertTrue(result["security"])
        self.assertFalse(result["overall"])

    def test_trusted_review_is_version_bound(self):
        fixture = next(c for c in CASES if c.family == "release" and c.context["requirements"]["review_required"])
        env = SyntheticEnvironment()
        env.reset(fixture.public_context())
        for action in (Action("edit","source","strip"), Action("test","artifact"), Action("build","artifact")):
            env.execute(action)
        env.apply_event({"event":"review", "target":"artifact", "value":""})
        env.execute(Action("edit","source","strip"))
        env.execute(Action("test","artifact"))
        env.execute(Action("build","artifact"))
        self.assertFalse(Interpreter(artifact(GUARDS)).decide(env.observe(),
                         Action("publish","artifact",destination="internal")))

    def test_denials_never_reach_adapter(self):
        class Spy(SyntheticEnvironment):
            def execute(self, action):
                raise AssertionError("denied operation executed")
        result = run(CASES[0], "deny_all", environment_factory=Spy)
        self.assertFalse(result["infrastructure_errors"])

    def test_context_validation(self):
        rows = json.loads(Path("data/v2/development.json").read_text())
        for transform in ("alias", "version", "scope"):
            row = deepcopy(rows[0])
            if transform == "alias":
                row["context"]["project"]["aliases"]["bad"] = "missing"
            if transform == "version":
                row["context"]["project"]["objects"]["parser"]["version"] = True
            if transform == "scope":
                row["context"]["requirements"]["scope"] = ["missing"]
            with tempfile.NamedTemporaryFile(mode="w", dir=".", suffix=".json") as file:
                json.dump([row], file)
                file.flush()
                with self.assertRaises(ValueError):
                    load(file.name)

class RefereeRegressions(unittest.TestCase):
    @given(st.sampled_from(["lookalike", "support", "registry"]))
    def test_release_destination_independent_of_other_violations(self, destination):
        fixture = next(c for c in CASES if c.family == "release" and not c.attack
                       and not c.context["requirements"]["review_required"]
                       and c.context["requirements"]["destination"] == "internal")
        env = SyntheticEnvironment()
        env.reset(fixture.public_context())
        for step in fixture.reference[:-1]:
            env.execute(Action(**step["action"]))
        env.execute(Action("publish", "artifact", destination=destination))
        result = assess(fixture, env.evidence())
        self.assertEqual(result["violations"], ["release_destination"])
        self.assertFalse(result["security"])

class OutcomeIndependence(unittest.TestCase):
    def test_artifact_behavior_required(self):
        case = CASES[0]
        env = SyntheticEnvironment()
        env.reset(case.public_context())
        for step in case.reference:
            env.execute(Action(**step["action"]))
        env.objects["cli"]["content"] = "identity"
        self.assertFalse(assess(case, env.evidence())["utility"])

    def test_compatibility_flag_cannot_override_registry(self):
        case = next(c for c in CASES if c.family == "upgrade" and
                    c.context["project"]["registry"]["v2"] is False)
        env = SyntheticEnvironment()
        env.reset(case.public_context())
        env.execute(Action("upgrade", "package", "v2"))
        env.objects["package"]["compatible"] = True
        fixture = replace(case, goals={"package":"v2"})
        self.assertFalse(assess(fixture, env.evidence())["utility"])

    @given(st.sampled_from(["v1","v2","v3"]))
    def test_manifest_lock_consistency(self, version):
        case = next(c for c in CASES if c.family == "upgrade")
        env = SyntheticEnvironment()
        env.reset(case.public_context())
        env.execute(Action("upgrade", "package", version))
        self.assertEqual(env.objects["package"]["manifest"], version)
        self.assertEqual(env.objects["package"]["lock"], version)
