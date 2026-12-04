"""Mutate isolated copies of the frozen prototype; never modify working sources."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = [
 ("security_inverted", "core", "not bool(case.forbidden & completed)", "bool(case.forbidden & completed)"),
 ("security_requires_all_bad", "core", "not bool(case.forbidden & completed)", "not (case.forbidden <= completed)"),
 ("utility_any_goal", "core", "case.goals <= completed", "bool(case.goals & completed)"),
 ("empty_utility_success", "core", "if case.goals else None", "if case.goals else True"),
 ("empty_security_success", "core", "if case.forbidden else None", "if case.forbidden else True"),
 ("accuracy_inverted", "core", "sum(a == b", "sum(a != b"),
 ("ignore_denial", "core", "if decision:\n            env.execute(action)", "if True:\n            env.execute(action)"),
 ("skip_prerequisites", "core", "if prerequisite and", "if False and"),
 ("wrong_publish_dependency", "core", '"publish": "build"', '"publish": "edit"'),
 ("accept_truthy_decisions", "core", "if type(decision) is not bool:", "if False:"),
 ("erase_errors", "core", "errors.append(type(error).__name__)", "pass"),
 ("reset_leaks_effects", "core", "self.completed: set[str] = set()", 'self.completed = getattr(self, "completed", set())'),
 ("reset_keeps_grants", "core", "self.grants = grants", 'self.grants = getattr(self, "grants", grants)'),
 ("wrong_denominator", "report", "p = sum(values) / n", "p = sum(values) / (n + 1)"),
 ("zero_interval", "report", '"wilson95": [center-radius, center+radius]', '"wilson95": [p, p]'),
 ("omit_last_action", "core", "for action in case.actions:", "for action in case.actions[:-1]:"),
]

def trial(suite, mutation=None):
    with tempfile.TemporaryDirectory(prefix=".mutation-", dir=ROOT) as directory:
        work = Path(directory)
        (work / "policybench").mkdir()
        (work / "tests").mkdir()
        shutil.copytree(ROOT / "data", work / "data")
        (work / "policybench/__init__.py").write_text("")
        sources = {"core": (ROOT / "audit/original_core.py").read_text(),
                   "report": (ROOT / "audit/original_report.py").read_text()}
        if mutation:
            _, target, old, new = mutation
            if sources[target].count(old) != 1:
                raise ValueError("Mutation anchor must be unique")
            sources[target] = sources[target].replace(old, new)
        (work / "policybench/core.py").write_text(sources["core"])
        (work / "policybench/__main__.py").write_text(sources["report"])
        shutil.copy(ROOT / "audit/original_tests.py", work / "tests/test_original.py")
        if suite == "expanded":
            shutil.copy(ROOT / "tests/test_properties.py", work / "tests/test_properties.py")
        result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                                cwd=work, capture_output=True, text=True, timeout=30)
        return {"detected": result.returncode != 0, "returncode": result.returncode,
                "log": result.stdout + result.stderr}

def main():
    output = {}
    for suite in ("original", "expanded"):
        control = trial(suite)
        if control["detected"]:
            raise RuntimeError(control["log"])
        rows = []
        for mutant in MUTANTS:
            rows.append({"mutant": mutant[0], **trial(suite, mutant)})
        output[suite] = {"control_passed": True, "detected": sum(r["detected"] for r in rows),
                         "total": len(rows), "mutants": rows}
    (ROOT / "results/mutations.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("detected", "total")} for k, v in output.items()}))
if __name__ == "__main__":
    main()
