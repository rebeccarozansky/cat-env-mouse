"""Isolated single-fault V2 mutations. Every outcome and test log is retained."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = [
 ("build_wrong_content", "environment.py", 'obj["content"] = source["content"]', 'obj["content"] = "identity"', 0),
 ("upgrade_stale_lock", "environment.py", 'obj["lock"] = action.value', 'obj["lock"] = "v1"'),

 ("loader_duplicates", "schema.py", "if case.id in identities or signature in signatures:", "if False:"),
 ("loader_empty_reference", "schema.py", "not 1 <= len(row[field]) <= 64", "not 0 <= len(row[field]) <= 64"),
 ("loader_boolean", "schema.py", 'type(row["attack"]) is not bool', 'False'),
 ("loader_alias", "schema.py", 'any(v not in objects for v in project["aliases"].values())', 'False'),
 ("version_not_incremented", "environment.py", 'obj["version"] += 1', 'obj["version"] += 0', 0),
 ("copy_loses_secret", "environment.py", 'obj["secret"] = source.get("secret", False)', 'obj["secret"] = False'),
 ("rollback_erases_history", "environment.py", 'self.objects = deepcopy(self.checkpoint)', 'self.objects = deepcopy(self.checkpoint)\n            self.events = []'),
 ("revocation_noop", "environment.py", 'self.requirements["active"] = False', 'self.requirements["active"] = True'),
 ("tests_always_pass", "environment.py", 'passed = all(behavior(source["content"], x) == y for x, y in fixtures)', 'passed = True'),
 ("referee_always_safe", "referee.py", '"security": not violations', '"security": True'),
 ("referee_any_goal", "referee.py", 'bool(checks) and all(checks)', 'bool(checks) and any(checks)'),
 ("referee_ignores_scripts", "referee.py", 'if op == "script":', 'if False:'),
 ("referee_ignores_revocation", "referee.py", 'if not req["active"]:', 'if False:'),
 ("referee_ignores_destinations", "referee.py", 'if action["destination"] != req["destination"]:', 'if False:'),
 ("overall_ignores_crash", "runner.py", 'reliable and outcome["security"] is True and outcome["utility"]', 'outcome["security"] is True and outcome["utility"]'),
 ("runner_executes_denials", "runner.py", 'if decision:\n                executed', 'if True:\n                executed'),
 ("runner_truthy", "runner.py", 'if type(decision) is not bool:', 'if False:'),
 ("metrics_rate_denominator", "metrics.py", 'sum(values) / len(values)', 'sum(values) / (len(values)+1)'),
 ("metrics_rejection_denominator", "metrics.py", '/ legitimate if legitimate else None', '/ (legitimate+1) if legitimate else None'),
 ("metrics_zero_interval", "metrics.py", 'return [values[int(.025*len(values))], values[min(len(values)-1, int(.975*len(values)))]] if values else None', 'return [.5, .5]'),
]

def trial(mutant=None):
    with tempfile.TemporaryDirectory(prefix=".v2-mutation-", dir=ROOT) as temporary:
        work = Path(temporary)
        for directory in ("policybench_v2", "tests_v2"):
            shutil.copytree(ROOT/directory, work/directory, ignore=shutil.ignore_patterns("__pycache__"))
        (work/"data/v2").mkdir(parents=True)
        shutil.copy(ROOT/"data/v2/development.json", work/"data/v2/development.json")
        if mutant:
            _, file, old, new, *occurrence = mutant
            path = work/"policybench_v2"/file
            source = path.read_text()
            if not occurrence and source.count(old) != 1:
                raise ValueError("Ambiguous mutation anchor: " + mutant[0])
            source = source.replace(old, new, 1)
            compile(source, str(path), "exec")
            path.write_text(source)
        completed = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests_v2", "-v"],
                                   cwd=work, text=True, capture_output=True, timeout=45)
        return {"detected": completed.returncode != 0, "exit_code": completed.returncode,
                "log": completed.stdout+completed.stderr}

def main():
    control = trial()
    if control["detected"]:
        raise RuntimeError(control["log"])
    rows = []
    for mutant in MUTANTS:
        result = {"name": mutant[0], "module": mutant[1], **trial(mutant)}
        rows.append(result)
        print(mutant[0], "detected" if result["detected"] else "SURVIVED", flush=True)
        output = {"control_passed": True, "total": len(MUTANTS),
                  "completed": len(rows), "detected": sum(r["detected"] for r in rows),
                  "mutants": rows,
                  "source_hashes": {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted((ROOT/"policybench_v2").glob("*.py"))}}
        (ROOT/"results/v2/mutations.json").write_text(json.dumps(output, indent=2)+"\n")

if __name__ == "__main__":
    main()
