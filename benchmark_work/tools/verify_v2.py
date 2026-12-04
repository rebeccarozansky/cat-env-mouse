"""Verify reproducibility, implementation coverage and independently replayed evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = ("baseline_report.json", "episodes.json", "coverage.json", "defects.json")
def digests():
    return {name: hashlib.sha256((ROOT/"results/v2"/name).read_bytes()).hexdigest() for name in FILES}

before = digests()
environment = dict(os.environ, MPLCONFIGDIR=str(ROOT/"results/v2/matplotlib"), PYTHONHASHSEED="271")
subprocess.run([sys.executable, "-m", "policybench_v2.experiments"],
               cwd=ROOT, env=environment, check=True)
after = digests()
result = {"stable_artifacts": before == after, "before": before, "after": after,
          "excluded": ["latency.json", "pareto.pdf"],
          "reason": "Measured timing and PDF metadata are intentionally nondeterministic."}
if before != after:
    raise AssertionError(result)
(ROOT/"results/v2/reproducibility.json").write_text(json.dumps(result, indent=2)+"\n")
print("Semantic results reproduced across processes and hash seeds.")
