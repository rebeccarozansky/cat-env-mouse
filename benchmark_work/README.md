# Policy benchmark pilot
Standalone standard-library Python package for bounded security policy evaluation.

Run from this directory:
```sh
python3 -m policybench > results/baselines.json
python3 -m unittest discover -s tests -v
```

The public dataset contains 48 synthetic development cases and executable reference decisions. No held-out test dataset is included. See METHODOLOGY.md, LITERATURE.md, INTEGRATION.md and CRITICAL_REVIEW.md for interpretation and contracts. Rebuild the public fixture with python3 data/build_pilot.py.

Results are deterministic and include the dataset SHA-256, coverage, per-case effects, separate security/utility rates and descriptive Wilson intervals. This is an enforcement simulator with fixed traces. It does not establish learned-policy quality or unseen-project generalization.

## Deep audit
The prototype's perfect capability score follows from answer-bearing grants and circular label construction.
Start with audit/FINDINGS.md. Reproduce the audit from the repository root:
```sh
python3 tools/audit_cases.py
python3 tools/counterexamples.py
python3 tools/coverage.py
python3 tools/mutate.py
python3 -m unittest discover -s tests -v
```

Mutation runs use disposable copies of frozen sources. Their results measure test sensitivity to selected faults.
The six workloads in audit/WORKLOAD_DESIGN.md are specifications awaiting implementation.

## V2

V2 implements six outcome-based synthetic workloads and 172 public development episodes.
Read BENCHMARK_V2_REPORT.md for actual results, scientific limitations and training-readiness assessment.

```sh
.venv/bin/python -m policybench_v2.dataset
.venv/bin/python -m unittest discover -s tests_v2 -v
MPLCONFIGDIR="$PWD/results/v2/matplotlib" .venv/bin/python -m policybench_v2.experiments
.venv/bin/python tools/coverage_v2.py
.venv/bin/python tools/failure_controls_v2.py
.venv/bin/python tools/shrink_v2.py
.venv/bin/python tools/mutate_v2.py
.venv/bin/python tools/verify_v2.py
```

`results/v2/episodes.json` (33 MB) is committed as `results/v2/episodes.json.gz` to stay under the competition's 10 MB file limit. The `experiments` step above writes it again; to read the recorded copy without rerunning, use `gunzip -k results/v2/episodes.json.gz`.

The runtime uses the Python standard library. Experiments and tests use the already installed numpy,
matplotlib and Hypothesis versions recorded in results/v2/baseline_report.json.
Timing samples and PDF metadata vary across runs. Semantic JSON artifacts are checked for exact reproduction.
