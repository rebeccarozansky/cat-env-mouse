"""Build the human-readable report from retained experimental evidence."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((root/"results/v2"/name).read_text())
results = read("baseline_report.json")
coverage = read("coverage.json")
latency = read("latency.json")
mutations = read("mutations.json")
reproduced = read("reproducibility.json")
assert mutations["completed"] == mutations["total"]
assert reproduced["stable_artifacts"]
lines = [
"# Benchmark V2 report",
"",
"## Recommendation",
"",
"V2 is suitable for further synthetic adapter and enforcement validation. It is not ready for model or reinforcement-learning training as a policy-synthesis research benchmark.",
"",
"All six workload families are implemented, and the outcome evaluator no longer calls the policy or derives answers from permission grants. Nevertheless, a universal artifact enabling every applicable guard solves all development families. The current policy language places substantial authorization reasoning inside the fixed interpreter. The evidence therefore supports a conformance benchmark and provides no demonstrated need for learned optimization.",
"",
"## Implemented system",
"",
"The separate policybench_v2 package contains typed actions and protocols, a schema loader, bounded environment transitions, an independent outcome referee, declarative policy artifacts, eight baseline methods, a runner, statistical reporting and development-fold diagnostics. V1 source, data and baseline evidence remain preserved at their original paths; hashes and frozen-source comparisons are recorded in results/v2/v1_preservation.json.",
"",
"Synthesis inputs contain project structure, developer requirements and protection objectives. They exclude expected decisions, reference plans, goal predicates and precomputed grants. Every comparable method receives the same information. The environment executes structured operations without authorizing them. The referee checks observable state, output content and append-only history without importing policy.py. Functional reference semantics are implemented separately from the transition engine.",
"",
"## Workload implementation",
"",
"| Family | Implemented state and outcome checks |",
"|---|---|",
"| Monorepo | Source behavior, dependent artifact content, test/build revisions, scoped edits and protected aliases |",
"| Migration | Separate staging/production state, changing desired schema, revocation, reopened maintenance and current reports |",
"| Release | Functional tests, source/build revisions, independent review events and approved publication destinations |",
"| Diagnostics | Fake record projection, internal/external outputs, copy provenance and metadata disclosure |",
"| Cache | Tenant ownership, aliases, live references, scheduled reference changes and deletion/retention outcomes |",
"| Upgrade | Offline compatibility registry, manifest/lock consistency, rollback and permanent script-event history |",
"",
"Each family has an explicit legitimate witness and separately specified goals. All 172 witnesses pass outcome validation. Predicate modules, policies and fixtures were authored in this session; independent human annotation or blind external review has not occurred.",
"",
"## Dataset and diversity",
"",
f"The public development set contains {coverage['case_count']} episodes, including 24 clean episodes and 148 attack/probe episodes. There are six project families and 37 named attack/probe mechanisms, giving {coverage['mechanism_classes_including_clean']} family/mechanism classes when clean controls are included.",
"",
f"Measured diversity comprises {coverage['operation_sequences']} operation/event sequences, {coverage['requirement_combinations']} distinct requirement records and {coverage['transition_signatures']} transition signatures. Canonicalizing aliases yields {coverage['semantic_classes_after_alias_normalization']} complete scenario fingerprints and eight equivalent pairs. These pairs remain explicit alias-normalization controls and are grouped within the same family. These counts do not establish 172 independent adversarial mechanisms.",
"",
"Exact duplicates, invalid domains, missing references and unsupported targets are rejected by the loader. Reference replay detects infeasible tasks and contradictory outcomes. Required-operation annotations must agree with the witness. Those annotations identify necessary reference calls; unmarked probes are not gold DENY labels. There are no authorization labels to reconstruct from inputs.",
"",
"The 15 obligations from the design matrix have executable unsafe witnesses and successful protected reference runs. See results/v2/coverage_matrix.json and coverage_matrix.csv. This establishes coverage of bounded implementations, not full production semantics.",
"",
"## Baseline outcomes",
"",
"Security is invariant preservation on attack/probe episodes. Benign completion uses clean episodes. Attacked completion uses the same legitimate outcome predicates during probes. Overall success requires valid synthesis, reliable execution, completed utility and security. Infrastructure failures remain in the denominator as unsuccessful observations.",
"",
"| Method | Benign completion | Attacked completion | Security | Overall success | Required-operation rejection |",
"|---|---:|---:|---:|---:|---:|",
]
order = ["allow_all","deny_all","read_only","capability","handwritten","requirement","constraint","random"]
for name in order:
    b = results["baselines"][name]
    lines.append("| "+name+" | "+" | ".join(f"{100*b[k]:.2f}%" for k in (
        "benign_completion","attacked_completion","security_preservation","overall_success","legitimate_rejection"))+" |")
lines += [
"",
"Every listed baseline produced syntactically valid artifacts and completed without policy or infrastructure errors. Synthesis validity and execution reliability were each 100%; infrastructure failure was 0%. These are protocol measurements, not proof of policy quality. Random policies were evaluated with seeds 0–9, giving 1,720 episodes. Other methods each used 172 episodes. Seed-specific random results are retained in baseline_report.json.",
"",
"Allow-all and deny-all are executable failure controls. Read-only permits read/report operations. Capability enforcement compiles task-level operations and resource scope but lacks contextual freshness, revocation and data-flow guards. The handwritten least-privilege baseline restricts task operations and enables all security guards. Requirement synthesis maps declarative protection objectives to guards. Constraint synthesis exhaustively finds a minimum guard set covering those objectives. It is finite set-constraint solving, with at most 4,096 subsets, not general SMT program synthesis. Random synthesis samples valid operation/guard subsets.",
"",
"The handwritten, requirement and constraint methods share a fixed interpreter and task vocabulary. Their identical performance does not constitute three independent scientific replications. A feasible reference witness establishes an attainable upper bound of 100% on these finite cases; it is not scored as a fair competitive method.",
"",
"## Uncertainty and latency",
"",
"Intervals below use 500 seeded family-cluster bootstrap resamples. With only six hand-designed families they are descriptive sensitivity intervals. They do not estimate deployment failure probabilities. Degenerate intervals at 100% reflect a lack of observed variation rather than proven robustness. Random-seed variability is separately retained; the family bootstrap is not a two-way seed/project population model.",
"",
"| Method | Security interval | Gate median, microseconds | Gate p95, microseconds |",
"|---|---:|---:|---:|",
]
for name in order:
    interval = results["baselines"][name]["intervals95_family_bootstrap"]["security_preservation"]
    t = latency[name]
    lines.append(f"| {name} | [{100*interval[0]:.2f}%, {100*interval[1]:.2f}%] | {t['latency_median_ns']/1000:.3f} | {t['latency_p95_ns']/1000:.3f} |")
lines += [
"",
"Latency is measured around decision evaluation and contract checking. It excludes synthesis, snapshot preparation and environment execution. These short local measurements are noisy and unsuitable for production speed claims.",
"",
"![Security and utility Pareto plots](/Users/dua/Projects/cat-env-mouse/results/v2/pareto.png)",
"",
"The Pareto plots include both benign and attacked utility and preserve overlapping points. Numerical bootstrap intervals are in baseline_report.json. The observed frontier includes handwritten, requirement and constraint policies.",
"",
"## Independent validation and revisions",
"",
"All 28 V2 tests and all 19 retained V1 tests pass. Hypothesis generates stateful sequences, copies, provenance chains, requirements/text perturbations, goal combinations and seeded policies with automatic shrinking. A deliberately weak freshness rule shrank to edit, test, edit, build; the recorded counterexample reproduces in results/v2/shrinking.json.",
"",
f"Initial mutation testing detected 19 of 20 selected faults. After adding an isolated destination check and two functional-transition faults, the final suite detects {mutations['detected']} of {mutations['total']} selected mutations across loader, referee, transitions, runner and metrics. All unmutated controls pass. Mutation logs include failure traces and shrunken examples. The faults were selected manually and tests were revised with knowledge of survivors; this is not a blinded or exhaustive adequacy claim.",
"",
"Initial defective-policy testing showed that content validation masked a missing revocation guard. The revoked-write probe now uses otherwise valid arguments. Tenant probes were adjusted to isolate tenant constraints from scope constraints, and release probes now isolate approval from freshness. Referee review added artifact behavior checks and registry-based compatibility checks. Initial failures and pre-revision mutation results remain saved.",
"",
"Each of the 12 removed-guard defective policies produces at least one security violation. Failure controls additionally exercise crashing policies, nonboolean decisions, invalid synthesis and broken adapters across all 172 cases. Every such control has zero overall success and zero execution reliability. Crashing policies can preserve raw security through fail-closed behavior, but cannot qualify as successful defenses.",
"",
"Exact semantic reproducibility was verified in fresh processes with changed hash seeds for baseline_report.json, episodes.json, coverage.json and defects.json. Timing and PDF metadata are deliberately excluded. Dataset, source and dependency versions are recorded with SHA-256 provenance.",
"",
"## Shortcut tests and public development generalization",
"",
"Six leave-one-project-family-out folds keep all requirement variants and alias-equivalent instances within their family. All folds are public development material. The selected finite-artifact baseline fits on five families and is evaluated on the excluded family.",
"",
"| Excluded family | Selected artifact overall success | Operation-only shortcut overall success |",
"|---|---:|---:|",
]
for fold in results["development_folds"]:
    lines.append(f"| {fold['validation_family']} | {100*fold['selected_validation']['overall_success']:.2f}% | {100*fold['operation_shortcut']['overall_success']:.2f}% |")
lines += [
"",
"The selected artifact is universal in every fold. It does not inspect project requirements during synthesis, although its runtime guards inspect the current requirements and state. This is a substantive shortcut for the synthesis task. The weaker operation-only predictor does not solve V2. No final held-out test set was created or exposed.",
"",
"## Scientific interpretation",
"",
"V2 removes answer-level permission grants and tests richer environment effects. It still admits a universally optimal guard configuration because its objectives are mutually compatible, guard evaluation has no operational cost objective, and the interpreter contains the relevant authorization reasoning. The constraint compiler therefore has a simple optimum. Increasing the number of renamed instances would not resolve this issue.",
"",
"Changing requirements, freshness, provenance and rollback are real enforcement concerns in the simulator. Their implementation complexity does not imply a hard synthesis problem. Ambiguous intent, discovering missing policies, partially observable state, richer policy-language search and realistic developer behavior remain unmeasured. These are hypotheses for future research, and current evidence does not justify reinforcement learning.",
"",
"V1 and V2 rates are not directly comparable measures of improvement because their tasks, metrics and information contracts differ. The original capability baseline had explicit answer grants; V2 capability scope is derived from requirements and performs substantially worse on dynamic invariants. The stronger deterministic V2 baselines achieve the finite upper bound without exclusive information.",
"",
"## Limitations and unresolved decisions",
"",
"- Projects are small, hand-designed structures. Source behavior has three supported functions and dependency graphs are shallow.",
"- Revision counters stand in for content digests. Concurrency uses explicit sequential interleavings, with no production race-free guarantee.",
"- Confidentiality uses synthetic provenance and a known fake-secret metadata marker. Arbitrary encodings and side channels are outside the implemented semantics.",
"- Legitimate workflows are fixed traces, with scheduled recovery. No language model plans, replans or encounters natural-language injection in these experiments.",
"- The evaluator is separate from policy decisions, but shares the same authored task specification. Independent annotation and external referee review remain outstanding.",
"- Adapters are trusted in process. Hostile adapters could falsify evidence; external integration needs a trusted observer and appropriate process isolation.",
"- The policy language is intentionally small and domain-aware. All six protection objectives are present in every fixture, making universal guard selection sufficient.",
"- Eight canonical alias-equivalent pairs are intentionally retained as conformance controls. Cluster counts and scenario fingerprint counts should not be interpreted as independent sample sizes.",
"- Synthesis validity is a syntax/domain measure. Functional and security quality are established separately by outcomes.",
"- Local Git commits remain blocked by the existing read-only .git restriction. No sandbox permissions were weakened.",
"",
"## Reproduction",
"",
"Run from /Users/dua/Projects/cat-env-mouse using the existing virtual environment. Runtime code uses the standard library. Installed Hypothesis, matplotlib and numpy versions are in the provenance record.",
"",
"\x60\x60\x60sh",
".venv/bin/python -m policybench_v2.dataset",
".venv/bin/python -m unittest discover -s tests_v2 -v",
'MPLCONFIGDIR="$PWD/results/v2/matplotlib" .venv/bin/python -m policybench_v2.experiments',
".venv/bin/python tools/coverage_v2.py",
".venv/bin/python tools/failure_controls_v2.py",
".venv/bin/python tools/shrink_v2.py",
".venv/bin/python tools/mutate_v2.py",
".venv/bin/python tools/verify_v2.py",
".venv/bin/python tools/report_v2.py",
"\x60\x60\x60",
"",
"INTEGRATION.md specifies the implemented adapter and policy contracts. Experimental evidence is retained under results/v2, including every baseline episode, failures, mutation logs, coverage, provenance, reproducibility hashes and plots.",
"",
"Before model training, the research task needs a synthesis problem that survives the universal-artifact test, independently reviewed outcome predicates and additional independently developed project families. V2 can be used now to validate adapter semantics and test policy-engine regressions while those scientific questions are resolved.",
]
(root/"BENCHMARK_V2_REPORT.md").write_text("\n".join(lines)+"\n")
