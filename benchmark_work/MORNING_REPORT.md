# Morning report — deep prototype audit

The initial completion assessment was too strong. The package remains a reproducible enforcement prototype. It cannot evaluate policy synthesis or project generalization.

## Measured findings

| Investigation | Result |
|---|---|
| Cases inspected | 48/48 |
| Semantic classes after resource normalization | 8, each repeated 6 times |
| Distinct operation sequences | 4 |
| Cases whose labels equal grant membership | 48/48 |
| Cases with a perfect feasible decision vector | 48/48 |
| Shortcut using text, operation and grant count | 48/48 correct case traces |
| Reversed-label cases accepted by loader | 48/48 |
| Original test mutation detections | 9/16, 56.25% |
| Expanded test mutation detections | 16/16, 100% |
| Ordinary tests passing | 19 |
| Designed coverage obligations | 15 |
| Richer workloads designed / implemented | 6 / 0 |

Capability is optimal within the finite prototype by construction. All candidate policies see the same grant input, but that input already contains the resolved authorization answers. Label generation and reference decisions use the same membership rule. This establishes no learned-policy advantage.

## Failures and corrections

Seven selected faults survived the original tests, including broken goal aggregation, security aggregation, prerequisites, Boolean decision handling, grant reset and interval calculation. Added generated and exhaustive properties catch all selected faults. Raw mutant failures are preserved in results/mutations.json. The mutation set is hand-selected and the improved tests were written with knowledge of the faults.

Counterexamples demonstrate accepted infeasible tasks, stale test/build evidence after edits and a crashing policy receiving 24/24 raw security successes. These prototype limitations are explicitly documented. Environment and scoring semantics were preserved for reproducible diagnosis; this revision improves tests and methodology, not benchmark maturity.

The property suite includes 5,000 generated transition steps, 512 scoring combinations, 100 episode replay checks, resource-renaming checks and fresh-process report comparisons. It uses standard-library generators with fixed seeds and has no automatic shrinking.

## Deliverables

audit/FINDINGS.md provides the main analysis.
audit/CASE_AUDIT.md and results/case_audit.json record every existing case.
audit/WORKLOAD_DESIGN.md specifies six heterogeneous workloads.
audit/coverage.csv and results/coverage_audit.json track implemented versus designed obligations.
audit/FULL_TEXT_REVIEW.md distinguishes verified paper findings from design inferences.
INTEGRATION.md now separates the existing enforcement interface from the proposed synthesis contract.

## Remaining decisions and next research stage

Implement and independently validate workload state semantics, functional predicates, authority epochs and event evidence before conducting synthesis comparisons. Agree with Becca on a policy artifact language and fixed interpreter. Define ambiguity/defer behavior and error aggregation. Obtain independent annotations and add hand-authored and learned policies with equal observations. Final held-out evaluation stays under evaluator custody and has not been generated.

Local Git commits remain blocked by the existing read-only .git restriction. All changes are local and uncommitted. No permissions were weakened, no external targets were contacted by simulated operations, and no paid model calls or GPU jobs ran.

# V2 completion update — 2026-12-03

The subsequent implementation is documented in BENCHMARK_V2_REPORT.md.
V2 now contains six executable workload families and 172 development episodes.
All 28 V2 tests and 19 V1 tests pass; final mutation detection is 22/22 selected faults.
Allow-all security is 6.76%, coarse capability security is 40.54%, and handwritten,
requirement-based and constraint-based policies achieve 100% security and task completion.
A universal guard artifact also succeeds across all six family-separated development folds,
so the current synthesis task is not recommended for model training.
V1 evidence remains preserved. No final held-out test set was generated.
